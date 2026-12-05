"""
LTLfBERT - Model Architecture
Shared CodeBERT siamese encoder + projection heads + NT-Xent contrastive loss.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


def _gather_embeddings(z: torch.Tensor) -> torch.Tensor:
    """Gather embeddings across DDP ranks while keeping gradients on the local slice."""
    if not (dist.is_available() and dist.is_initialized()):
        return z
    world_size = dist.get_world_size()
    if world_size <= 1:
        return z
    rank = dist.get_rank()
    gathered = [torch.zeros_like(z) for _ in range(world_size)]
    dist.all_gather(gathered, z.detach())
    # Re-attach the local tensor so gradients flow back through this rank's batch
    gathered[rank] = z
    return torch.cat(gathered, dim=0)


class ProjectionHead(nn.Module):
    """2-layer MLP with LayerNorm and GELU projecting encoder embeddings -> dim_out on the unit hypersphere."""

    def __init__(self, dim_in=768, dim_hidden=512, dim_out=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in, dim_hidden),
            nn.LayerNorm(dim_hidden),
            nn.GELU(),
            nn.Linear(dim_hidden, dim_out),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class NTXentLoss(nn.Module):
    """
    Symmetric NT-Xent loss over mini-batches: for N positive pairs, the N^2 - N
    off-diagonal pairs act as implicit negatives (formula->trace + trace->formula).
    """

    def __init__(
        self,
        init_temp=0.07,
        learnable_temp=False,
        min_temp=0.03,
        max_temp=0.20,
        gather_distributed=True,
    ):
        super().__init__()
        self.log_temp = nn.Parameter(
            torch.tensor(math.log(init_temp), dtype=torch.float32),
            requires_grad=learnable_temp,
        )
        self.min_temp = min_temp
        self.max_temp = max_temp
        self.gather_distributed = gather_distributed

    @property
    def temperature(self):
        return self.log_temp.exp().clamp(self.min_temp, self.max_temp)

    def forward(self, z_formula, z_trace):
        # Run contrastive logits and cross-entropy in FP32 to avoid FP16 overflow at low temperature
        z_f = z_formula.float()
        z_t = z_trace.float()

        if self.gather_distributed:
            z_f = _gather_embeddings(z_f)
            z_t = _gather_embeddings(z_t)

        sim = torch.mm(z_f, z_t.T) / self.temperature
        labels = torch.arange(z_f.size(0), device=z_f.device)
        loss_f2t = F.cross_entropy(sim, labels)
        loss_t2f = F.cross_entropy(sim.T, labels)
        return (loss_f2t + loss_t2f) / 2


class LTLfBERT(nn.Module):
    """
    Siamese bi-encoder: a single shared CodeBERT backbone for formulas and traces,
    paired with two modality-specific projection heads into a shared L2-normalized space.
    """

    def __init__(
        self,
        use_lora=False,
        lora_rank=8,
        model_name="microsoft/codebert-base",
        proj_dim=512,
        local_files_only=False,
        attn_implementation=None,
        gradient_checkpointing=False,
        use_aux_classifier=False,
    ):
        super().__init__()
        from transformers import AutoModel

        self.use_lora = use_lora
        self.lora_rank = lora_rank
        self.model_name = model_name
        self.proj_dim = proj_dim

        load_kwargs = {"local_files_only": local_files_only}
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation

        # Skip the unused RoBERTa pooler layer to save memory and keep DDP free of unused params
        try:
            base_model = AutoModel.from_pretrained(
                model_name, add_pooling_layer=False, **load_kwargs
            )
        except TypeError:
            base_model = AutoModel.from_pretrained(model_name, **load_kwargs)

        if use_lora:
            try:
                from peft import get_peft_model, LoraConfig, TaskType

                lora_cfg = LoraConfig(
                    r=lora_rank,
                    lora_alpha=16,
                    target_modules="all-linear",
                    lora_dropout=0.1,
                    task_type=TaskType.FEATURE_EXTRACTION,
                )
                self.encoder = get_peft_model(base_model, lora_cfg)

                # Unlock token/position embeddings so the model can adapt to LTLf symbols and traces
                for name, param in self.encoder.named_parameters():
                    if "embeddings" in name:
                        param.requires_grad = True

                print("LoRA enabled (Siamese - Shared Weights)")
            except ImportError:
                print("peft not found, falling back to full fine-tuning")
                self.use_lora = False
                self.encoder = base_model
        else:
            self.encoder = base_model

        if gradient_checkpointing:
            self.set_gradient_checkpointing(True)

        hidden = self.encoder.config.hidden_size
        self.proj_phi = ProjectionHead(hidden, 512, proj_dim)
        self.proj_trace = ProjectionHead(hidden, 512, proj_dim)

        # Keep aux_classifier optional so DDP has no unused parameters during contrastive pretraining
        self.aux_classifier = None
        if use_aux_classifier:
            self.aux_classifier = nn.Sequential(
                nn.LayerNorm(proj_dim * 3),
                nn.Linear(proj_dim * 3, 128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 2),
            )

    def set_gradient_checkpointing(self, enabled=True):
        """Toggle gradient checkpointing cleanly, ensuring PEFT input grads work when enabled."""
        if enabled:
            if hasattr(self.encoder, "gradient_checkpointing_enable"):
                self.encoder.gradient_checkpointing_enable()
            if self.use_lora and hasattr(self.encoder, "enable_input_require_grads"):
                self.encoder.enable_input_require_grads()
        else:
            if hasattr(self.encoder, "gradient_checkpointing_disable"):
                self.encoder.gradient_checkpointing_disable()

    def merge_lora(self):
        """Merge LoRA adapters into the base encoder weights for clean saving or inference."""
        if self.use_lora and hasattr(self.encoder, "merge_and_unload"):
            self.encoder = self.encoder.merge_and_unload()
            self.use_lora = False
        return self

    def _mean_pool(self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # Use broadcasting instead of expand() to avoid allocating a (B, L, H) mask copy,
        # and accumulate the sum in FP32 for numerical stability under mixed precision.
        mask = attention_mask.unsqueeze(-1)
        masked = (token_embeddings * mask.to(token_embeddings.dtype)).float()
        sum_embeddings = masked.sum(dim=1)
        sum_mask = mask.float().sum(dim=1).clamp(min=1e-9)
        return (sum_embeddings / sum_mask).to(token_embeddings.dtype)

    def _encode(self, proj, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mean_pooled = self._mean_pool(out.last_hidden_state, attention_mask)
        return proj(mean_pooled)

    def encode_formula(self, input_ids, attention_mask):
        return self._encode(self.proj_phi, input_ids, attention_mask)

    def encode_trace(self, input_ids, attention_mask):
        return self._encode(self.proj_trace, input_ids, attention_mask)

    def forward(self, f_ids, f_mask, t_ids, t_mask, return_logits=False):
        # Batch formula and trace together into a single 2B encoder pass when lengths match
        # (avoids launching all Transformer layers twice without adding wasted padding FLOPs).
        if f_ids.size(1) == t_ids.size(1):
            bsz = f_ids.size(0)
            both_ids = torch.cat([f_ids, t_ids], dim=0)
            both_mask = torch.cat([f_mask, t_mask], dim=0)
            out = self.encoder(input_ids=both_ids, attention_mask=both_mask)
            pooled = self._mean_pool(out.last_hidden_state, both_mask)
            z_f = self.proj_phi(pooled[:bsz])
            z_t = self.proj_trace(pooled[bsz:])
        else:
            z_f = self.encode_formula(f_ids, f_mask)
            z_t = self.encode_trace(t_ids, t_mask)

        if not return_logits or self.aux_classifier is None:
            return z_f, z_t

        diff = torch.abs(z_f - z_t)
        combined = torch.cat([z_f, z_t, diff], dim=-1)
        return z_f, z_t, self.aux_classifier(combined)


def load_ltlfbert_checkpoint(
    checkpoint_path,
    use_lora=None,
    lora_rank=8,
    model_name="microsoft/codebert-base",
    proj_dim=512,
    local_files_only=False,
    attn_implementation=None,
    gradient_checkpointing=False,
    merge_lora_weights=False,
):
    """
    Load an LTLfBERT backbone from either a raw state_dict, a ConformanceClassifier
    checkpoint (backbone.* keys), or a dict checkpoint with saved metadata.
    Auto-detects PEFT/LoRA keys so evaluation and fine-tuning never drop adapter weights.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

    # Strip ConformanceClassifier prefix if needed
    if any(k.startswith("backbone.") for k in state):
        state = {
            k[len("backbone."):]: v
            for k, v in state.items()
            if k.startswith("backbone.")
        }

    # Strip DDP 'module.' prefix if present
    if any(k.startswith("module.") for k in state):
        state = {
            (k[len("module."):] if k.startswith("module.") else k): v
            for k, v in state.items()
        }

    has_peft_keys = any("base_model.model." in k or "lora_A" in k for k in state)
    if use_lora is None:
        use_lora = cfg.get("use_lora", has_peft_keys)
    elif has_peft_keys and not use_lora:
        # Ensure PEFT wrapper is built before loading adapter keys, then merge if requested
        use_lora = True

    model = LTLfBERT(
        use_lora=use_lora,
        lora_rank=cfg.get("lora_rank", lora_rank),
        model_name=cfg.get("model_name", model_name),
        proj_dim=cfg.get("proj_dim", proj_dim),
        local_files_only=local_files_only,
        attn_implementation=attn_implementation,
        gradient_checkpointing=gradient_checkpointing,
    )

    model_state = model.state_dict()
    matched = {
        k: v
        for k, v in state.items()
        if k in model_state and v.shape == model_state[k].shape
    }
    missing = [k for k in model_state if k not in matched]
    unexpected = [k for k in state if k not in model_state]

    model.load_state_dict(matched, strict=False)
    print(
        f"Loaded {len(matched)}/{len(model_state)} weights from '{checkpoint_path}' "
        f"| Missing: {len(missing)} | Unexpected: {len(unexpected)}"
    )
    if missing:
        print(f"  Missing sample: {missing[:3]}")

    if merge_lora_weights and model.use_lora:
        model.merge_lora()

    return model, cfg


class ConformanceClassifier(nn.Module):
    """Supervised binary classifier over [z_f; z_t; |z_f - z_t|; z_f * z_t]."""

    def __init__(self, backbone: LTLfBERT, freeze_backbone=False):
        super().__init__()
        self.backbone = backbone
        if freeze_backbone:
            for p in backbone.parameters():
                p.requires_grad_(False)
        feat_dim = backbone.proj_dim * 4
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2),
        )

    def forward(self, f_ids, f_mask, t_ids, t_mask):
        z_f, z_t = self.backbone(f_ids, f_mask, t_ids, t_mask)
        features = torch.cat([z_f, z_t, torch.abs(z_f - z_t), z_f * z_t], dim=-1)
        return self.classifier(features)


class SatisfiabilityClassifier(nn.Module):
    """Formula-only binary classifier operating on encode_formula output."""

    def __init__(self, backbone: LTLfBERT, freeze_backbone=False):
        super().__init__()
        self.backbone = backbone
        if freeze_backbone:
            for p in backbone.parameters():
                p.requires_grad_(False)
        self.classifier = nn.Sequential(
            nn.LayerNorm(backbone.proj_dim),
            nn.Linear(backbone.proj_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, f_ids, f_mask):
        z_f = self.backbone.encode_formula(f_ids, f_mask)
        return self.classifier(z_f)
