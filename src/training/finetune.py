"""
LTLfBERT - Fine-tuning on Task B (Conformance Detection)
Compares (A) CodeBERT baseline vs (B) contrastively pre-trained LTLfBERT.
"""

import json
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.ltlfbert import ConformanceClassifier, LTLfBERT, load_ltlfbert_checkpoint


# ─── DATASET & COLLATE ───────────────────────────────────────────────────────

class ConformanceDataset(Dataset):
    """Full conformance dataset (label 0 and 1) with one-time pre-tokenization."""

    def __init__(self, json_path, tokenizer, max_len=384):
        with open(json_path) as f:
            self.data = json.load(f)
        self.max_len = max_len
        self.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

        unique_formulas = list(dict.fromkeys(d["formula"] for d in self.data))
        unique_traces = list(dict.fromkeys(d["trace"] for d in self.data))

        f_map = dict(zip(unique_formulas, self._batch_tokenize(tokenizer, unique_formulas, max_len)))
        t_map = dict(zip(unique_traces, self._batch_tokenize(tokenizer, unique_traces, max_len)))

        self.f_ids = [f_map[d["formula"]] for d in self.data]
        self.t_ids = [t_map[d["trace"]] for d in self.data]
        self.labels = [int(d["label"]) for d in self.data]

    @staticmethod
    def _batch_tokenize(tokenizer, texts, max_len, chunk_size=8192):
        ids = []
        for i in range(0, len(texts), chunk_size):
            enc = tokenizer(
                texts[i : i + chunk_size],
                padding=False,
                truncation=True,
                max_length=max_len,
            )
            ids.extend(enc["input_ids"])
        return ids

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            "f_ids": self.f_ids[idx],
            "t_ids": self.t_ids[idx],
            "label": self.labels[idx],
        }


def make_conformance_collate(pad_token_id=1):
    def _pad(seqs):
        max_l = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_l), pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_l), dtype=torch.long)
        for i, seq in enumerate(seqs):
            length = len(seq)
            ids[i, :length] = torch.tensor(seq, dtype=torch.long)
            mask[i, :length] = 1
        return ids, mask

    def collate_fn(batch):
        f_ids, f_mask = _pad([x["f_ids"] for x in batch])
        t_ids, t_mask = _pad([x["t_ids"] for x in batch])
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        return {
            "f_ids": f_ids,
            "f_mask": f_mask,
            "t_ids": t_ids,
            "t_mask": t_mask,
            "label": labels,
        }

    return collate_fn


# ─── EVALUATION ──────────────────────────────────────────────────────────────

def evaluate(model, dataloader, device, use_amp=False, amp_dtype=torch.bfloat16):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            with autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(
                    batch["f_ids"].to(device, non_blocking=True),
                    batch["f_mask"].to(device, non_blocking=True),
                    batch["t_ids"].to(device, non_blocking=True),
                    batch["t_mask"].to(device, non_blocking=True),
                )
            preds = logits.argmax(-1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(batch["label"].tolist())
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return acc, f1


# ─── TRAINING ────────────────────────────────────────────────────────────────

def finetune_conformance(
    data_dir,
    checkpoint_path=None,  # None = baseline (CodeBERT without LTLf pre-training)
    output_dir="runs/results",
    run_name="baseline",
    epochs=5,
    batch_size=32,
    lr=3e-5,
    freeze_backbone=False,
    use_lora=False,
    device=None,
    max_len=384,
    num_workers=None,
    grad_checkpoint=False,
    local_files_only=False,
    attn_implementation=None,
    compile_model=False,
    model_name="microsoft/codebert-base",
    lora_rank=8,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    use_amp = str(device).startswith("cuda")
    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        use_scaler = amp_dtype == torch.float16
    else:
        amp_dtype = torch.float32
        use_scaler = False

    if num_workers is None:
        slurm_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or 0)
        num_workers = min(4, slurm_cpus) if slurm_cpus > 0 else min(4, os.cpu_count() or 2)

    os.makedirs(output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)

    if checkpoint_path and os.path.exists(checkpoint_path):
        backbone, ckpt_cfg = load_ltlfbert_checkpoint(
            checkpoint_path,
            use_lora=use_lora if use_lora else None,
            lora_rank=lora_rank,
            model_name=model_name,
            local_files_only=local_files_only,
            attn_implementation=attn_implementation,
            gradient_checkpointing=grad_checkpoint,
        )
        use_lora = backbone.use_lora
        model_name = backbone.model_name
        lora_rank = backbone.lora_rank
    else:
        print("Baseline: original CodeBERT weights (no LTLf pre-training)")
        backbone = LTLfBERT(
            use_lora=use_lora,
            lora_rank=lora_rank,
            model_name=model_name,
            local_files_only=local_files_only,
            attn_implementation=attn_implementation,
            gradient_checkpointing=grad_checkpoint,
        )

    model = ConformanceClassifier(backbone, freeze_backbone=freeze_backbone).to(device)
    if compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)

    train_ds = ConformanceDataset(os.path.join(data_dir, "train.json"), tokenizer, max_len=max_len)
    val_ds = ConformanceDataset(os.path.join(data_dir, "val.json"), tokenizer, max_len=max_len)
    test_ds = ConformanceDataset(os.path.join(data_dir, "test.json"), tokenizer, max_len=max_len)
    ood_ds = ConformanceDataset(os.path.join(data_dir, "ood.json"), tokenizer, max_len=max_len)

    collate_fn = make_conformance_collate(train_ds.pad_token_id)
    dl_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": str(device).startswith("cuda"),
        "collate_fn": collate_fn,
        "persistent_workers": num_workers > 0,
    }

    train_dl = DataLoader(train_ds, shuffle=True, **dl_kwargs)
    val_dl = DataLoader(val_ds, shuffle=False, **dl_kwargs)
    test_dl = DataLoader(test_ds, shuffle=False, **dl_kwargs)
    ood_dl = DataLoader(ood_ds, shuffle=False, **dl_kwargs)

    criterion = nn.CrossEntropyLoss()

    # Track which backbone parameters are actually trainable (important for LoRA so epoch-2
    # unfreezing does not accidentally unfreeze the frozen base CodeBERT weights).
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    trainable_backbone_names = {
        n for n, p in raw_model.backbone.named_parameters() if p.requires_grad
    }

    backbone_params = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]

    if freeze_backbone or not backbone_params:
        optimizer = optim.AdamW(head_params, lr=lr, weight_decay=0.01)
        print("Backbone frozen. Training classification head only.")
    else:
        optimizer = optim.AdamW(
            [
                {"params": backbone_params, "lr": lr * 0.1},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=0.01,
        )
        print(f"Differential LR: Backbone={lr * 0.1} | Head={lr}")

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = GradScaler("cuda", enabled=use_scaler)

    history = []
    best_val_f1 = -1.0
    best_ckpt_path = os.path.join(output_dir, f"{run_name}_best.pt")

    for epoch in range(1, epochs + 1):
        # Epoch 1 head warmup when loading a pre-trained backbone
        if not freeze_backbone and checkpoint_path:
            if epoch == 1:
                for p in raw_model.backbone.parameters():
                    p.requires_grad_(False)
            elif epoch == 2:
                for n, p in raw_model.backbone.named_parameters():
                    p.requires_grad_(n in trainable_backbone_names)
                print("Backbone trainable parameters unfrozen at epoch 2")

        model.train()
        for batch in train_dl:
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(
                    batch["f_ids"].to(device, non_blocking=True),
                    batch["f_mask"].to(device, non_blocking=True),
                    batch["t_ids"].to(device, non_blocking=True),
                    batch["t_mask"].to(device, non_blocking=True),
                )
                loss = criterion(logits, batch["label"].to(device, non_blocking=True))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()
        val_acc, val_f1 = evaluate(model, val_dl, device, use_amp=use_amp, amp_dtype=amp_dtype)
        print(f"[{run_name}] Epoch {epoch:2d} | val_acc={val_acc:.4f}  val_f1={val_f1:.4f}")
        history.append({"epoch": epoch, "val_acc": val_acc, "val_f1": val_f1})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            ckpt = {
                "state_dict": raw_model.state_dict(),
                "config": {
                    "use_lora": raw_model.backbone.use_lora,
                    "lora_rank": raw_model.backbone.lora_rank,
                    "model_name": raw_model.backbone.model_name,
                    "proj_dim": raw_model.backbone.proj_dim,
                    "max_len": max_len,
                },
            }
            torch.save(ckpt, best_ckpt_path)

    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    best_state = best_ckpt.get("state_dict", best_ckpt) if isinstance(best_ckpt, dict) else best_ckpt
    raw_model.load_state_dict(best_state)

    test_acc, test_f1 = evaluate(model, test_dl, device, use_amp=use_amp, amp_dtype=amp_dtype)
    ood_acc, ood_f1 = evaluate(model, ood_dl, device, use_amp=use_amp, amp_dtype=amp_dtype)

    results = {
        "run": run_name,
        "test_acc": test_acc,
        "test_f1": test_f1,
        "ood_acc": ood_acc,
        "ood_f1": ood_f1,
        "history": history,
    }
    with open(os.path.join(output_dir, f"{run_name}_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[{run_name}] TEST: acc={test_acc:.4f}  f1={test_f1:.4f}")
    print(f"[{run_name}] OOD:  acc={ood_acc:.4f}  f1={ood_f1:.4f}")
    return results


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/data_gp_island")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--output-dir", default="runs/results")
    p.add_argument("--run-name", default="baseline")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--freeze", action="store_true", help="Freeze the backbone")
    p.add_argument("--use-lora", action="store_true")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--attn-impl", default=None)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--model-name", default="microsoft/codebert-base")
    args = p.parse_args()

    finetune_conformance(
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        run_name=args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        freeze_backbone=args.freeze,
        use_lora=args.use_lora,
        max_len=args.max_len,
        num_workers=args.num_workers,
        grad_checkpoint=args.grad_checkpoint,
        local_files_only=args.local_files_only,
        attn_implementation=args.attn_impl,
        compile_model=args.compile,
        model_name=args.model_name,
        lora_rank=args.lora_rank,
    )
