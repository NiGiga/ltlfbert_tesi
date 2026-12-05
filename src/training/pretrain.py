"""
LTLfBERT - Contrastive Pre-training
Trains the shared siamese encoder with NT-Xent on positive (formula, trace) pairs.
"""

import json
import math
import os
import random
import sys
from collections import defaultdict

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.ltlfbert import LTLfBERT, NTXentLoss


# ─── DATASET & DYNAMIC PADDING ──────────────────────────────────────────────

class LTLfPairDataset(Dataset):
    """Dataset of positive (formula, trace) pairs with one-time pre-tokenization."""

    def __init__(self, json_path, tokenizer, max_len=384):
        with open(json_path) as f:
            raw = json.load(f)
        self.data = [d for d in raw if d["label"] == 1]
        self.max_len = max_len
        self.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

        self.formulas = [d["formula"] for d in self.data]
        # Prefer explicit AST/GP depth from the dataset; fall back to token count if missing
        self.depths = [
            int(d["depth"]) if "depth" in d and d["depth"] is not None else len(d["formula"].split())
            for d in self.data
        ]

        # Pre-tokenize unique formulas and traces once so workers/samplers avoid CPU overhead
        unique_formulas = list(dict.fromkeys(self.formulas))
        unique_traces = list(dict.fromkeys(d["trace"] for d in self.data))

        f_tok = self._batch_tokenize(tokenizer, unique_formulas, max_len)
        t_tok = self._batch_tokenize(tokenizer, unique_traces, max_len)

        f_map = dict(zip(unique_formulas, f_tok))
        t_map = dict(zip(unique_traces, t_tok))

        self.f_ids = [f_map[d["formula"]] for d in self.data]
        self.t_ids = [t_map[d["trace"]] for d in self.data]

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
            "formula_str": self.formulas[idx],
        }


class HardBatchSampler(Sampler):
    """
    Samples batches mixing different formula complexity buckets while avoiding
    duplicate formulas in the same batch (so NT-Xent off-diagonals stay valid negatives).
    """

    def __init__(self, dataset: LTLfPairDataset, batch_size, drop_last=False, rank=0, world_size=1, seed=42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0

        groups = defaultdict(list)
        for idx, depth in enumerate(dataset.depths):
            groups[depth].append(idx)

        self.groups = {k: v for k, v in groups.items()}
        self.keys = sorted(self.groups.keys())

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _build_batches(self):
        rng = random.Random(self.seed + self.epoch)
        keys = self.keys[:]
        rng.shuffle(keys)

        pools = {k: v[:] for k, v in self.groups.items()}
        for v in pools.values():
            rng.shuffle(v)

        batches = []
        batch = []
        seen_formulas = set()
        # Hold indices whose formula collided in the current batch so we can retry them next batch
        deferred = defaultdict(list)

        while keys or any(deferred.values()):
            progress = False
            for k in keys[:]:
                pool = pools[k]
                if not pool:
                    if deferred[k]:
                        pool.extend(deferred.pop(k))
                    else:
                        keys.remove(k)
                        continue

                idx = pool.pop()
                formula = self.dataset.formulas[idx]

                if formula in seen_formulas:
                    deferred[k].append(idx)
                    continue

                batch.append(idx)
                seen_formulas.add(formula)
                progress = True

                if len(batch) == self.batch_size:
                    batches.append(batch)
                    batch = []
                    seen_formulas.clear()
                    # Re-merge deferred items back into pools for the fresh batch
                    for dk, dv in list(deferred.items()):
                        if dv:
                            pools[dk].extend(dv)
                            deferred[dk].clear()
                            if dk not in keys:
                                keys.append(dk)

            if not progress:
                if batch:
                    if not self.drop_last and len(batch) >= 2:
                        batches.append(batch)
                    batch = []
                    seen_formulas.clear()
                    for dk, dv in list(deferred.items()):
                        if dv:
                            pools[dk].extend(dv)
                            deferred[dk].clear()
                            if dk not in keys:
                                keys.append(dk)
                else:
                    # Only colliding duplicates remain in pools/deferred; stop this epoch cleanly
                    break

        if batch and not self.drop_last and len(batch) >= 2:
            batches.append(batch)

        if self.world_size > 1:
            # Keep exact batch count across all DDP ranks so all_reduce / all_gather never hangs
            usable = (len(batches) // self.world_size) * self.world_size
            batches = batches[self.rank : usable : self.world_size]

        return batches

    def __iter__(self):
        yield from self._build_batches()

    def __len__(self):
        n_per_rank = len(self.dataset) // max(1, self.world_size)
        if self.drop_last:
            return n_per_rank // self.batch_size
        return (n_per_rank + self.batch_size - 1) // self.batch_size


def make_collate_fn(pad_token_id=1):
    """Dynamic padding collate function that keeps formulas deduplicated within each batch."""

    def _pad_sequences(seqs):
        max_l = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_l), pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_l), dtype=torch.long)
        for i, seq in enumerate(seqs):
            length = len(seq)
            ids[i, :length] = torch.tensor(seq, dtype=torch.long)
            mask[i, :length] = 1
        return ids, mask

    def collate_fn(batch):
        seen = set()
        filtered = []
        for item in batch:
            f = item["formula_str"]
            if f not in seen:
                seen.add(f)
                filtered.append(item)

        if len(filtered) < 2:
            filtered = batch[:2]

        f_ids, f_mask = _pad_sequences([x["f_ids"] for x in filtered])
        t_ids, t_mask = _pad_sequences([x["t_ids"] for x in filtered])
        return {
            "f_ids": f_ids,
            "f_mask": f_mask,
            "t_ids": t_ids,
            "t_mask": t_mask,
            "formula_str": [x["formula_str"] for x in filtered],
        }

    return collate_fn


# ─── DISTRIBUTED / PRECISION HELPERS ────────────────────────────────────────

def _setup_distributed(device):
    """Initialize DDP when launched via torchrun; otherwise run single-process."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1 and torch.cuda.is_available():
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        is_ddp = True
    else:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        is_ddp = False

    return is_ddp, rank, local_rank, world_size, device


def _resolve_amp(device):
    if not str(device).startswith("cuda"):
        return False, torch.float32, False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


# ─── TRAINING LOOP ──────────────────────────────────────────────────────────

def pretrain(
    data_dir,
    output_dir,
    epochs=10,
    batch_size=32,
    lr=2e-5,
    use_lora=True,
    device=None,
    max_len=384,
    accum_steps=1,
    num_workers=None,
    grad_checkpoint=False,
    local_files_only=False,
    attn_implementation=None,
    compile_model=False,
    model_name="microsoft/codebert-base",
    lora_rank=8,
    align_weight=0.05,
    patience=5,
):
    is_ddp, rank, local_rank, world_size, device = _setup_distributed(device)
    is_main = rank == 0
    use_amp, amp_dtype, use_scaler = _resolve_amp(device)

    if num_workers is None:
        slurm_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or 0)
        num_workers = min(4, slurm_cpus) if slurm_cpus > 0 else min(4, os.cpu_count() or 2)

    if is_main:
        print(
            f"Device: {device} | DDP: {is_ddp} (world_size={world_size}) | "
            f"AMP: {amp_dtype if use_amp else 'off'} | max_len: {max_len} | "
            f"accum_steps: {accum_steps} | workers: {num_workers}"
        )
        os.makedirs(output_dir, exist_ok=True)
    if is_ddp:
        dist.barrier()

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    raw_model = LTLfBERT(
        use_lora=use_lora,
        lora_rank=lora_rank,
        model_name=model_name,
        local_files_only=local_files_only,
        attn_implementation=attn_implementation,
        gradient_checkpointing=grad_checkpoint,
    ).to(device)

    if compile_model and hasattr(torch, "compile"):
        raw_model = torch.compile(raw_model)

    model = (
        DDP(raw_model, device_ids=[local_rank], output_device=local_rank)
        if is_ddp
        else raw_model
    )
    criterion = NTXentLoss(init_temp=0.07, learnable_temp=True, gather_distributed=is_ddp).to(device)

    train_ds = LTLfPairDataset(os.path.join(data_dir, "train.json"), tokenizer, max_len=max_len)
    val_ds = LTLfPairDataset(os.path.join(data_dir, "val.json"), tokenizer, max_len=max_len)
    collate_fn = make_collate_fn(train_ds.pad_token_id)

    train_sampler = HardBatchSampler(
        train_ds,
        batch_size=batch_size,
        drop_last=True,
        rank=rank,
        world_size=world_size,
    )

    pin_mem = str(device).startswith("cuda")
    dl_kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_mem,
        "collate_fn": collate_fn,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        dl_kwargs["prefetch_factor"] = 2

    train_dl = DataLoader(train_ds, batch_sampler=train_sampler, **dl_kwargs)

    # Shard validation evenly in DDP so val_loss matches global progress
    val_sampler = None
    if is_ddp:
        from torch.utils.data.distributed import DistributedSampler
        val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)

    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        drop_last=is_ddp,
        **dl_kwargs,
    )

    # Split parameters cleanly: avoid applying weight decay to bias, LayerNorm, or log_temp
    no_decay_tokens = ("bias", "layernorm", "layer_norm", "log_temp")
    lora_decay, lora_no_decay = [], []
    proj_decay, proj_no_decay = [], []
    other_decay, other_no_decay = [], list(criterion.parameters())

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        low = name.lower()
        is_no_decay = param.ndim == 1 or any(tok in low for tok in no_decay_tokens)
        if "lora" in low:
            (lora_no_decay if is_no_decay else lora_decay).append(param)
        elif "proj_" in low:
            (proj_no_decay if is_no_decay else proj_decay).append(param)
        else:
            (other_no_decay if is_no_decay else other_decay).append(param)

    param_groups = []
    if use_lora:
        if lora_decay:
            param_groups.append({"params": lora_decay, "lr": 1e-4, "weight_decay": 0.01})
        if lora_no_decay:
            param_groups.append({"params": lora_no_decay, "lr": 1e-4, "weight_decay": 0.0})
        if proj_decay:
            param_groups.append({"params": proj_decay, "lr": 1e-4, "weight_decay": 0.01})
        if proj_no_decay:
            param_groups.append({"params": proj_no_decay, "lr": 1e-4, "weight_decay": 0.0})
        if other_decay:
            param_groups.append({"params": other_decay, "lr": 1e-5, "weight_decay": 0.01})
        if other_no_decay:
            param_groups.append({"params": other_no_decay, "lr": 1e-5, "weight_decay": 0.0})
        if is_main:
            print("Optimizer Config: LoRA LR=1e-4, Proj LR=1e-4, Other LR=1e-5 (no_decay separated)")
    else:
        if other_decay:
            param_groups.append({"params": other_decay, "lr": lr, "weight_decay": 0.01})
        if other_no_decay:
            param_groups.append({"params": other_no_decay, "lr": lr, "weight_decay": 0.0})
        if proj_decay:
            param_groups.append({"params": proj_decay, "lr": lr * 5, "weight_decay": 0.01})
        if proj_no_decay:
            param_groups.append({"params": proj_no_decay, "lr": lr * 5, "weight_decay": 0.0})
        if is_main:
            print(f"Optimizer Config: Backbone LR={lr}, Proj LR={lr * 5} (no_decay separated)")

    optimizer = optim.AdamW(param_groups)

    steps_per_epoch = max(1, math.ceil(len(train_dl) / accum_steps))
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * 0.1)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_val_loss = float("inf")
    history = []
    scaler = GradScaler("cuda", enabled=use_scaler)
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        criterion.train()
        optimizer.zero_grad(set_to_none=True)

        train_loss = 0.0
        train_contrastive = 0.0
        train_align = 0.0
        n_train_batches = 0

        for step, batch in enumerate(train_dl):
            n_train_batches += 1
            f_ids = batch["f_ids"].to(device, non_blocking=True)
            f_mask = batch["f_mask"].to(device, non_blocking=True)
            t_ids = batch["t_ids"].to(device, non_blocking=True)
            t_mask = batch["t_mask"].to(device, non_blocking=True)

            with autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                z_f, z_t = model(f_ids, f_mask, t_ids, t_mask)
                contrastive_loss = criterion(z_f, z_t)
                align_loss = 1.0 - F.cosine_similarity(z_f.float(), z_t.float(), dim=-1).mean()
                raw_loss = contrastive_loss + align_weight * align_loss
                loss = raw_loss / accum_steps

            scaler.scale(loss).backward()

            is_last_step = (step + 1) == len(train_dl)
            if (step + 1) % accum_steps == 0 or is_last_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            train_loss += raw_loss.item()
            train_contrastive += contrastive_loss.item()
            train_align += align_loss.item()

        n_train_batches = max(1, n_train_batches)
        train_loss /= n_train_batches
        train_contrastive /= n_train_batches
        train_align /= n_train_batches

        model.eval()
        criterion.eval()
        val_loss = 0.0
        val_contrastive = 0.0
        val_align = 0.0
        n_val_batches = 0

        with torch.no_grad():
            for batch in val_dl:
                n_val_batches += 1
                f_ids = batch["f_ids"].to(device, non_blocking=True)
                f_mask = batch["f_mask"].to(device, non_blocking=True)
                t_ids = batch["t_ids"].to(device, non_blocking=True)
                t_mask = batch["t_mask"].to(device, non_blocking=True)

                with autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    z_f, z_t = model(f_ids, f_mask, t_ids, t_mask)
                    contrastive_loss = criterion(z_f, z_t)
                    align_loss = 1.0 - F.cosine_similarity(z_f.float(), z_t.float(), dim=-1).mean()
                    batch_val_loss = contrastive_loss + align_weight * align_loss

                val_loss += batch_val_loss.item()
                val_contrastive += contrastive_loss.item()
                val_align += align_loss.item()

        n_val_batches = max(1, n_val_batches)
        if is_ddp:
            stats = torch.tensor(
                [train_loss, train_contrastive, train_align, val_loss, val_contrastive, val_align, float(n_val_batches)],
                device=device,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            train_loss, train_contrastive, train_align = (stats[:3] / world_size).tolist()
            val_loss, val_contrastive, val_align = (stats[3:6] / stats[6]).tolist()
        else:
            val_loss /= n_val_batches
            val_contrastive /= n_val_batches
            val_align /= n_val_batches

        temp = criterion.temperature.item()
        if is_main:
            print(
                f"Epoch {epoch:3d} | "
                f"train={train_loss:.4f} (ctr={train_contrastive:.4f}, align={train_align:.4f}) | "
                f"val={val_loss:.4f} (ctr={val_contrastive:.4f}, align={val_align:.4f}) | "
                f"temp={temp:.4f} | align_w={align_weight:.3f}"
            )
            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_contrastive": train_contrastive,
                "train_align": train_align,
                "val_loss": val_loss,
                "val_contrastive": val_contrastive,
                "val_align": val_align,
                "temperature": temp,
                "align_weight": align_weight,
            })

        stop_flag = False
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            if is_main:
                base_mod = raw_model._orig_mod if hasattr(raw_model, "_orig_mod") else raw_model
                ckpt = {
                    "state_dict": base_mod.state_dict(),
                    "config": {
                        "use_lora": base_mod.use_lora,
                        "lora_rank": base_mod.lora_rank,
                        "model_name": base_mod.model_name,
                        "proj_dim": base_mod.proj_dim,
                        "max_len": max_len,
                    },
                }
                torch.save(ckpt, os.path.join(output_dir, "ltlfbert_best.pt"))
                print(f"  -> Checkpoint saved (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if is_main:
                print(f"  Early stopping counter: {patience_counter} / {patience}")
            if patience_counter >= patience:
                if is_main:
                    print("  Early stopping triggered!")
                stop_flag = True

        if is_ddp:
            flag_t = torch.tensor([int(stop_flag)], device=device)
            dist.broadcast(flag_t, src=0)
            stop_flag = bool(flag_t.item())

        if stop_flag:
            break

    if is_main:
        with open(os.path.join(output_dir, "pretrain_history.json"), "w") as f:
            json.dump(history, f, indent=2)

    if is_ddp:
        dist.barrier()

    return history


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/data_gp_island")
    p.add_argument("--output-dir", default="runs/checkpoints")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--accum-steps", type=int, default=1)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--no-lora", action="store_true")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--attn-impl", default=None)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--model-name", default="microsoft/codebert-base")
    args = p.parse_args()

    pretrain(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        use_lora=not args.no_lora,
        max_len=args.max_len,
        accum_steps=args.accum_steps,
        num_workers=args.num_workers,
        grad_checkpoint=args.grad_checkpoint,
        local_files_only=args.local_files_only,
        attn_implementation=args.attn_impl,
        compile_model=args.compile,
        model_name=args.model_name,
        lora_rank=args.lora_rank,
    )
