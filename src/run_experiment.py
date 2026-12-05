#!/usr/bin/env python3
"""
LTLfBERT - End-to-end Experiment Runner
Runs sequentially:
  1. Dataset check / generation (if missing)
  2. Contrastive pre-training (LTLfBERT)
  3. Supervised fine-tuning: baseline vs pre-trained LTLfBERT
  4. Retrieval & latent-space evaluation
"""

import argparse
import gc
import json
import os
import sys

import torch
import torch.distributed as dist

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Ensure repository root and src/ are on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
for p in [REPO_ROOT, SRC_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)


def main():
    p = argparse.ArgumentParser(description="LTLfBERT Experiment Runner")
    p.add_argument("--quick", action="store_true", help="Quick mode for CPU/debug runs")
    p.add_argument("--no-lora", action="store_true", help="Disable LoRA (full fine-tuning)")
    p.add_argument("--lora-rank", type=int, default=8, help="LoRA rank")
    p.add_argument("--force-data", action="store_true", help="Force dataset regeneration")
    p.add_argument("--data-dir", default=None, help="Dataset directory (default: data/data_gp_island if present)")
    p.add_argument("--output-root", default="runs", help="Root directory for checkpoints and results")
    p.add_argument("--batch-size", type=int, default=64, help="Per-GPU physical batch size")
    p.add_argument("--accum-steps", type=int, default=1, help="Gradient accumulation steps for pretraining")
    p.add_argument("--max-len", type=int, default=384, help="Max token length for formulas and traces")
    p.add_argument("--pretrain-epochs", type=int, default=None, help="Override pretraining epochs")
    p.add_argument("--finetune-epochs", type=int, default=None, help="Override fine-tuning epochs")
    p.add_argument("--pretrain-lr", type=float, default=2e-5, help="Pretraining base LR (when --no-lora)")
    p.add_argument("--finetune-lr", type=float, default=3e-5, help="Fine-tuning head LR")
    p.add_argument("--formulas", type=int, default=20000, help="Number of formulas (only if generating data)")
    p.add_argument("--num-workers", type=int, default=None, help="DataLoader workers")
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing (saves VRAM, ~25% slower)")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile")
    p.add_argument("--attn-impl", default=None, help="Attention backend (e.g. sdpa, flash_attention_2)")
    p.add_argument("--model-name", default="microsoft/codebert-base", help="HF model name or local path")
    p.add_argument("--local-files-only", action="store_true", help="Load HF weights/tokenizer offline from local cache")
    p.add_argument("--skip-pretrain", action="store_true", help="Skip contrastive pretraining")
    p.add_argument("--skip-baseline", action="store_true", help="Skip baseline fine-tuning")
    args = p.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    is_main = rank == 0

    mode = "quick" if args.quick else "comp"
    default_gp_dir = os.path.join(REPO_ROOT, "data", "data_gp_island")
    if args.data_dir is not None:
        DATA = args.data_dir
    elif os.path.exists(os.path.join(default_gp_dir, "train.json")) and not args.quick:
        DATA = default_gp_dir
    else:
        DATA = os.path.join(args.output_root, f"data_{mode}")

    CKPT = os.path.join(args.output_root, f"checkpoints_{mode}")
    OUTDIR = os.path.join(args.output_root, f"results_{mode}")

    N_FORMULAS = 5000 if args.quick else args.formulas
    PRETRAIN_EPOCHS = args.pretrain_epochs if args.pretrain_epochs is not None else (5 if args.quick else 20)
    FINETUNE_EPOCHS = args.finetune_epochs if args.finetune_epochs is not None else (3 if args.quick else 12)
    BATCH = 16 if args.quick else args.batch_size
    USE_LORA = not args.no_lora

    if is_main:
        print(
            f"Starting {mode.upper()} run | data={DATA} | out={OUTDIR} | "
            f"batch={BATCH} (accum={args.accum_steps}) | max_len={args.max_len} | lora={USE_LORA}"
        )
        os.makedirs(DATA, exist_ok=True)
        os.makedirs(CKPT, exist_ok=True)
        os.makedirs(OUTDIR, exist_ok=True)

    # ── 1. Dataset ──────────────────────────────────────────────────────────
    if is_main:
        print("\n" + "=" * 60 + "\nSTEP 1: Dataset\n" + "=" * 60)
        train_file = os.path.join(DATA, "train.json")
        if os.path.exists(train_file) and not args.force_data:
            print(f"Dataset found in '{DATA}'. Skipping generation.")
        else:
            print(f"Generating {N_FORMULAS} formulas...")
            try:
                from src.data.generate_dataset import generate_dataset
            except ImportError:
                from data.generate_dataset import generate_dataset
            generate_dataset(n_formulas=N_FORMULAS, output_dir=DATA)

    # ── 2. Pre-training ─────────────────────────────────────────────────────
    if is_main:
        print("\n" + "=" * 60 + "\nSTEP 2: Contrastive Pre-training (LTLfBERT)\n" + "=" * 60)
    if not args.skip_pretrain:
        from src.training.pretrain import pretrain

        pretrain(
            data_dir=DATA,
            output_dir=CKPT,
            epochs=PRETRAIN_EPOCHS,
            batch_size=BATCH,
            lr=args.pretrain_lr,
            use_lora=USE_LORA,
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
    elif is_main:
        print("Pre-training skipped.")

    # Tear down DDP after pretraining so fine-tuning and evaluation run cleanly on rank 0
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    if not is_main:
        return

    # ── Free VRAM between pretraining and fine-tuning ───────────────────────
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        free_gb = torch.cuda.mem_get_info()[0] / 1e9
        print(f"Free VRAM before fine-tuning: {free_gb:.2f} GB")

    # ── 3. Fine-tuning ──────────────────────────────────────────────────────
    from src.training.finetune import finetune_conformance

    if not args.skip_baseline:
        print("\n" + "=" * 60 + "\nSTEP 3a: Fine-tuning Baseline (CodeBERT)\n" + "=" * 60)
        res_base = finetune_conformance(
            data_dir=DATA,
            checkpoint_path=None,
            output_dir=OUTDIR,
            run_name="baseline",
            epochs=FINETUNE_EPOCHS,
            batch_size=BATCH,
            use_lora=False,
            lr=1e-4,
            max_len=args.max_len,
            num_workers=args.num_workers,
            grad_checkpoint=args.grad_checkpoint,
            local_files_only=args.local_files_only,
            attn_implementation=args.attn_impl,
            compile_model=args.compile,
            model_name=args.model_name,
        )
    else:
        base_path = os.path.join(OUTDIR, "baseline_results.json")
        if os.path.exists(base_path):
            with open(base_path) as f:
                res_base = json.load(f)
        else:
            res_base = {"test_acc": 0.0, "test_f1": 0.0, "ood_acc": 0.0, "ood_f1": 0.0}
        print("Baseline skipped; loaded previous results (or defaults).")

    print("\n" + "=" * 60 + "\nSTEP 3b: Fine-tuning Pre-trained LTLfBERT\n" + "=" * 60)
    res_ltlf = finetune_conformance(
        data_dir=DATA,
        checkpoint_path=os.path.join(CKPT, "ltlfbert_best.pt"),
        output_dir=OUTDIR,
        run_name="ltlfbert",
        epochs=FINETUNE_EPOCHS,
        batch_size=BATCH,
        use_lora=USE_LORA,
        lr=args.finetune_lr,
        max_len=args.max_len,
        num_workers=args.num_workers,
        grad_checkpoint=args.grad_checkpoint,
        local_files_only=args.local_files_only,
        attn_implementation=args.attn_impl,
        compile_model=args.compile,
        model_name=args.model_name,
        lora_rank=args.lora_rank,
    )

    # ── 4. Full Evaluation & Comparison ─────────────────────────────────────
    print("\n" + "=" * 60 + "\nSTEP 4: Full Evaluation\n" + "=" * 60)
    from src.evaluation.full_evaluation import full_evaluation

    full_evaluation(
        data_dir=DATA,
        baseline_ckpt=os.path.join(OUTDIR, "baseline_best.pt"),
        ltlfbert_ckpt=os.path.join(OUTDIR, "ltlfbert_best.pt"),
        output_dir=OUTDIR,
        max_len=args.max_len,
        batch_size=BATCH,
        local_files_only=args.local_files_only,
        attn_implementation=args.attn_impl,
        model_name=args.model_name,
    )

    # ── Final Summary ───────────────────────────────────────────────────────
    delta_acc = (res_ltlf["test_acc"] - res_base["test_acc"]) * 100
    delta_f1 = (res_ltlf["test_f1"] - res_base["test_f1"]) * 100
    print("\n" + "=" * 60 + "\nFINAL SUMMARY\n" + "=" * 60)
    print(f"  Delta accuracy = {delta_acc:+.2f}pp | Delta F1 = {delta_f1:+.2f}pp")
    print(f"  OOD Generalization: Baseline {res_base['ood_acc']:.4f} -> LTLfBERT {res_ltlf['ood_acc']:.4f}")
    summary = {"baseline": res_base, "ltlfbert": res_ltlf, "delta_acc_pp": delta_acc}
    with open(os.path.join(OUTDIR, "final_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to: {OUTDIR}/")


if __name__ == "__main__":
    main()
