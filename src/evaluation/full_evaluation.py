"""
LTLfBERT - Complete Evaluation Script
- Task C: Retrieval (MRR, Recall@1, Recall@10)
- Latent space analysis: PCA + t-SNE
- Comparison: baseline vs LTLfBERT
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.amp import autocast
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.ltlfbert import LTLfBERT, load_ltlfbert_checkpoint


def _encode_texts(model, texts, kind, tokenizer, device, max_len=384, batch_size=64):
    """Batched encoding with dynamic padding and mixed precision."""
    model.eval()
    use_amp = str(device).startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    encode_fn = model.encode_formula if kind == "formula" else model.encode_trace

    chunks = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_len,
            )
            ids = enc["input_ids"].to(device, non_blocking=True)
            mask = enc["attention_mask"].to(device, non_blocking=True)
            with autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                z = encode_fn(ids, mask)
            chunks.append(z.float().cpu().numpy())

    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, model.proj_dim), dtype=np.float32)


# ─── RETRIEVAL ───────────────────────────────────────────────────────────────

def retrieval_metrics(model, dataset, tokenizer, device, max_items=500, max_len=384, batch_size=64):
    """
    Task C: given a formula, retrieve its satisfying trace in latent space.
    Computes MRR and Recall@K over a subset of items.
    """
    pos_items = [d for d in dataset if d["label"] == 1][:max_items]
    neg_items = [d for d in dataset if d["label"] == 0][:max_items]

    f_embs = _encode_texts(
        model, [d["formula"] for d in pos_items], "formula", tokenizer, device, max_len=max_len, batch_size=batch_size
    )  # (N, proj_dim)

    gallery = pos_items + neg_items
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(gallery))
    gallery = [gallery[i] for i in perm]

    t_embs = _encode_texts(
        model, [d["trace"] for d in gallery], "trace", tokenizer, device, max_len=max_len, batch_size=batch_size
    )  # (M, proj_dim)

    sims_matrix = f_embs @ t_embs.T  # (N, M)
    gallery_traces = [d["trace"] for d in gallery]

    mrr_sum, r1, r10 = 0.0, 0, 0
    for i, item in enumerate(pos_items):
        target_trace = item["trace"]
        order = np.argsort(-sims_matrix[i])
        for rank, j in enumerate(order, 1):
            if gallery_traces[j] == target_trace:
                mrr_sum += 1.0 / rank
                if rank == 1:
                    r1 += 1
                if rank <= 10:
                    r10 += 1
                break

    n = max(1, len(pos_items))
    return {"MRR": mrr_sum / n, "Recall@1": r1 / n, "Recall@10": r10 / n}


# ─── LATENT SPACE ────────────────────────────────────────────────────────────

def extract_embeddings(model, data, tokenizer, device, max_items=300, max_len=384, batch_size=64):
    """Extract formula embeddings in batches for visualization."""
    items = data[:max_items]
    embs = _encode_texts(
        model, [d["formula"] for d in items], "formula", tokenizer, device, max_len=max_len, batch_size=batch_size
    )
    labels = np.array([d["label"] for d in items])
    depths = np.array([d.get("depth", 0) for d in items])
    return embs, labels, depths


def plot_latent_space(embs, labels, depths, title, output_path):
    """PCA + t-SNE of the latent space colored by conformance label."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    pca = PCA(n_components=2)
    pca_embs = pca.fit_transform(embs)
    colors = ["#e74c3c" if l == 1 else "#3498db" for l in labels]
    axes[0].scatter(pca_embs[:, 0], pca_embs[:, 1], c=colors, alpha=0.6, s=15)
    axes[0].set_title(f"PCA (explained var: {sum(pca.explained_variance_ratio_) * 100:.1f}%)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    patch_sat = mpatches.Patch(color="#e74c3c", label="SAT (label=1)")
    patch_unk = mpatches.Patch(color="#3498db", label="UNSAT (label=0)")
    axes[0].legend(handles=[patch_sat, patch_unk], fontsize=8)

    tsne = TSNE(n_components=2, perplexity=min(30, max(5, len(embs) // 4)), random_state=42, max_iter=500)
    tsne_embs = tsne.fit_transform(embs)
    axes[1].scatter(tsne_embs[:, 0], tsne_embs[:, 1], c=colors, alpha=0.6, s=15)
    axes[1].set_title("t-SNE")
    axes[1].set_xlabel("Dim 1")
    axes[1].set_ylabel("Dim 2")
    axes[1].legend(handles=[patch_sat, patch_unk], fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {output_path}")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def full_evaluation(
    data_dir="data/data_gp_island",
    baseline_ckpt=None,
    ltlfbert_ckpt=None,
    output_dir="runs/results",
    device=None,
    max_len=384,
    batch_size=64,
    local_files_only=False,
    attn_implementation=None,
    model_name="microsoft/codebert-base",
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)

    with open(os.path.join(data_dir, "test.json")) as f:
        test_data = json.load(f)
    with open(os.path.join(data_dir, "ood.json")) as f:
        ood_data = json.load(f)

    report = {}

    for run_name, ckpt_path in [("baseline", baseline_ckpt), ("ltlfbert", ltlfbert_ckpt)]:
        print(f"\n=== Evaluation: {run_name} ===")
        if ckpt_path and os.path.exists(ckpt_path):
            # Auto-detect PEFT/LoRA keys and merge adapters cleanly for fast inference
            model, _ = load_ltlfbert_checkpoint(
                ckpt_path,
                model_name=model_name,
                local_files_only=local_files_only,
                attn_implementation=attn_implementation,
                merge_lora_weights=True,
            )
        else:
            model = LTLfBERT(
                use_lora=False,
                model_name=model_name,
                local_files_only=local_files_only,
                attn_implementation=attn_implementation,
            )
        model = model.to(device)

        ret_test = retrieval_metrics(model, test_data, tokenizer, device, max_len=max_len, batch_size=batch_size)
        ret_ood = retrieval_metrics(model, ood_data, tokenizer, device, max_len=max_len, batch_size=batch_size)
        print(f"  Retrieval TEST: {ret_test}")
        print(f"  Retrieval OOD:  {ret_ood}")

        embs, labels, depths = extract_embeddings(model, test_data, tokenizer, device, max_len=max_len, batch_size=batch_size)
        plot_latent_space(
            embs,
            labels,
            depths,
            title=f"Latent Space – {run_name}",
            output_path=os.path.join(output_dir, f"latent_{run_name}.png"),
        )

        report[run_name] = {"retrieval_test": ret_test, "retrieval_ood": ret_ood}

    with open(os.path.join(output_dir, "evaluation_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 50)
    print("COMPARISON BASELINE vs LTLfBERT")
    print("=" * 50)
    for metric in ["MRR", "Recall@1", "Recall@10"]:
        b = report.get("baseline", {}).get("retrieval_test", {}).get(metric, 0)
        l = report.get("ltlfbert", {}).get("retrieval_test", {}).get(metric, 0)
        delta = (l - b) * 100
        print(f"  {metric:12s} | baseline={b:.3f}  ltlfbert={l:.3f}  delta={delta:+.1f}pp")

    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/data_gp_island")
    p.add_argument("--baseline-ckpt", default=None)
    p.add_argument("--ltlfbert-ckpt", default=None)
    p.add_argument("--output-dir", default="runs/results")
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--attn-impl", default=None)
    p.add_argument("--model-name", default="microsoft/codebert-base")
    args = p.parse_args()
    full_evaluation(
        data_dir=args.data_dir,
        baseline_ckpt=args.baseline_ckpt,
        ltlfbert_ckpt=args.ltlfbert_ckpt,
        output_dir=args.output_dir,
        max_len=args.max_len,
        batch_size=args.batch_size,
        local_files_only=args.local_files_only,
        attn_implementation=args.attn_impl,
        model_name=args.model_name,
    )
