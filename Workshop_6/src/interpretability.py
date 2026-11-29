"""Phase 5: Clinical Interpretability — Transformer Attention Rollout, Integrated Gradients & 5 Failure Modes."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC_DIR = Path(__file__).resolve().parent
W6_ROOT = SRC_DIR.parent
REPO_ROOT = W6_ROOT.parent
for _p in (REPO_ROOT, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from config import (  # noqa: E402
    CHECKPOINTS_DIR,
    INTERP_DIR,
    LM_WINDOW_SIZE,
    PROCESSED_DIR,
    SEED,
    TOP5_SPECIALTIES,
    ensure_dirs,
    read_medical_vocab,
)
from medical_models import MedicalCharTransformerClassifier, sample_doc_chunks  # noqa: E402
from shared.checkpoints import load_checkpoint  # noqa: E402
from shared.device import resolve_device, seed_everything  # noqa: E402
from transfer import ClinicalDocChunkDataset, predict_classifier  # noqa: E402


def compute_attention_rollout(
    model: MedicalCharTransformerClassifier,
    x_chunks: torch.Tensor,
) -> np.ndarray:
    """Compute Transformer Attention Rollout over [1, C, L] without mutating shared/models.py.

    Executes each Pre-LN TransformerEncoderLayer explicitly with need_weights=True to bypass
    PyTorch's fused SDPA fast-path during interpretability inspection.
    """
    model.eval()
    captured: list[torch.Tensor] = []

    with torch.inference_mode():
        b, c, seq_len = x_chunks.shape
        flat = x_chunks.reshape(b * c, seq_len)
        positions = torch.arange(seq_len, device=flat.device)
        h = model.backbone.token_embedding(flat) + model.backbone.position_embedding(positions)
        mask = model.backbone.causal_mask[:seq_len, :seq_len]

        for layer in model.backbone.blocks.layers:
            x_norm = layer.norm1(h)
            attn_out, attn_w = layer.self_attn(
                x_norm,
                x_norm,
                x_norm,
                attn_mask=mask,
                need_weights=True,
                average_attn_weights=False,
            )
            captured.append(attn_w.detach().cpu())  # [C, H, L, L]
            h = h + attn_out
            h = h + layer._ff_block(layer.norm2(h))

    # Attention Rollout (Abnar & Zuidema 2020): multiply (0.5*I + 0.5*mean_head(A_l)) across layers
    eye = torch.eye(seq_len).unsqueeze(0)
    joint = None
    for attn_w in captured:
        a = attn_w.mean(dim=1)  # [C, L, L]
        a = 0.5 * a + 0.5 * eye
        a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        joint = a if joint is None else torch.bmm(a, joint)
    assert joint is not None
    # Importance of each input position = mean attention received across all query positions
    pos_imp = joint.mean(dim=1).numpy()  # [C, L]
    return pos_imp


def compute_integrated_gradients(
    model: MedicalCharTransformerClassifier,
    x_chunks: torch.Tensor,
    target_class: int,
    steps: int = 24,
) -> np.ndarray:
    """Compute Integrated Gradients in continuous token_embedding space -> [C, L] char attributions."""
    model.eval()
    with torch.no_grad():
        emb_target = model.backbone.token_embedding(x_chunks)  # [1, C, L, D]
        emb_base = torch.zeros_like(emb_target)

    total_grad = torch.zeros_like(emb_target)
    for alpha in torch.linspace(0.0, 1.0, steps=steps, device=x_chunks.device):
        interp = (emb_base + alpha * (emb_target - emb_base)).detach().requires_grad_(True)
        logits = model.forward_from_embeddings(interp)
        score = logits[0, target_class]
        grad = torch.autograd.grad(score, interp)[0]
        total_grad += grad.detach()

    avg_grad = total_grad / float(steps)
    ig = ((emb_target - emb_base) * avg_grad).sum(dim=-1).squeeze(0).abs().cpu().numpy()  # [C, L]
    return ig


def extract_top_clinical_terms(
    chunks_text: list[str],
    ig_scores: np.ndarray,
    top_k: int = 8,
) -> list[tuple[str, float]]:
    """Aggregate character-level IG attributions to clinical word/dosage spans."""
    term_scores: dict[str, list[float]] = {}
    for c_idx, txt in enumerate(chunks_text):
        for m in re.finditer(r"[A-Za-z0-9]+(?:[/-][A-Za-z0-9]+)?", txt):
            tok = m.group(0)
            if len(tok) < 2:
                continue
            sc = float(ig_scores[c_idx, m.start() : m.end()].mean())
            term_scores.setdefault(tok, []).append(sc)
    ranked = sorted(
        ((tok, float(np.mean(vals))) for tok, vals in term_scores.items()),
        key=lambda kv: kv[1],
        reverse=True,
    )
    return ranked[:top_k]


def plot_case_panel(
    case_id: int,
    category: str,
    true_label: str,
    pred_label: str,
    pred_prob: float,
    chunk_text: str,
    attn_vec: np.ndarray,
    ig_vec: np.ndarray,
    top_terms: list[tuple[str, float]],
    out_path: Path,
) -> None:
    """Render readable clinical interpretability panel (Attention Rollout + IG + Top Clinical Terms)."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 5.2), dpi=220, gridspec_kw={"height_ratios": [1.0, 1.0, 1.1]})
    chars = list(chunk_text)
    attn_norm = attn_vec / max(1e-8, float(attn_vec.max()))
    ig_norm = ig_vec / max(1e-8, float(ig_vec.max()))

    axes[0].imshow(attn_norm[None, :], aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    axes[0].set_yticks([])
    axes[0].set_xticks(range(len(chars)), chars, fontsize=6.5, family="monospace")
    axes[0].set_title(
        f"Case #{case_id} [{category}] | True: {true_label} | Pred: {pred_label} (p={pred_prob:.3f}) — Attention Rollout",
        fontsize=9,
    )

    axes[1].imshow(ig_norm[None, :], aspect="auto", cmap="PuBu", vmin=0, vmax=1)
    axes[1].set_yticks([])
    axes[1].set_xticks(range(len(chars)), chars, fontsize=6.5, family="monospace")
    axes[1].set_title("Integrated Gradients (Character Attribution in Embedding Space)", fontsize=9)

    terms = [t for t, _ in top_terms][::-1]
    vals = [v for _, v in top_terms][::-1]
    axes[2].barh(terms, vals, color="#2b6cb0")
    axes[2].set_xlabel("Mean Integrated Gradients Attribution")
    axes[2].set_title("Top Attributed Clinical Terms / Dosages Across Document Chunks", fontsize=9)
    axes[2].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_interpretability(device: torch.device) -> dict[str, Any]:
    seed_everything(SEED)
    ensure_dirs()
    med_vocab = read_medical_vocab()
    itos = med_vocab["itos"]
    te_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    te5 = te_df[te_df["y_top5"] >= 0].reset_index(drop=True)

    sd5, meta5 = load_checkpoint(CHECKPOINTS_DIR / "w6_polished_nn_task_a1_top5.pt", device="cpu")
    model = MedicalCharTransformerClassifier(**meta5["hparams"])
    model.load_state_dict(sd5)
    model = model.to(device).eval()

    n_chunks = int(meta5["n_chunks"])
    ds5 = ClinicalDocChunkDataset(
        te5["transcription"].tolist(), te5["y_top5"].to_numpy(), med_vocab["stoi"], n_chunks=n_chunks, jitter=False, seed=SEED
    )
    logits_nn, y_true = predict_classifier(model, DataLoader(ds5, batch_size=64, shuffle=False), device)
    probs_nn = softmax(logits_nn / float(meta5["temperature_nn"]), axis=1)

    tf_pipe = joblib.load(CHECKPOINTS_DIR / "w6_polished_tfidf_task_a1_top5.joblib")
    probs_tf = softmax(
        np.log(np.clip(tf_pipe.predict_proba(te5["transcription"].tolist()), 1e-6, 1.0)) / float(meta5["temperature_tfidf"]),
        axis=1,
    )
    alpha = float(meta5["hybrid_alpha_nn"])
    probs_hyb = alpha * probs_nn + (1.0 - alpha) * probs_tf
    preds_hyb = probs_hyb.argmax(axis=1)

    # Select 12 diverse test cases: 6 TP (covering all 5 specialties + high dose count) + 6 errors (FP/FN)
    correct_idx = np.flatnonzero(preds_hyb == y_true)
    wrong_idx = np.flatnonzero(preds_hyb != y_true)

    selected: list[tuple[int, str]] = []
    for cls_id in range(5):
        cls_corr = [i for i in correct_idx if y_true[i] == cls_id]
        if cls_corr:
            # Prefer a note with numeric dosages for richer clinical inspection
            cls_corr.sort(key=lambda i: int(te5.loc[i, "dose_count"]), reverse=True)
            selected.append((int(cls_corr[0]), "True Positive"))
    # Add 1 extra high-dose TP
    extra_tp = [i for i in correct_idx if i not in {s[0] for s in selected}]
    if extra_tp:
        extra_tp.sort(key=lambda i: int(te5.loc[i, "dose_count"]), reverse=True)
        selected.append((int(extra_tp[0]), "True Positive (High-Dose)"))

    # Add up to 6 misclassifications (FP/FN) sorted by highest confidence error
    wrong_sorted = sorted(wrong_idx.tolist(), key=lambda i: float(probs_hyb[i, preds_hyb[i]]), reverse=True)
    for i in wrong_sorted[:6]:
        selected.append((int(i), "Error (FP/FN)"))

    cases_summary: list[dict[str, Any]] = []
    failure_modes: list[dict[str, Any]] = []

    for rank, (idx, cat) in enumerate(selected, start=1):
        txt = str(te5.loc[idx, "transcription"])
        true_cls = int(y_true[idx])
        pred_cls = int(preds_hyb[idx])
        pred_prob = float(probs_hyb[idx, pred_cls])

        chunks_np = sample_doc_chunks(txt, med_vocab["stoi"], n_chunks=n_chunks, window_size=LM_WINDOW_SIZE)
        x_t = torch.from_numpy(chunks_np).unsqueeze(0).to(device)

        attn_rollout = compute_attention_rollout(model, x_t)  # [C, L]
        ig_scores = compute_integrated_gradients(model, x_t, target_class=pred_cls, steps=20)  # [C, L]

        chunks_text = ["".join(itos[i] for i in row.tolist()) for row in chunks_np]
        best_chunk = int(np.argmax(ig_scores.mean(axis=1)))
        top_terms = extract_top_clinical_terms(chunks_text, ig_scores, top_k=8)

        fig_path = INTERP_DIR / f"case_{rank:02d}_doc{int(te5.loc[idx, 'doc_id'])}.png"
        plot_case_panel(
            case_id=int(te5.loc[idx, "doc_id"]),
            category=cat,
            true_label=TOP5_SPECIALTIES[true_cls],
            pred_label=TOP5_SPECIALTIES[pred_cls],
            pred_prob=pred_prob,
            chunk_text=chunks_text[best_chunk],
            attn_vec=attn_rollout[best_chunk],
            ig_vec=ig_scores[best_chunk],
            top_terms=top_terms,
            out_path=fig_path,
        )

        record = {
            "rank": rank,
            "doc_id": int(te5.loc[idx, "doc_id"]),
            "category": cat,
            "true_specialty": TOP5_SPECIALTIES[true_cls],
            "pred_specialty": TOP5_SPECIALTIES[pred_cls],
            "hybrid_confidence": round(pred_prob, 4),
            "nn_pred": TOP5_SPECIALTIES[int(probs_nn[idx].argmax())],
            "dose_count": int(te5.loc[idx, "dose_count"]),
            "char_len": int(te5.loc[idx, "char_len"]),
            "top_attributed_terms": [t for t, _ in top_terms[:6]],
            "excerpt": txt[:260].replace("\n", " "),
            "figure": str(fig_path.relative_to(REPO_ROOT)),
        }
        cases_summary.append(record)

        if cat.startswith("Error") and len(failure_modes) < 5:
            failure_modes.append(
                {
                    **record,
                    "clinical_risk": (
                        f"Misrouting a {TOP5_SPECIALTIES[true_cls]} note to {TOP5_SPECIALTIES[pred_cls]} "
                        "can delay specialist triage, surgical scheduling, or appropriate medication reconciliation."
                    ),
                    "clinician_detection": (
                        "Attending physician or clinical pharmacist catches mismatch immediately upon reviewing "
                        "the operative/procedure context, anatomical site, and active medication list."
                    ),
                }
            )

    payload = {
        "n_cases_analyzed": len(cases_summary),
        "n_failure_modes_documented": len(failure_modes),
        "cases": cases_summary,
        "failure_modes": failure_modes,
    }
    (INTERP_DIR / "interpretability_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[interpretability] Generated {len(cases_summary)} clinical XAI panels and {len(failure_modes)} failure modes.")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Workshop 6.1 Phase 5: Clinical Interpretability")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device, _ = resolve_device(args.device)
    run_interpretability(device)


if __name__ == "__main__":
    main()
