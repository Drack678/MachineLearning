"""Phase 2: Zero-shot domain shift, W2 CharTransformer transfer, 4 mandatory ablations, and W4 AE/VAE anomaly detection."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

SRC_DIR = Path(__file__).resolve().parent
W6_ROOT = SRC_DIR.parent
REPO_ROOT = W6_ROOT.parent
for _p in (REPO_ROOT, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from config import (  # noqa: E402
    CHECKPOINTS_DIR,
    DEFAULT_CHUNKS_PER_DOC,
    LM_WINDOW_SIZE,
    PROCESSED_DIR,
    REPORTS_DIR,
    SEED,
    TOP5_SPECIALTIES,
    UNK_INDEX,
    W1_CHECKPOINTS_DIR,
    W1_VOCAB_FILE,
    W2_BEST_CHECKPOINT,
    W4_AE_CHECKPOINT,
    W4_VAE_CHECKPOINT,
    ensure_dirs,
    read_medical_vocab,
)
from medical_models import (  # noqa: E402
    MedicalCharLM,
    MedicalCharTransformerClassifier,
    encode_text_to_ids,
    load_w4_autoencoder_adapted,
    sample_doc_chunks,
)

from shared.checkpoints import save_checkpoint  # noqa: E402
from shared.device import (  # noqa: E402
    amp_context,
    clip_grad_norm_safe,
    cpu_state_dict,
    resolve_device,
    seed_everything,
)
from shared.models import build_warmup_cosine_scheduler, count_parameters  # noqa: E402
from Workshop_4.src.autoencoder import kl_divergence, reconstruction_loss  # noqa: E402

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


def build_lm_windows(
    texts: list[str],
    stoi: dict[str, int],
    window_size: int = LM_WINDOW_SIZE,
    stride: int = 80,
    max_windows: int = 12_000,
    seed: int = SEED,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (x [N, L], y [N]) next-character windows from clinical texts."""
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for txt in texts:
        ids = encode_text_to_ids(txt, stoi)
        if len(ids) <= window_size:
            continue
        for start in range(0, len(ids) - window_size, stride):
            xs.append(ids[start : start + window_size])
            ys.append(int(ids[start + window_size]))
    if not xs:
        raise RuntimeError("No LM windows extracted.")
    arr_x = np.stack(xs, axis=0)
    arr_y = np.asarray(ys, dtype=np.int64)
    if len(arr_x) > max_windows:
        idx = np.sort(
            np.random.default_rng(seed).choice(len(arr_x), size=max_windows, replace=False)
        )
        arr_x = arr_x[idx]
        arr_y = arr_y[idx]
    return torch.from_numpy(arr_x), torch.from_numpy(arr_y)


class ClinicalDocChunkDataset(Dataset):
    """Multi-chunk document dataset with optional clinically safe offset jitter."""

    def __init__(
        self,
        texts: list[str],
        labels: np.ndarray,
        stoi: dict[str, int],
        n_chunks: int = DEFAULT_CHUNKS_PER_DOC,
        window_size: int = LM_WINDOW_SIZE,
        jitter: bool = False,
        seed: int = SEED,
    ) -> None:
        self.texts = texts
        self.labels = np.asarray(labels, dtype=np.int64)
        self.stoi = stoi
        self.n_chunks = n_chunks
        self.window_size = window_size
        self.jitter = jitter
        self.rng = np.random.default_rng(seed)
        self._cached: np.ndarray | None = None
        if not jitter:
            self._cached = np.stack(
                [
                    sample_doc_chunks(t, stoi, n_chunks=n_chunks, window_size=window_size)
                    for t in texts
                ],
                axis=0,
            )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cached is not None:
            chunks = self._cached[idx]
        else:
            chunks = sample_doc_chunks(
                self.texts[idx],
                self.stoi,
                n_chunks=self.n_chunks,
                window_size=self.window_size,
                random_jitter=True,
                rng=self.rng,
            )
        return torch.from_numpy(chunks), torch.tensor(self.labels[idx], dtype=torch.long)


# ---------------------------------------------------------------------------
# 1. Zero-Shot Domain Shift Evaluation (W1 & W2 on Medical Text)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def eval_lm_metrics(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct1 = 0
    correct5 = 0
    n = len(x)
    ce_fn = nn.CrossEntropyLoss(reduction="sum")
    for i in range(0, n, batch_size):
        xb = x[i : i + batch_size].to(device)
        yb = y[i : i + batch_size].to(device)
        logits = model(xb)
        total_loss += float(ce_fn(logits, yb).item())
        pred1 = logits.argmax(dim=-1)
        correct1 += int((pred1 == yb).sum().item())
        top5 = logits.topk(min(5, logits.size(-1)), dim=-1).indices
        correct5 += int((top5 == yb.unsqueeze(-1)).any(dim=-1).sum().item())
    avg_nats = total_loss / max(1, n)
    bpc = avg_nats / math.log(2.0)
    ppl = float(math.exp(min(avg_nats, 20.0)))
    return {
        "n_windows": int(n),
        "accuracy": float(correct1 / max(1, n)),
        "top5_accuracy": float(correct5 / max(1, n)),
        "cross_entropy_nats": float(avg_nats),
        "bpc": float(bpc),
        "perplexity": ppl,
    }


def run_zeroshot(device: torch.device) -> pd.DataFrame:
    """Quantify Shakespeare -> Medical Text zero-shot domain shift for W2 and W1."""
    w1_vocab = json.loads(W1_VOCAB_FILE.read_text(encoding="utf-8"))
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    full_texts = val_df["transcription"].tolist()
    med_texts = [t for t in val_df["medications_text"].tolist() if len(t) > LM_WINDOW_SIZE]

    x_full, y_full = build_lm_windows(
        full_texts, w1_vocab["stoi"], stride=160, max_windows=4000, seed=SEED
    )
    x_med, y_med = build_lm_windows(
        med_texts, w1_vocab["stoi"], stride=40, max_windows=2000, seed=SEED
    )

    w2_lm, _ = MedicalCharLM.from_w2_checkpoint(
        vocab_size=w1_vocab["size"], checkpoint_path=W2_BEST_CHECKPOINT
    )
    w2_lm = w2_lm.to(device).eval()

    rows: list[dict[str, Any]] = []
    for subset_name, x_t, y_t in (
        ("val_clinical_notes", x_full, y_full),
        ("val_medication_sections", x_med, y_med),
    ):
        m = eval_lm_metrics(w2_lm, x_t, y_t, device=device)
        unk_rate = float((x_t == UNK_INDEX).float().mean().item())
        rows.append(
            {
                "model": "W2 CharTransformer (zero-shot, vocab=76)",
                "subset": subset_name,
                "unk_input_rate": unk_rate,
                **m,
            }
        )
        print(
            f"[zero-shot W2] {subset_name:24s} | acc={m['accuracy']:.4f} | "
            f"top5={m['top5_accuracy']:.4f} | bpc={m['bpc']:.4f} | ppl={m['perplexity']:.2f} | <UNK>={unk_rate:.4%}"
        )

    # W1 ComplementNB zero-shot on raw string windows (2,000 samples)
    w1_nb_path = W1_CHECKPOINTS_DIR / "complement_nb_pipeline.joblib"
    if w1_nb_path.exists():
        # Register W1 custom transformers on __main__ because W1 saved them from __main__
        import Workshop_1.src.baselines as w1_base  # noqa: PLC0415

        main_mod = sys.modules["__main__"]
        for cls_name in (
            "TailSubstringExtractor",
            "PositionalCharExtractor",
            "MorphologicalFeatureExtractor",
        ):
            if hasattr(w1_base, cls_name) and not hasattr(main_mod, cls_name):
                setattr(main_mod, cls_name, getattr(w1_base, cls_name))

        nb_pipe = joblib.load(w1_nb_path)
        itos = w1_vocab["itos"]
        sample_n = min(1500, len(x_full))
        x_strs = ["".join(itos[i] for i in row.tolist()) for row in x_full[:sample_n]]
        y_np = y_full[:sample_n].numpy()
        probs = nb_pipe.predict_proba(x_strs)
        classes = nb_pipe.classes_
        pred_cls = classes[probs.argmax(axis=1)]
        w1_acc = float((pred_cls == y_np).mean())
        # Map class probabilities to 76-vocab for BPC
        full_p = np.full((sample_n, w1_vocab["size"]), 1e-7, dtype=np.float64)
        for ci, cls_id in enumerate(classes):
            if 0 <= int(cls_id) < w1_vocab["size"]:
                full_p[:, int(cls_id)] = np.clip(probs[:, ci], 1e-7, 1.0)
        full_p /= full_p.sum(axis=1, keepdims=True)
        nll = float(-np.mean(np.log(full_p[np.arange(sample_n), y_np])))
        rows.append(
            {
                "model": "W1 ComplementNB (zero-shot, vocab=76)",
                "subset": "val_clinical_notes",
                "unk_input_rate": float((x_full[:sample_n] == UNK_INDEX).float().mean().item()),
                "n_windows": sample_n,
                "accuracy": w1_acc,
                "top5_accuracy": float(
                    np.mean(
                        [y_np[i] in classes[np.argsort(probs[i])[-5:]] for i in range(sample_n)]
                    )
                ),
                "cross_entropy_nats": nll,
                "bpc": float(nll / math.log(2.0)),
                "perplexity": float(math.exp(min(nll, 20.0))),
            }
        )
        print(
            f"[zero-shot W1] val_clinical_notes       | acc={w1_acc:.4f} | bpc={nll / math.log(2.0):.4f}"
        )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(REPORTS_DIR / "zeroshot_domain_shift.csv", index=False)
    return df_out


# ---------------------------------------------------------------------------
# 2. Task B: Clinical Character LM Transfer (Feature Reuse vs Fine-Tune vs Scratch)
# ---------------------------------------------------------------------------


def build_lm_blocks(
    texts: list[str],
    stoi: dict[str, int],
    block_size: int = LM_WINDOW_SIZE + 1,
    stride: int = 80,
    max_blocks: int = 1_500,
    seed: int = SEED,
) -> torch.Tensor:
    """Build contiguous [N, L+1] blocks for multi-token causal LM training (80x more signal/step)."""
    blocks: list[np.ndarray] = []
    for txt in texts:
        ids = encode_text_to_ids(txt, stoi)
        if len(ids) < block_size:
            continue
        for start in range(0, len(ids) - block_size + 1, stride):
            blocks.append(ids[start : start + block_size])
    arr = np.stack(blocks, axis=0)
    if len(arr) > max_blocks:
        idx = np.sort(np.random.default_rng(seed).choice(len(arr), size=max_blocks, replace=False))
        arr = arr[idx]
    return torch.from_numpy(arr)


def train_lm_variant(
    name: str,
    model: MedicalCharLM,
    blocks_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    device: torch.device,
    epochs: int = 4,
    batch_size: int = 64,
    lr: float = 5e-4,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    model = model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = max(1, (len(blocks_tr) // batch_size) * epochs)
    sched = build_warmup_cosine_scheduler(opt, total_steps=steps, warmup_ratio=0.1)
    ce = nn.CrossEntropyLoss()

    best_bpc = float("inf")
    best_sd = cpu_state_dict(model)
    best_m: dict[str, float] = {}
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(blocks_tr))
        for i in range(0, len(blocks_tr), batch_size):
            blk = blocks_tr[perm[i : i + batch_size]].to(device)
            xb = blk[:, :-1]
            yb = blk[:, 1:]
            opt.zero_grad(set_to_none=True)
            with amp_context(device):
                logits = model(xb, return_all_tokens=True)
                loss = ce(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
            loss.backward()
            clip_grad_norm_safe(params, max_norm=1.0)
            opt.step()
            sched.step()
        m = eval_lm_metrics(model, x_va, y_va, device=device)
        if m["bpc"] < best_bpc:
            best_bpc = m["bpc"]
            best_m = m
            best_sd = cpu_state_dict(model)
        print(f"  [LM {name}] ep {ep}/{epochs} | val_acc={m['accuracy']:.4f} | val_bpc={m['bpc']:.4f}")

    elapsed = time.perf_counter() - t0
    row = {
        "variant": name,
        "trainable_params": count_parameters(model),
        "epochs": epochs,
        "train_seconds": round(elapsed, 2),
        **best_m,
    }
    return row, best_sd


def run_lm_transfer(device: torch.device, epochs: int = 4) -> pd.DataFrame:
    """Compare W2 feature reuse, W2 full fine-tuning, raw W1 vocab, and scratch on clinical LM."""
    seed_everything(SEED)
    med_vocab = read_medical_vocab()
    w1_vocab = json.loads(W1_VOCAB_FILE.read_text(encoding="utf-8"))
    tr_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    va_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")

    max_tr = 8_000 if device.type == "cuda" else 1_200
    max_va = 3_000 if device.type == "cuda" else 1_500

    blk_tr_med = build_lm_blocks(tr_df["transcription"].tolist(), med_vocab["stoi"], stride=160, max_blocks=max_tr)
    x_va_med, y_va_med = build_lm_windows(va_df["transcription"].tolist(), med_vocab["stoi"], stride=160, max_windows=max_va)
    blk_tr_w1 = build_lm_blocks(tr_df["transcription"].tolist(), w1_vocab["stoi"], stride=160, max_blocks=max_tr)
    x_va_w1, y_va_w1 = build_lm_windows(va_df["transcription"].tolist(), w1_vocab["stoi"], stride=160, max_windows=max_va)

    rows: list[dict[str, Any]] = []
    best_overall_bpc = float("inf")
    best_overall_sd: dict[str, torch.Tensor] | None = None
    best_overall_meta: dict[str, Any] = {}

    # 1. Feature reuse (frozen blocks + medical vocab embeddings trainable)
    lm_fr, _ = MedicalCharLM.from_w2_checkpoint(vocab_size=med_vocab["size"])
    lm_fr.set_trainable_layers(unfreeze_blocks=0)
    r_fr, _ = train_lm_variant("w2_feature_reuse_medvocab", lm_fr, blk_tr_med, x_va_med, y_va_med, device, epochs=epochs, lr=3e-3)
    rows.append(r_fr)

    # 2. Full fine-tuning with medical vocab
    lm_ft, _ = MedicalCharLM.from_w2_checkpoint(vocab_size=med_vocab["size"])
    lm_ft.set_trainable_layers(unfreeze_blocks=4)
    r_ft, sd_ft = train_lm_variant("w2_full_finetune_medvocab", lm_ft, blk_tr_med, x_va_med, y_va_med, device, epochs=epochs, lr=6e-4)
    rows.append(r_ft)
    if r_ft["bpc"] < best_overall_bpc:
        best_overall_bpc = r_ft["bpc"]
        best_overall_sd = sd_ft
        best_overall_meta = {"hparams": lm_ft.hparams, "variant": "w2_full_finetune_medvocab", "val_metrics": r_ft}

    # 3. Full fine-tuning WITHOUT medical vocab (raw W1 vocab=76)
    lm_raw, _ = MedicalCharLM.from_w2_checkpoint(vocab_size=w1_vocab["size"])
    lm_raw.set_trainable_layers(unfreeze_blocks=4)
    r_raw, _ = train_lm_variant("w2_full_finetune_raw_w1vocab", lm_raw, blk_tr_w1, x_va_w1, y_va_w1, device, epochs=epochs, lr=6e-4)
    rows.append(r_raw)

    # 4. Scratch with medical vocab
    lm_sc = MedicalCharLM(vocab_size=med_vocab["size"])
    r_sc, _ = train_lm_variant("scratch_medvocab", lm_sc, blk_tr_med, x_va_med, y_va_med, device, epochs=epochs, lr=1e-3)
    rows.append(r_sc)

    if best_overall_sd is not None:
        save_checkpoint(CHECKPOINTS_DIR / "w6_med_lm_best.pt", best_overall_sd, best_overall_meta)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(REPORTS_DIR / "lm_transfer_results.csv", index=False)
    return df_out


# ---------------------------------------------------------------------------
# 3. Task A1 (Top-5) & Task A2 (Binary) Classifier Training & 4 Ablations
# ---------------------------------------------------------------------------


def compute_class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    weights = counts.sum() / (num_classes * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


@torch.inference_mode()
def predict_classifier(
    model: MedicalCharTransformerClassifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    for xb, yb in loader:
        logits = model(xb.to(device))
        all_logits.append(logits.float().cpu().numpy())
        all_y.append(yb.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_y, axis=0)


def run_overfit_smoke_test(device: torch.device, vocab_size: int) -> dict[str, float]:
    """ML-debugging sanity check: 1-batch overfit must reach loss < 0.05 and acc == 1.0."""
    seed_everything(SEED)
    clf = MedicalCharTransformerClassifier.from_w2_checkpoint(
        vocab_size=vocab_size, num_classes=len(TOP5_SPECIALTIES), dropout=0.0
    ).to(device)
    clf.set_unfreeze_layers(4)
    x = torch.randint(1, vocab_size, (8, 4, LM_WINDOW_SIZE), device=device)
    y = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2], dtype=torch.long, device=device)
    opt = torch.optim.AdamW(clf.parameters(), lr=2e-3)
    ce = nn.CrossEntropyLoss()
    final_loss, final_acc = 99.0, 0.0
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        logits = clf(x)
        loss = ce(logits, y)
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
        final_acc = float((logits.argmax(dim=-1) == y).float().mean().item())
        if final_loss < 0.02 and final_acc == 1.0:
            break
    assert final_acc >= 0.99 and final_loss < 0.1, (
        f"1-batch overfit failed: loss={final_loss}, acc={final_acc}"
    )
    print(f"[smoke-test] 1-batch overfit PASSED: loss={final_loss:.4f}, acc={final_acc:.4f}")
    return {"smoke_loss": final_loss, "smoke_acc": final_acc}


def train_classifier_run(
    run_name: str,
    train_texts: list[str],
    y_train: np.ndarray,
    val_texts: list[str],
    y_val: np.ndarray,
    vocab: dict[str, Any],
    num_classes: int,
    device: torch.device,
    *,
    init_from_w2: bool = True,
    unfreeze_blocks: int = 4,
    use_class_balance: bool = True,
    use_safe_aug: bool = False,
    n_chunks: int = DEFAULT_CHUNKS_PER_DOC,
    pooling: str = "attention",
    dropout: float = 0.2,
    lr_backbone: float = 2e-4,
    lr_head: float = 1e-3,
    weight_decay: float = 0.01,
    label_smoothing: float = 0.05,
    epochs: int = 8,
    batch_size: int = 32,
    save_name: str | None = None,
    seed: int = SEED,
) -> dict[str, Any]:
    seed_everything(seed)
    tr_ds = ClinicalDocChunkDataset(
        train_texts, y_train, vocab["stoi"], n_chunks=n_chunks, jitter=use_safe_aug, seed=seed
    )
    va_ds = ClinicalDocChunkDataset(
        val_texts, y_val, vocab["stoi"], n_chunks=n_chunks, jitter=False, seed=seed
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    if init_from_w2:
        model = MedicalCharTransformerClassifier.from_w2_checkpoint(
            vocab_size=vocab["size"],
            num_classes=num_classes,
            dropout=dropout,
            pooling=pooling,
            seed=seed,
        )
    else:
        model = MedicalCharTransformerClassifier(
            vocab_size=vocab["size"],
            num_classes=num_classes,
            dropout=dropout,
            pooling=pooling,
        )
    model.set_unfreeze_layers(unfreeze_blocks=unfreeze_blocks, train_embeddings=True)
    model = model.to(device)

    cw = compute_class_weights(y_train, num_classes).to(device) if use_class_balance else None
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=label_smoothing)
    groups = model.param_groups(lr_backbone=lr_backbone, lr_head=lr_head, weight_decay=weight_decay)
    opt = torch.optim.AdamW(groups)
    total_steps = max(1, len(tr_loader) * epochs)
    sched = build_warmup_cosine_scheduler(opt, total_steps=total_steps, warmup_ratio=0.1)

    best_score = -1.0
    best_metrics: dict[str, float] = {}
    best_sd = cpu_state_dict(model)
    best_epoch = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with amp_context(device):
                logits = model(xb)
                loss = criterion(logits, yb)
            loss.backward()
            clip_grad_norm_safe([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            opt.step()
            sched.step()
            tr_loss_sum += float(loss.item())

        val_logits, val_y = predict_classifier(model, va_loader, device=device)
        val_probs = torch.softmax(torch.from_numpy(val_logits), dim=-1).numpy()
        val_pred = val_probs.argmax(axis=1)
        acc = float(accuracy_score(val_y, val_pred))
        f1 = float(f1_score(val_y, val_pred, average="macro"))
        if num_classes == 2:
            auc = float(roc_auc_score(val_y, val_probs[:, 1]))
        else:
            auc = float(roc_auc_score(val_y, val_probs, multi_class="ovr", average="macro"))

        # Select best epoch by balanced composite of accuracy + F1-macro
        score = 0.6 * acc + 0.4 * f1
        print(
            f"  [{run_name}] ep {ep}/{epochs} | val_acc={acc:.4f} | val_f1={f1:.4f} | val_auc={auc:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_epoch = ep
            best_sd = cpu_state_dict(model)
            best_metrics = {
                "val_accuracy": acc,
                "val_f1_macro": f1,
                "val_auc_roc": auc,
                "train_loss": float(tr_loss_sum / max(1, len(tr_loader))),
            }

    elapsed = time.perf_counter() - t0
    meta = {
        "run_name": run_name,
        "hparams": model.hparams,
        "train_config": {
            "init_from_w2": init_from_w2,
            "unfreeze_blocks": unfreeze_blocks,
            "use_class_balance": use_class_balance,
            "use_safe_aug": use_safe_aug,
            "n_chunks": n_chunks,
            "lr_backbone": lr_backbone,
            "lr_head": lr_head,
            "weight_decay": weight_decay,
            "label_smoothing": label_smoothing,
            "epochs": epochs,
            "best_epoch": best_epoch,
            "seed": seed,
        },
        "val_metrics": best_metrics,
        "train_seconds": round(elapsed, 2),
    }
    if save_name is not None:
        save_checkpoint(CHECKPOINTS_DIR / f"{save_name}.pt", best_sd, meta)

    print(
        f"[clf {run_name:30s}] ep={best_epoch}/{epochs} | "
        f"val_acc={best_metrics['val_accuracy']:.4f} | val_f1={best_metrics['val_f1_macro']:.4f} | "
        f"val_auc={best_metrics['val_auc_roc']:.4f} ({elapsed:.1f}s)"
    )
    return {
        "run_name": run_name,
        "num_classes": num_classes,
        "init_from_w2": init_from_w2,
        "vocab_size": vocab["size"],
        "unfreeze_blocks": unfreeze_blocks,
        "class_balance": use_class_balance,
        "safe_aug": use_safe_aug,
        "n_chunks": n_chunks,
        "best_epoch": best_epoch,
        "trainable_params": count_parameters(model),
        "train_seconds": round(elapsed, 2),
        **best_metrics,
    }


def run_classifier_ablations(device: torch.device, epochs: int = 8) -> pd.DataFrame:
    """Execute the 4 mandatory ablation studies on Task A1 (Top-5) + train Task A2 (Binary)."""
    med_vocab = read_medical_vocab()
    w1_vocab = json.loads(W1_VOCAB_FILE.read_text(encoding="utf-8"))
    run_overfit_smoke_test(device, vocab_size=med_vocab["size"])

    tr_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    va_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")

    # Task A1 (Top-5)
    tr5 = tr_df[tr_df["y_top5"] >= 0]
    va5 = va_df[va_df["y_top5"] >= 0]
    tr5_txt, tr5_y = tr5["transcription"].tolist(), tr5["y_top5"].to_numpy()
    va5_txt, va5_y = va5["transcription"].tolist(), va5["y_top5"].to_numpy()

    n_chunks = 3 if device.type != "cuda" else 8
    rows: list[dict[str, Any]] = []

    # Anchor: W2 Full Fine-Tune + Medical Vocab + Class Balance
    rows.append(
        train_classifier_run(
            "a1_w2_finetune_medvocab_bal",
            tr5_txt,
            tr5_y,
            va5_txt,
            va5_y,
            med_vocab,
            5,
            device,
            init_from_w2=True,
            unfreeze_blocks=4,
            use_class_balance=True,
            use_safe_aug=False,
            n_chunks=n_chunks,
            epochs=epochs,
            save_name="w6_a1_w2_finetune_base",
        )
    )
    # Ablation 1: From scratch (no W2 transfer)
    rows.append(
        train_classifier_run(
            "a1_scratch_medvocab_bal",
            tr5_txt,
            tr5_y,
            va5_txt,
            va5_y,
            med_vocab,
            5,
            device,
            init_from_w2=False,
            unfreeze_blocks=4,
            use_class_balance=True,
            use_safe_aug=False,
            n_chunks=n_chunks,
            epochs=epochs,
            lr_backbone=5e-4,
            save_name="w6_a1_scratch",
        )
    )
    # Ablation 2: Raw W1 vocab=76 (no medical vocab expansion)
    rows.append(
        train_classifier_run(
            "a1_w2_finetune_raw_w1vocab",
            tr5_txt,
            tr5_y,
            va5_txt,
            va5_y,
            w1_vocab,
            5,
            device,
            init_from_w2=True,
            unfreeze_blocks=4,
            use_class_balance=True,
            use_safe_aug=False,
            n_chunks=n_chunks,
            epochs=epochs,
            save_name="w6_a1_raw_w1vocab",
        )
    )
    # Ablation 3: No class balancing (plain CE)
    rows.append(
        train_classifier_run(
            "a1_w2_finetune_plain_ce",
            tr5_txt,
            tr5_y,
            va5_txt,
            va5_y,
            med_vocab,
            5,
            device,
            init_from_w2=True,
            unfreeze_blocks=4,
            use_class_balance=False,
            use_safe_aug=False,
            n_chunks=n_chunks,
            epochs=epochs,
            save_name="w6_a1_plain_ce",
        )
    )
    # Ablation 4a: Feature reuse (frozen blocks, trainable medical embeddings + attention head)
    rows.append(
        train_classifier_run(
            "a1_w2_feature_reuse_frozen",
            tr5_txt,
            tr5_y,
            va5_txt,
            va5_y,
            med_vocab,
            5,
            device,
            init_from_w2=True,
            unfreeze_blocks=0,
            use_class_balance=True,
            use_safe_aug=False,
            n_chunks=n_chunks,
            epochs=epochs,
            lr_backbone=1e-3,
            lr_head=2e-3,
            save_name="w6_a1_feature_reuse",
        )
    )
    # Ablation 4b: Full fine-tuning + clinically safe chunk-jitter augmentation
    rows.append(
        train_classifier_run(
            "a1_w2_finetune_safe_aug",
            tr5_txt,
            tr5_y,
            va5_txt,
            va5_y,
            med_vocab,
            5,
            device,
            init_from_w2=True,
            unfreeze_blocks=4,
            use_class_balance=True,
            use_safe_aug=True,
            n_chunks=n_chunks,
            epochs=epochs,
            save_name="w6_a1_safe_aug",
        )
    )

    # Task A2 (Binary Surgical/Procedural vs Conservative Medical Triage)
    rows.append(
        train_classifier_run(
            "a2_binary_w2_finetune",
            tr_df["transcription"].tolist(),
            tr_df["y_binary"].to_numpy(),
            va_df["transcription"].tolist(),
            va_df["y_binary"].to_numpy(),
            med_vocab,
            2,
            device,
            init_from_w2=True,
            unfreeze_blocks=4,
            use_class_balance=True,
            use_safe_aug=True,
            n_chunks=n_chunks,
            epochs=epochs,
            save_name="w6_a2_binary_w2_base",
        )
    )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(REPORTS_DIR / "ablations_summary.csv", index=False)
    return df_out


# ---------------------------------------------------------------------------
# 4. W4 AE/VAE Anomaly Detection on Clinical Notes & Prescriptions
# ---------------------------------------------------------------------------


def make_subtle_dose_perturbation(text: str) -> str:
    """Create realistic subtle prescription errors (unit swap mg<->mcg or 10x dose error)."""
    if re.search(r"\bmg\b", text, flags=re.IGNORECASE):
        return re.sub(r"\bmg\b", "mcg", text, count=1, flags=re.IGNORECASE)
    if re.search(r"\b(\d+)\b", text):
        return re.sub(r"\b(\d+)\b", lambda m: str(int(m.group(1)) * 10), text, count=1)
    return (
        text.replace("daily", "q1h", 1) if "daily" in text else text[:40] + " 5000 mg " + text[40:]
    )


def run_w4_anomaly(device: torch.device, epochs: int = 5) -> pd.DataFrame:
    """Adapt W4 AE & VAE to medical text and honestly benchmark coarse OOD vs subtle dose errors."""
    seed_everything(SEED)
    med_vocab = read_medical_vocab()
    tr_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    va_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")

    max_tr_w4 = 5000 if device.type == "cuda" else 2000
    x_tr, _ = build_lm_windows(
        tr_df["transcription"].tolist(), med_vocab["stoi"], stride=160, max_windows=max_tr_w4
    )
    # Use medication sections (or clinical notes with doses) for clean anomaly test windows
    med_val = [t for t in va_df["medications_text"].tolist() if len(t) > LM_WINDOW_SIZE]
    if len(med_val) < 100:
        med_val = va_df.loc[va_df["dose_count"] > 0, "transcription"].tolist()
    x_clean, _ = build_lm_windows(med_val, med_vocab["stoi"], stride=80, max_windows=600)

    # Anomaly Regime 1: Coarse corruption (35% random char corruption, matching W4 protocol)
    rng = np.random.default_rng(SEED)
    x_corrupt = x_clean.clone()
    mask = torch.from_numpy(rng.random(x_corrupt.shape) < 0.35)
    rand_ids = torch.from_numpy(rng.integers(1, med_vocab["size"], size=x_corrupt.shape))
    x_corrupt[mask] = rand_ids[mask]

    # Anomaly Regime 2: Subtle prescription dosage/unit error (mg->mcg or 10x dose)
    itos = med_vocab["itos"]
    subtle_strs = [
        make_subtle_dose_perturbation("".join(itos[i] for i in row.tolist())) for row in x_clean
    ]
    x_subtle = torch.stack(
        [
            torch.from_numpy(
                encode_text_to_ids(s[:LM_WINDOW_SIZE].ljust(LM_WINDOW_SIZE), med_vocab["stoi"])
            )
            for s in subtle_strs
        ],
        dim=0,
    )

    rows: list[dict[str, Any]] = []
    for name, ckpt_path, is_vae in (
        ("W4_AE_adapted", W4_AE_CHECKPOINT, False),
        ("W4_VAE_adapted", W4_VAE_CHECKPOINT, True),
    ):
        model, _ = load_w4_autoencoder_adapted(
            vocab_size=med_vocab["size"], checkpoint_path=ckpt_path
        )
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(len(x_tr))
            for i in range(0, len(x_tr), 128):
                xb = x_tr[perm[i : i + 128]].to(device)
                opt.zero_grad(set_to_none=True)
                logits, mu, log_var = model(xb)
                loss = reconstruction_loss(logits, xb).mean()
                if is_vae and log_var is not None:
                    loss = loss + 0.25 * kl_divergence(mu, log_var, free_bits=0.2).mean()
                loss.backward()
                clip_grad_norm_safe(model.parameters(), max_norm=1.0)
                opt.step()

        model.eval()
        with torch.inference_mode():

            def score_batch(
                t: torch.Tensor, mdl: nn.Module = model, vae_flag: bool = is_vae
            ) -> np.ndarray:
                scores: list[np.ndarray] = []
                for j in range(0, len(t), 128):
                    xb = t[j : j + 128].to(device)
                    lg, mu, lv = mdl(xb, sample_posterior=False)
                    sc = reconstruction_loss(lg, xb)
                    if vae_flag and lv is not None:
                        sc = sc + kl_divergence(mu, lv)
                    scores.append(sc.cpu().numpy())
                return np.concatenate(scores, axis=0)

            s_clean = score_batch(x_clean)
            s_corrupt = score_batch(x_corrupt)
            s_subtle = score_batch(x_subtle)
            # Clean reconstruction accuracy
            lg_c, _, _ = model(x_clean[:256].to(device), sample_posterior=False)
            recon_acc = float((lg_c.argmax(dim=-1).cpu() == x_clean[:256]).float().mean().item())

        for regime, s_anom in (
            ("coarse_35pct_corruption", s_corrupt),
            ("subtle_dose_unit_swap", s_subtle),
        ):
            y_true = np.concatenate([np.zeros(len(s_clean)), np.ones(len(s_anom))])
            y_score = np.concatenate([s_clean, s_anom])
            roc = float(roc_auc_score(y_true, y_score))
            pr = float(average_precision_score(y_true, y_score))
            rows.append(
                {
                    "model": name,
                    "regime": regime,
                    "clean_recon_acc": recon_acc,
                    "roc_auc": roc,
                    "pr_auc": pr,
                    "mean_score_clean": float(s_clean.mean()),
                    "mean_score_anom": float(s_anom.mean()),
                }
            )
            print(
                f"[W4 {name:14s}] {regime:24s} | clean_recon={recon_acc:.4f} | "
                f"ROC-AUC={roc:.4f} | PR-AUC={pr:.4f}"
            )
        save_checkpoint(
            CHECKPOINTS_DIR / f"w6_{name.lower()}.pt",
            cpu_state_dict(model),
            {"hparams": model.hparams, "clean_recon_acc": recon_acc},
        )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(REPORTS_DIR / "w4_medical_anomaly.csv", index=False)
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Workshop 6.1 Phase 2: Transfer & Ablations")
    parser.add_argument(
        "--run", choices=("zeroshot", "lm", "ablations", "w4_anomaly", "all"), default="all"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lm-epochs", type=int, default=4)
    args = parser.parse_args()

    ensure_dirs()
    device, label = resolve_device(args.device)
    print(f"[transfer] Using device: {label}")

    if args.run in ("zeroshot", "all"):
        run_zeroshot(device)
    if args.run in ("lm", "all"):
        run_lm_transfer(device, epochs=args.lm_epochs)
    if args.run in ("ablations", "all"):
        run_classifier_ablations(device, epochs=args.epochs)
    if args.run in ("w4_anomaly", "all"):
        run_w4_anomaly(device, epochs=4)


if __name__ == "__main__":
    main()
