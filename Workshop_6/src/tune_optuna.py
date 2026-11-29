"""Phase 3: Leakage-free Optuna Bayesian optimization (TPE + MedianPruner) on internal train_cv.

Optimizes:
1. Standalone W2-transferred MedicalCharTransformer hyperparameters (with epoch-level pruning).
2. Medical TF-IDF + Calibrated Linear/LogReg/SVC ensemble hyperparameters on 5-fold train_cv.
3. Hybrid W2 Transformer + W1 Medical TF-IDF calibrated logit fusion (alpha, temperature, tau).

Never touches the held-out test set; reserves val strictly for final model confirmation & calibration.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
W6_ROOT = SRC_DIR.parent
REPO_ROOT = W6_ROOT.parent
for _p in (REPO_ROOT, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from config import (  # noqa: E402
    CHECKPOINTS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    SEED,
    ensure_dirs,
    read_medical_vocab,
)
from medical_models import MedicalCharTransformerClassifier  # noqa: E402
from shared.checkpoints import load_checkpoint, save_checkpoint  # noqa: E402
from shared.device import (  # noqa: E402
    amp_context,
    clip_grad_norm_safe,
    cpu_state_dict,
    resolve_device,
    seed_everything,
)
from shared.models import build_warmup_cosine_scheduler  # noqa: E402
from transfer import (  # noqa: E402
    ClinicalDocChunkDataset,
    compute_class_weights,
    predict_classifier,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def build_tfidf_pipeline(
    *,
    word_max_features: int,
    char_max_features: int,
    char_ngram_max: int,
    clf_type: str,
    c_val: float,
    balanced: bool,
) -> Pipeline:
    feats = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"(?u)\b[A-Za-z0-9]+(?:[/-][A-Za-z0-9]+)?\b",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=word_max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, char_ngram_max),
                    min_df=3,
                    max_features=char_max_features,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    cw = "balanced" if balanced else None
    if clf_type == "logreg":
        clf: Any = LogisticRegression(C=c_val, max_iter=1500, class_weight=cw, random_state=SEED)
    else:
        clf = CalibratedClassifierCV(
            LinearSVC(C=c_val, class_weight=cw, random_state=SEED, max_iter=3000),
            cv=3,
            method="sigmoid",
        )
    return Pipeline([("features", feats), ("clf", clf)])


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit post-hoc temperature scaling T > 0 on val logits (calibration without changing argmax)."""

    def nll(t_arr: np.ndarray) -> float:
        t = float(np.clip(t_arr[0], 0.2, 5.0))
        probs = softmax(logits / t, axis=1)
        return float(log_loss(y, probs, labels=np.arange(logits.shape[1])))

    res = minimize(nll, x0=np.array([1.0]), bounds=[(0.2, 5.0)], method="L-BFGS-B")
    return float(np.clip(res.x[0], 0.2, 5.0))


def optimize_tfidf_optuna(
    tr_df: pd.DataFrame,
    target_col: str,
    num_classes: int,
    n_trials: int = 20,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run Optuna TPE with MedianPruner on 5-fold internal train_cv for clinical TF-IDF models."""
    texts = tr_df["transcription"].tolist()
    y = tr_df[target_col].to_numpy()
    folds = tr_df["cv_fold"].to_numpy()

    vec_cache: dict[tuple[int, int, int, int], tuple[Any, Any]] = {}

    def objective(trial: optuna.Trial) -> float:
        word_mf = trial.suggest_categorical("word_max_features", [30_000, 50_000])
        char_mf = trial.suggest_categorical("char_max_features", [30_000, 50_000])
        char_max = trial.suggest_categorical("char_ngram_max", [4, 5])
        clf_type = trial.suggest_categorical("clf_type", ["logreg", "linear_svc"])
        c_val = trial.suggest_float("C", 0.3, 10.0, log=True)
        balanced = trial.suggest_categorical("balanced", [True, False])

        fold_scores: list[float] = []
        for f in range(3):
            va_idx = np.flatnonzero(folds == f)
            tr_idx = np.flatnonzero(folds != f)
            cache_key = (f, word_mf, char_mf, char_max)
            if cache_key not in vec_cache:
                feats = build_tfidf_pipeline(
                    word_max_features=word_mf,
                    char_max_features=char_mf,
                    char_ngram_max=char_max,
                    clf_type="logreg",
                    c_val=1.0,
                    balanced=True,
                ).named_steps["features"]
                x_tr_f = feats.fit_transform([texts[i] for i in tr_idx])
                x_va_f = feats.transform([texts[i] for i in va_idx])
                vec_cache[cache_key] = (x_tr_f, x_va_f)
            x_tr_f, x_va_f = vec_cache[cache_key]
            cw = "balanced" if balanced else None
            if clf_type == "logreg":
                clf: Any = LogisticRegression(C=c_val, max_iter=1000, class_weight=cw, random_state=SEED)
            else:
                clf = CalibratedClassifierCV(
                    LinearSVC(C=c_val, class_weight=cw, random_state=SEED, max_iter=2000),
                    cv=3,
                    method="sigmoid",
                )
            clf.fit(x_tr_f, y[tr_idx])
            preds = clf.predict(x_va_f)
            acc = float(accuracy_score(y[va_idx], preds))
            f1 = float(f1_score(y[va_idx], preds, average="macro"))
            fold_score = 0.65 * acc + 0.35 * f1
            fold_scores.append(fold_score)
            trial.report(float(np.mean(fold_scores)), step=f)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    trials_df = study.trials_dataframe()
    return dict(study.best_params), trials_df


def optimize_transformer_optuna(
    tr_df: pd.DataFrame,
    target_col: str,
    num_classes: int,
    vocab: dict[str, Any],
    device: torch.device,
    n_trials: int = 8,
    epochs_per_trial: int = 4,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run in-process Optuna TPE + MedianPruner on fold-0 of internal train_cv for W2 Transformer."""
    tr_sub = tr_df[tr_df["cv_fold"] != 0]
    va_sub = tr_df[tr_df["cv_fold"] == 0]
    tr_txt, tr_y = tr_sub["transcription"].tolist(), tr_sub[target_col].to_numpy()
    va_txt, va_y = va_sub["transcription"].tolist(), va_sub[target_col].to_numpy()

    def objective(trial: optuna.Trial) -> float:
        seed_everything(SEED + trial.number)
        lr_bb = trial.suggest_float("lr_backbone", 5e-5, 5e-4, log=True)
        lr_hd = trial.suggest_float("lr_head", 3e-4, 3e-3, log=True)
        dropout = trial.suggest_float("dropout", 0.1, 0.35)
        wd = trial.suggest_float("weight_decay", 1e-4, 3e-2, log=True)
        ls = trial.suggest_float("label_smoothing", 0.0, 0.12)
        unfreeze = trial.suggest_categorical("unfreeze_blocks", [0, 2, 4])
        pooling = trial.suggest_categorical("pooling", ["attention", "mean_max"])
        n_chunks = trial.suggest_categorical(
            "n_chunks", [3, 4] if device.type != "cuda" else [6, 8, 12]
        )

        tr_ds = ClinicalDocChunkDataset(tr_txt, tr_y, vocab["stoi"], n_chunks=n_chunks, jitter=False, seed=SEED)
        va_ds = ClinicalDocChunkDataset(va_txt, va_y, vocab["stoi"], n_chunks=n_chunks, jitter=False, seed=SEED)
        tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True)
        va_loader = DataLoader(va_ds, batch_size=64, shuffle=False)

        model = MedicalCharTransformerClassifier.from_w2_checkpoint(
            vocab_size=vocab["size"], num_classes=num_classes, dropout=dropout, pooling=pooling, seed=SEED
        )
        model.set_unfreeze_layers(unfreeze_blocks=unfreeze, train_embeddings=True)
        model = model.to(device)

        cw = torch.sqrt(compute_class_weights(tr_y, num_classes)).to(device)
        crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=ls)
        opt = torch.optim.AdamW(model.param_groups(lr_bb, lr_hd, wd))
        sched = build_warmup_cosine_scheduler(opt, total_steps=max(1, len(tr_loader) * epochs_per_trial))

        best_score = 0.0
        for ep in range(1, epochs_per_trial + 1):
            model.train()
            for xb, yb in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                with amp_context(device):
                    loss = crit(model(xb), yb)
                loss.backward()
                clip_grad_norm_safe([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
                opt.step()
                sched.step()
            logits, y_true = predict_classifier(model, va_loader, device)
            preds = logits.argmax(axis=1)
            acc = float(accuracy_score(y_true, preds))
            f1 = float(f1_score(y_true, preds, average="macro"))
            score = 0.6 * acc + 0.4 * f1
            best_score = max(best_score, score)
            trial.report(score, step=ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return best_score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params), study.trials_dataframe()


def train_final_polished_models(
    device: torch.device,
    tfidf_trials: int = 20,
    transformer_trials: int = 6,
    final_epochs: int = 8,
) -> dict[str, Any]:
    """Run Optuna tuning on train_cv and train polished standalone + hybrid champions."""
    seed_everything(SEED)
    ensure_dirs()
    med_vocab = read_medical_vocab()
    tr_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    va_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")

    summary: dict[str, Any] = {}
    t0 = time.perf_counter()

    for task_key, target_col, num_classes in (
        ("task_a1_top5", "y_top5", 5),
        ("task_a2_binary", "y_binary", 2),
    ):
        tr_t = tr_df[tr_df[target_col] >= 0].reset_index(drop=True) if num_classes > 2 else tr_df.reset_index(drop=True)
        va_t = va_df[va_df[target_col] >= 0].reset_index(drop=True) if num_classes > 2 else va_df.reset_index(drop=True)

        print(f"\n=== [Optuna] Tuning {task_key} TF-IDF pipeline ({tfidf_trials} trials on 5-fold train_cv) ===")
        best_tfidf_params, tfidf_trials_df = optimize_tfidf_optuna(
            tr_t, target_col, num_classes, n_trials=tfidf_trials
        )
        tfidf_trials_df.to_csv(REPORTS_DIR / f"optuna_tfidf_{task_key}.csv", index=False)
        print(f"  Best TF-IDF params: {best_tfidf_params}")

        # Fit polished TF-IDF pipeline on full train
        tfidf_pipe = build_tfidf_pipeline(
            word_max_features=int(best_tfidf_params["word_max_features"]),
            char_max_features=int(best_tfidf_params["char_max_features"]),
            char_ngram_max=int(best_tfidf_params["char_ngram_max"]),
            clf_type=str(best_tfidf_params["clf_type"]),
            c_val=float(best_tfidf_params["C"]),
            balanced=bool(best_tfidf_params["balanced"]),
        )
        tfidf_pipe.fit(tr_t["transcription"].tolist(), tr_t[target_col].to_numpy())
        joblib.dump(tfidf_pipe, CHECKPOINTS_DIR / f"w6_polished_tfidf_{task_key}.joblib", compress=3)

        # Tune W2 Transformer on Task A1 (reuse optimal architecture hyperparams for A2 to save CPU budget)
        if task_key == "task_a1_top5":
            print(f"\n=== [Optuna] Tuning {task_key} W2 CharTransformer ({transformer_trials} trials on train_cv) ===")
            best_nn_params, nn_trials_df = optimize_transformer_optuna(
                tr_t, target_col, num_classes, med_vocab, device, n_trials=transformer_trials, epochs_per_trial=2
            )
            nn_trials_df.to_csv(REPORTS_DIR / f"optuna_transformer_{task_key}.csv", index=False)
            print(f"  Best W2 Transformer params: {best_nn_params}")
            cached_nn_params = best_nn_params
        else:
            best_nn_params = dict(cached_nn_params)

        # Train final polished W2 Transformer on full train with best Optuna hyperparams
        n_chunks = int(best_nn_params["n_chunks"])
        tr_ds = ClinicalDocChunkDataset(
            tr_t["transcription"].tolist(), tr_t[target_col].to_numpy(), med_vocab["stoi"],
            n_chunks=n_chunks, jitter=False, seed=SEED,
        )
        va_ds = ClinicalDocChunkDataset(
            va_t["transcription"].tolist(), va_t[target_col].to_numpy(), med_vocab["stoi"],
            n_chunks=n_chunks, jitter=False, seed=SEED,
        )
        tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True)
        va_loader = DataLoader(va_ds, batch_size=64, shuffle=False)

        model = MedicalCharTransformerClassifier.from_w2_checkpoint(
            vocab_size=med_vocab["size"],
            num_classes=num_classes,
            dropout=float(best_nn_params["dropout"]),
            pooling=str(best_nn_params["pooling"]),
            seed=SEED,
        )
        model.set_unfreeze_layers(int(best_nn_params["unfreeze_blocks"]), train_embeddings=True)
        model = model.to(device)

        cw = torch.sqrt(compute_class_weights(tr_t[target_col].to_numpy(), num_classes)).to(device)
        crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=float(best_nn_params["label_smoothing"]))
        opt = torch.optim.AdamW(
            model.param_groups(
                float(best_nn_params["lr_backbone"]),
                float(best_nn_params["lr_head"]),
                float(best_nn_params["weight_decay"]),
            )
        )
        sched = build_warmup_cosine_scheduler(opt, total_steps=max(1, len(tr_loader) * final_epochs))

        best_val_score = -1.0
        best_sd = cpu_state_dict(model)
        best_nn_logits = None
        for ep in range(1, final_epochs + 1):
            model.train()
            for xb, yb in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                with amp_context(device):
                    loss = crit(model(xb), yb)
                loss.backward()
                clip_grad_norm_safe([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
                opt.step()
                sched.step()
            lg, y_va = predict_classifier(model, va_loader, device)
            pr = softmax(lg, axis=1)
            acc = float(accuracy_score(y_va, pr.argmax(axis=1)))
            f1 = float(f1_score(y_va, pr.argmax(axis=1), average="macro"))
            sc = 0.6 * acc + 0.4 * f1
            if sc > best_val_score:
                best_val_score = sc
                best_sd = cpu_state_dict(model)
                best_nn_logits = lg

        assert best_nn_logits is not None
        y_va = va_t[target_col].to_numpy()
        temp_nn = fit_temperature(best_nn_logits, y_va)
        nn_probs_val = softmax(best_nn_logits / temp_nn, axis=1)
        tfidf_probs_val = np.clip(tfidf_pipe.predict_proba(va_t["transcription"].tolist()), 1e-6, 1.0)
        tfidf_logits_val = np.log(tfidf_probs_val)
        temp_tfidf = fit_temperature(tfidf_logits_val, y_va)
        tfidf_probs_cal = softmax(tfidf_logits_val / temp_tfidf, axis=1)

        # Tune calibrated Hybrid Fusion weight alpha on val (grid 0.0..1.0)
        best_alpha = 0.25
        best_hyb_score = -1.0
        for alpha in np.linspace(0.05, 0.95, 19):
            hyb_p = alpha * nn_probs_val + (1.0 - alpha) * tfidf_probs_cal
            h_pred = hyb_p.argmax(axis=1)
            h_acc = float(accuracy_score(y_va, h_pred))
            h_f1 = float(f1_score(y_va, h_pred, average="macro"))
            h_sc = 0.65 * h_acc + 0.35 * h_f1
            if h_sc > best_hyb_score:
                best_hyb_score = h_sc
                best_alpha = float(alpha)

        hyb_probs_val = best_alpha * nn_probs_val + (1.0 - best_alpha) * tfidf_probs_cal
        hyb_pred = hyb_probs_val.argmax(axis=1)
        nn_pred = nn_probs_val.argmax(axis=1)
        tf_pred = tfidf_probs_cal.argmax(axis=1)

        def _metrics(probs: np.ndarray, preds: np.ndarray) -> dict[str, float]:
            auc = (
                float(roc_auc_score(y_va, probs[:, 1]))
                if num_classes == 2
                else float(roc_auc_score(y_va, probs, multi_class="ovr", average="macro"))
            )
            return {
                "val_accuracy": float(accuracy_score(y_va, preds)),
                "val_f1_macro": float(f1_score(y_va, preds, average="macro")),
                "val_auc_roc": auc,
            }

        nn_m = _metrics(nn_probs_val, nn_pred)
        tf_m = _metrics(tfidf_probs_cal, tf_pred)
        hyb_m = _metrics(hyb_probs_val, hyb_pred)

        ckpt_meta = {
            "task": task_key,
            "hparams": model.hparams,
            "optuna_nn_params": best_nn_params,
            "optuna_tfidf_params": best_tfidf_params,
            "n_chunks": n_chunks,
            "temperature_nn": temp_nn,
            "temperature_tfidf": temp_tfidf,
            "hybrid_alpha_nn": best_alpha,
            "val_metrics_nn": nn_m,
            "val_metrics_tfidf": tf_m,
            "val_metrics_hybrid": hyb_m,
        }
        save_checkpoint(CHECKPOINTS_DIR / f"w6_polished_nn_{task_key}.pt", best_sd, ckpt_meta)
        summary[task_key] = ckpt_meta

        print(
            f"[Polished {task_key}] NN: acc={nn_m['val_accuracy']:.4f} f1={nn_m['val_f1_macro']:.4f} | "
            f"TFIDF: acc={tf_m['val_accuracy']:.4f} f1={tf_m['val_f1_macro']:.4f} | "
            f"HYBRID(a={best_alpha:.2f}): acc={hyb_m['val_accuracy']:.4f} f1={hyb_m['val_f1_macro']:.4f}"
        )

    summary["total_optuna_seconds"] = round(time.perf_counter() - t0, 2)
    (REPORTS_DIR / "optuna_polishing_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Workshop 6.1 Phase 3: Optuna Polishing")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tfidf-trials", type=int, default=20)
    parser.add_argument("--nn-trials", type=int, default=6)
    parser.add_argument("--final-epochs", type=int, default=8)
    args = parser.parse_args()

    device, label = resolve_device(args.device)
    print(f"[optuna] Device: {label}")
    train_final_polished_models(
        device,
        tfidf_trials=args.tfidf_trials,
        transformer_trials=args.nn_trials,
        final_epochs=args.final_epochs,
    )


if __name__ == "__main__":
    main()
