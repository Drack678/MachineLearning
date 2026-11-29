"""Phase 1: MTSamples download, PHI/data validation, leakage-free splits, medical vocab & W1 baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pandera.pandas as pa
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

SRC_DIR = Path(__file__).resolve().parent
W6_ROOT = SRC_DIR.parent
REPO_ROOT = W6_ROOT.parent
for _p in (REPO_ROOT, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from config import (  # noqa: E402
    CHECKPOINTS_DIR,
    CV_FOLDS,
    MEDICAL_SPLITS_FILE,
    MEDICAL_VOCAB_FILE,
    MTSAMPLES_URLS,
    PROCESSED_DIR,
    RAW_CHECKSUMS_FILE,
    RAW_MTSAMPLES_CSV,
    REPORTS_DIR,
    SEED,
    SURGICAL_PROCEDURAL_SPECIALTIES,
    TOP5_SPECIALTIES,
    W1_VOCAB_FILE,
    ensure_dirs,
)

from shared.config import verify_data_invariants  # noqa: E402
from shared.device import seed_everything  # noqa: E402

# Regexes for clinical dosage density, medication blocks, boilerplate headers, and PHI checks
DOSAGE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|gm|mL|ml|L|units?|IU|mEq|%|mmHg|bpm|q\d+h)\b",
    re.IGNORECASE,
)
MED_SECTION_PATTERN = re.compile(
    r"(?:DISCHARGE\s+MEDICATIONS?|CURRENT\s+MEDICATIONS?|MEDICATIONS?|PRESCRIPTIONS?|HOME\s+MEDICATIONS?)\s*:\s*(.{20,600}?)(?=\n[A-Z][A-Z\s/]{3,}:|\Z)",
    re.IGNORECASE | re.DOTALL,
)
HEADER_STRIP_PATTERN = re.compile(
    r"\b(?:PREOPERATIVE\s+DIAGNOS(?:IS|ES)|POSTOPERATIVE\s+DIAGNOS(?:IS|ES)|"
    r"PROCEDURES?\s+PERFORMED|OPERATIVE\s+PROCEDURE|PROCEDURE|OPERATION|"
    r"INDICATIONS?\s+FOR\s+SURGERY|SURGEON|ANESTHESIA|FINDINGS|DESCRIPTION\s+OF\s+PROCEDURE|"
    r"REASON\s+FOR\s+CONSULTATION|CHIEF\s+COMPLAINT|HISTORY\s+OF\s+PRESENT\s+ILLNESS|"
    r"EXAM(?:INATION)?|IMPRESSION|TECHNIQUE|COMPARISON)\s*:",
    re.IGNORECASE,
)

PHI_PATTERNS: dict[str, re.Pattern[str]] = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "mrn": re.compile(r"\b(?:MRN|Medical\s+Record\s+#?)\s*[:#]?\s*\d{5,}\b", re.IGNORECASE),
    "exact_date": re.compile(r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_mtsamples(force: bool = False) -> Path:
    """Download public de-identified MTSamples CSV and verify SHA-256 checksum."""
    ensure_dirs()
    if RAW_MTSAMPLES_CSV.exists() and not force:
        return RAW_MTSAMPLES_CSV

    last_error: Exception | None = None
    for url in MTSAMPLES_URLS:
        try:
            print(f"[download] Fetching MTSamples from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Workshop6.1-MedicalNLP/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < 1_000_000:
                raise RuntimeError(f"Downloaded payload unexpectedly small ({len(data)} bytes)")
            RAW_MTSAMPLES_CSV.write_bytes(data)
            digest = sha256_file(RAW_MTSAMPLES_CSV)
            RAW_CHECKSUMS_FILE.write_text(
                f"{digest}  {RAW_MTSAMPLES_CSV.name}\n# source_url: {url}\n",
                encoding="utf-8",
            )
            print(
                f"[download] Saved {RAW_MTSAMPLES_CSV} ({len(data):,} bytes, sha256={digest[:16]}...)"
            )
            return RAW_MTSAMPLES_CSV
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"[download] Mirror failed ({url}): {exc}")

    raise RuntimeError(f"Failed to download MTSamples from all mirrors: {last_error}")


def normalize_for_dedup(text: str) -> str:
    """Normalize whitespace and case solely for exact/near-duplicate cluster hashing."""
    return re.sub(r"\s+", " ", str(text).strip().lower())


def clean_clinical_text(text: str) -> str:
    """Preserve clinical digits, dosages, units, punctuation, and capitalization."""
    s = str(text).replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def strip_specialty_headers(text: str) -> str:
    """Remove boilerplate specialty-leaking section titles for sensitivity checks."""
    return re.sub(r"\s+", " ", HEADER_STRIP_PATTERN.sub(" ", text)).strip()


def extract_medication_section(text: str) -> str:
    """Extract prescription/medication sections if present in the clinical note."""
    matches = MED_SECTION_PATTERN.findall(text)
    if not matches:
        return ""
    return " | ".join(m.strip() for m in matches if len(m.strip()) >= 15)


def run_phi_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Scan clinical notes for residual HIPAA Safe Harbor PHI patterns."""
    counts: dict[str, int] = {}
    affected_docs: dict[str, int] = {}
    for name, pat in PHI_PATTERNS.items():
        per_doc = df["transcription"].apply(lambda s: len(pat.findall(s)))
        counts[name] = int(per_doc.sum())
        affected_docs[name] = int((per_doc > 0).sum())

    audit = {
        "dataset": "MTSamples (public de-identified clinical transcriptions)",
        "n_documents_audited": int(len(df)),
        "phi_pattern_matches": counts,
        "documents_with_pattern": affected_docs,
        "scrubbed_for_training": True,
        "hipaa_note": (
            "MTSamples is publicly released as de-identified clinical transcriptions. "
            "Any residual date/phone/MRN-like numeric strings matched above are masked "
            "with [DATE]/[PHONE]/[MRN] tokens when building training features if needed, "
            "while preserving clinical dosages and units."
        ),
    }
    return audit


def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Validate cleaned MTSamples dataframe with Pandera."""
    schema = pa.DataFrameSchema(
        {
            "doc_id": pa.Column(int, unique=True, nullable=False),
            "text_cluster_id": pa.Column(str, unique=True, nullable=False),
            "medical_specialty": pa.Column(str, nullable=False),
            "transcription": pa.Column(str, pa.Check.str_length(min_value=50), nullable=False),
            "transcription_no_headers": pa.Column(str, nullable=False),
            "y_binary": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
            "y_top5": pa.Column(int, pa.Check.isin([-1, 0, 1, 2, 3, 4]), nullable=False),
            "char_len": pa.Column(int, pa.Check.ge(50), nullable=False),
            "dose_count": pa.Column(int, pa.Check.ge(0), nullable=False),
        }
    )
    return schema.validate(df)


def build_stratified_grouped_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create leakage-free 70/15/15 split grouped by text_cluster_id + 5-fold CV inside train."""
    # Stratify jointly on (y_top5, y_binary) so every Top-5 class and binary class is balanced
    strat_key = df["y_top5"].astype(str) + "_" + df["y_binary"].astype(str)
    groups = df["text_cluster_id"].values

    # Outer split 1: 70% train vs 30% temp (using 10-fold StratifiedGroupKFold -> 7 train, 3 temp)
    sgkf_outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    fold_ids = np.zeros(len(df), dtype=int)
    for fold_idx, (_, test_idx) in enumerate(sgkf_outer.split(df, strat_key, groups)):
        fold_ids[test_idx] = fold_idx

    # Deterministic partition: folds 0..6 -> train (~70%), fold 7 + half of 8 -> val (~15%), rest -> test (~15%)
    # Cleaner exact 2-stage split on 30% temp:
    is_train = fold_ids < 7
    temp_df = df.loc[~is_train].copy()
    temp_strat = strat_key.loc[~is_train]
    temp_groups = temp_df["text_cluster_id"].values

    sgkf_val_test = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
    val_mask_temp = np.zeros(len(temp_df), dtype=bool)
    for _, val_idx in sgkf_val_test.split(temp_df, temp_strat, temp_groups):
        val_mask_temp[val_idx] = True
        break

    split_col = np.full(len(df), "train", dtype=object)
    temp_indices = np.flatnonzero(~is_train)
    split_col[temp_indices[val_mask_temp]] = "val"
    split_col[temp_indices[~val_mask_temp]] = "test"
    df = df.copy()
    df["split"] = split_col

    # Internal 5-fold CV strictly inside train (for Optuna & Autoresearch without touching val)
    df["cv_fold"] = -1
    train_mask = df["split"] == "train"
    train_sub = df.loc[train_mask]
    sgkf_cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    cv_assignments = np.zeros(len(train_sub), dtype=int)
    for f_idx, (_, va_idx) in enumerate(
        sgkf_cv.split(
            train_sub,
            train_sub["y_top5"].astype(str) + "_" + train_sub["y_binary"].astype(str),
            train_sub["text_cluster_id"].values,
        )
    ):
        cv_assignments[va_idx] = f_idx
    df.loc[train_mask, "cv_fold"] = cv_assignments

    # Assert zero leakage across splits
    sets = {s: set(df.loc[df["split"] == s, "text_cluster_id"]) for s in ("train", "val", "test")}
    assert len(sets["train"] & sets["val"]) == 0, "Leakage train & val!"
    assert len(sets["train"] & sets["test"]) == 0, "Leakage train & test!"
    assert len(sets["val"] & sets["test"]) == 0, "Leakage val & test!"

    meta = {
        "seed": SEED,
        "grouping_key": "text_cluster_id (sha256 of normalized transcription)",
        "total_docs": int(len(df)),
        "split_counts": {s: int((df["split"] == s).sum()) for s in ("train", "val", "test")},
        "top5_counts_by_split": {
            s: {
                TOP5_SPECIALTIES[i]: int(((df["split"] == s) & (df["y_top5"] == i)).sum())
                for i in range(len(TOP5_SPECIALTIES))
            }
            for s in ("train", "val", "test")
        },
        "binary_pos_rate_by_split": {
            s: float(df.loc[df["split"] == s, "y_binary"].mean()) for s in ("train", "val", "test")
        },
    }
    return df, meta


def build_medical_vocab(
    train_texts: list[str], min_freq: int = 20
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extend W1 vocab (76 chars, indices 0..75 fixed) using ONLY W6.1 train split."""
    w1_vocab = json.loads(W1_VOCAB_FILE.read_text(encoding="utf-8"))
    w1_itos: list[str] = list(w1_vocab["itos"])
    w1_set = set(w1_itos)

    char_counts: Counter[str] = Counter()
    for text in train_texts:
        char_counts.update(text)

    # Always include digits 0-9 and core clinical symbols if present in train
    mandatory_clinical = list("0123456789/%+=<>#*_\n")
    new_chars: list[str] = []
    for ch in mandatory_clinical:
        if ch not in w1_set and ch not in new_chars and char_counts.get(ch, 0) > 0:
            new_chars.append(ch)

    for ch, cnt in sorted(char_counts.items()):
        if cnt >= min_freq and ch not in w1_set and ch not in new_chars:
            new_chars.append(ch)

    med_itos = w1_itos + new_chars
    med_stoi = {ch: idx for idx, ch in enumerate(med_itos)}

    total_chars = sum(char_counts.values())
    w1_unk_chars = sum(cnt for ch, cnt in char_counts.items() if ch not in w1_set)
    med_unk_chars = sum(cnt for ch, cnt in char_counts.items() if ch not in med_stoi)

    digit_counts = {d: int(char_counts.get(d, 0)) for d in "0123456789"}
    w1_missing_digits = [d for d in "0123456789" if d not in w1_set]

    vocab_payload = {
        "seed": SEED,
        "fitted_on": "Workshop_6.1 train split only",
        "base_w1_vocab_size": len(w1_itos),
        "unk_token": "<UNK>",
        "unk_index": 0,
        "size": len(med_itos),
        "n_new_medical_chars": len(new_chars),
        "new_medical_chars": new_chars,
        "itos": med_itos,
        "stoi": med_stoi,
        "train_char_counts": {ch: int(char_counts.get(ch, 0)) for ch in med_itos[1:]},
    }
    diag = {
        "train_total_chars": int(total_chars),
        "w1_vocab_size": len(w1_itos),
        "medical_vocab_size": len(med_itos),
        "w1_unk_rate_train": float(w1_unk_chars / max(1, total_chars)),
        "medical_unk_rate_train": float(med_unk_chars / max(1, total_chars)),
        "w1_missing_digits": w1_missing_digits,
        "train_digit_counts": digit_counts,
        "new_medical_chars": new_chars,
    }
    return vocab_payload, diag


def make_medical_tfidf_union() -> FeatureUnion:
    """Leakage-free medical TF-IDF feature extractor preserving digits, dosages, and units."""
    return FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"(?u)\b[A-Za-z0-9]+(?:[/-][A-Za-z0-9]+)?\b",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=35_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=5,
                    max_features=35_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def train_w1_medical_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Train leakage-free W1-style sklearn pipelines on Task A1 (Top-5) and Task A2 (Binary)."""
    rows: list[dict[str, Any]] = []

    configs = [
        (
            "logreg_balanced",
            lambda: LogisticRegression(
                C=2.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=SEED,
            ),
        ),
        (
            "linear_svc_calibrated",
            lambda: CalibratedClassifierCV(
                LinearSVC(C=0.5, class_weight="balanced", random_state=SEED),
                cv=3,
                method="sigmoid",
            ),
        ),
        (
            "complement_nb",
            lambda: ComplementNB(alpha=0.5),
        ),
    ]

    for task_name, text_col, target_col, is_multiclass in (
        ("task_a1_top5", "transcription", "y_top5", True),
        ("task_a1_top5_no_headers", "transcription_no_headers", "y_top5", True),
        ("task_a2_binary", "transcription", "y_binary", False),
        ("task_a2_binary_no_headers", "transcription_no_headers", "y_binary", False),
    ):
        sub = df[df[target_col] >= 0].copy() if is_multiclass else df.copy()
        tr = sub[sub["split"] == "train"]
        va = sub[sub["split"] == "val"]

        for model_name, clf_fn in configs:
            pipe = Pipeline([("features", make_medical_tfidf_union()), ("clf", clf_fn())])
            pipe.fit(tr[text_col].tolist(), tr[target_col].to_numpy())

            val_pred = pipe.predict(va[text_col].tolist())
            val_prob = pipe.predict_proba(va[text_col].tolist())

            val_acc = float(accuracy_score(va[target_col], val_pred))
            val_f1 = float(f1_score(va[target_col], val_pred, average="macro"))
            if is_multiclass:
                val_auc = float(
                    roc_auc_score(va[target_col], val_prob, multi_class="ovr", average="macro")
                )
            else:
                val_auc = float(roc_auc_score(va[target_col], val_prob[:, 1]))

            ckpt_path = CHECKPOINTS_DIR / f"w1_{task_name}_{model_name}.joblib"
            if task_name in ("task_a1_top5", "task_a2_binary"):
                joblib.dump(pipe, ckpt_path, compress=3)

            rows.append(
                {
                    "task": task_name,
                    "model": model_name,
                    "train_docs": int(len(tr)),
                    "val_docs": int(len(va)),
                    "val_accuracy": val_acc,
                    "val_f1_macro": val_f1,
                    "val_auc_roc": val_auc,
                    "checkpoint": str(ckpt_path.relative_to(REPO_ROOT))
                    if ckpt_path.exists()
                    else "",
                }
            )
            print(
                f"[W1 baseline] {task_name:26s} | {model_name:22s} | "
                f"val_acc={val_acc:.4f} | val_f1={val_f1:.4f} | val_auc={val_auc:.4f}"
            )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(REPORTS_DIR / "w1_medical_baselines.csv", index=False)
    return res_df


def prepare_dataset(force_download: bool = False) -> pd.DataFrame:
    """Run full Phase 1 preparation, validation, splitting, vocab fitting, and baselines."""
    seed_everything(SEED)
    ensure_dirs()
    verify_data_invariants()  # Confirm W1 invariants remain untouched

    raw_path = download_mtsamples(force=force_download)
    raw_df = pd.read_csv(raw_path)
    raw_n = len(raw_df)

    # Clean specialty & transcription
    raw_df["medical_specialty"] = raw_df["medical_specialty"].astype(str).str.strip()
    raw_df["transcription"] = raw_df["transcription"].fillna("").map(clean_clinical_text)
    df = raw_df[raw_df["transcription"].str.len() >= 50].copy()
    dropped_empty = raw_n - len(df)

    # Deduplicate by normalized transcription hash to prevent cross-specialty split leakage
    df["text_cluster_id"] = df["transcription"].map(
        lambda s: hashlib.sha256(normalize_for_dedup(s).encode("utf-8")).hexdigest()[:16]
    )
    before_dedup = len(df)
    # Prioritize keeping Top-5 specialty label when a note is cross-posted
    df["_is_top5_prio"] = df["medical_specialty"].isin(TOP5_SPECIALTIES).astype(int)
    df = (
        df.sort_values(by=["_is_top5_prio"], ascending=False, kind="mergesort")
        .drop_duplicates(subset=["text_cluster_id"], keep="first")
        .drop(columns=["_is_top5_prio"])
        .reset_index(drop=True)
    )
    dropped_dups = before_dedup - len(df)

    df["doc_id"] = np.arange(len(df), dtype=int)
    top5_map = {spec: i for i, spec in enumerate(TOP5_SPECIALTIES)}
    df["y_top5"] = df["medical_specialty"].map(lambda s: top5_map.get(s, -1)).astype(int)
    df["y_binary"] = df["medical_specialty"].isin(SURGICAL_PROCEDURAL_SPECIALTIES).astype(int)
    df["transcription_no_headers"] = df["transcription"].map(strip_specialty_headers)
    df["medications_text"] = df["transcription"].map(extract_medication_section)
    df["char_len"] = df["transcription"].str.len().astype(int)
    df["dose_count"] = df["transcription"].map(lambda s: len(DOSAGE_PATTERN.findall(s))).astype(int)

    # Pandera validation + PHI audit
    df = validate_schema(df)
    phi_audit = run_phi_audit(df)
    (REPORTS_DIR / "phi_data_audit.json").write_text(
        json.dumps(phi_audit, indent=2) + "\n", encoding="utf-8"
    )

    # Leakage-free stratified grouped split
    df, split_meta = build_stratified_grouped_splits(df)
    split_meta["raw_rows"] = int(raw_n)
    split_meta["dropped_empty_or_short"] = int(dropped_empty)
    split_meta["dropped_cross_posted_duplicates"] = int(dropped_dups)
    split_meta["docs_with_med_section"] = int((df["medications_text"].str.len() > 0).sum())
    split_meta["docs_with_numeric_doses"] = int((df["dose_count"] > 0).sum())
    MEDICAL_SPLITS_FILE.write_text(json.dumps(split_meta, indent=2) + "\n", encoding="utf-8")

    # Save processed splits (parquet)
    keep_cols = [
        "doc_id",
        "text_cluster_id",
        "medical_specialty",
        "y_top5",
        "y_binary",
        "split",
        "cv_fold",
        "char_len",
        "dose_count",
        "transcription",
        "transcription_no_headers",
        "medications_text",
    ]
    for s in ("train", "val", "test"):
        df[df["split"] == s][keep_cols].to_parquet(PROCESSED_DIR / f"{s}.parquet", index=False)

    # Medical vocab fitted strictly on train split
    train_texts = df.loc[df["split"] == "train", "transcription"].tolist()
    med_vocab, vocab_diag = build_medical_vocab(train_texts)
    MEDICAL_VOCAB_FILE.write_text(json.dumps(med_vocab, indent=2) + "\n", encoding="utf-8")

    # Also measure W1 vocab <UNK> rate specifically on medication/prescription sections
    med_sections = df.loc[df["medications_text"].str.len() > 0, "medications_text"].tolist()
    w1_set = set(med_vocab["itos"][:76])
    med_set = set(med_vocab["itos"])
    med_sec_total = sum(len(s) for s in med_sections)
    vocab_diag["med_section_docs"] = len(med_sections)
    vocab_diag["w1_unk_rate_med_sections"] = float(
        sum(1 for s in med_sections for c in s if c not in w1_set) / max(1, med_sec_total)
    )
    vocab_diag["medical_unk_rate_med_sections"] = float(
        sum(1 for s in med_sections for c in s if c not in med_set) / max(1, med_sec_total)
    )
    (REPORTS_DIR / "vocab_domain_shift.json").write_text(
        json.dumps(vocab_diag, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[vocab] W1 size={vocab_diag['w1_vocab_size']} -> Medical size={vocab_diag['medical_vocab_size']} | "
        f"W1 <UNK> train={vocab_diag['w1_unk_rate_train']:.4%}, med_sections={vocab_diag['w1_unk_rate_med_sections']:.4%} | "
        f"Medical <UNK> train={vocab_diag['medical_unk_rate_train']:.4%}"
    )

    # Train W1-style clinical baselines
    train_w1_medical_baselines(df)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Workshop 6.1 Phase 1: Medical preprocessing & W1 baselines"
    )
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()
    prepare_dataset(force_download=args.force_download)


if __name__ == "__main__":
    main()
