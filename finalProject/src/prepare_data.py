"""Step 1 - Build the sentence corpus and the leakage-free document split.

Source: the MTSamples CSV already downloaded and checksummed in Workshop 6 (read-only).

* Documents are de-duplicated by a hash of their normalized text (cross-posted notes appear
  under several specialties in MTSamples; W6 found 2,597 of them). Seen specialties win
  ties so the Top-5 keeps its label.
* Seen specialties (W6 Top-5) are split 70/15/15 **by document**, stratified by specialty.
  A whole document - every sentence of it - lives in exactly one split.
* Unseen specialties form a separate ``unseen`` split used only to test generalization.

Usage:  python -m src.prepare_data [--preset full]
"""

from __future__ import annotations

import argparse
import hashlib
import re

import numpy as np
import pandas as pd

from src.components.clinical import split_sentences
from src.config import (
    MTSAMPLES_CSV,
    PROCESSED_DIR,
    SEED,
    SEEN_SPECIALTIES,
    UNSEEN_SPECIALTIES,
    DataConfig,
    ensure_dirs,
    get_preset,
)
from src.utils import log, set_seed, write_json

SPLITS = ("train", "val", "test", "unseen")


def load_documents(csv_path=MTSAMPLES_CSV) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. It is the MTSamples copy from Workshop 6 "
            "(run Workshop_6/src/medical_preprocessing.py once to download it)."
        )
    raw = pd.read_csv(csv_path)
    df = raw[["medical_specialty", "transcription"]].dropna().copy()
    df["specialty"] = df["medical_specialty"].astype(str).str.strip()
    df = df[df["specialty"].isin(SEEN_SPECIALTIES + UNSEEN_SPECIALTIES)]
    norm = df["transcription"].map(lambda s: re.sub(r"\s+", " ", str(s).strip().lower()))
    df["text_hash"] = norm.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()[:16])
    df["_seen"] = df["specialty"].isin(SEEN_SPECIALTIES).astype(int)
    n_before = len(df)
    df = (
        df.sort_values("_seen", ascending=False, kind="mergesort")
        .drop_duplicates("text_hash", keep="first")
        .drop(columns=["_seen", "medical_specialty"])
        .reset_index(drop=True)
    )
    log(f"documents: {n_before} -> {len(df)} after removing cross-posted duplicates")
    return df


def split_documents(df: pd.DataFrame, cfg: DataConfig, rng: np.random.Generator) -> pd.Series:
    split = pd.Series("unseen", index=df.index, dtype=object)
    for spec in SEEN_SPECIALTIES:
        idx = df.index[df["specialty"] == spec].to_numpy()
        idx = idx[rng.permutation(len(idx))]
        n_train = int(round(cfg.train_ratio * len(idx)))
        n_val = int(round(cfg.val_ratio * len(idx)))
        split.loc[idx[:n_train]] = "train"
        split.loc[idx[n_train : n_train + n_val]] = "val"
        split.loc[idx[n_train + n_val :]] = "test"
    return split


def build_sentences(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    rows = []
    for doc_id, rec in df.iterrows():
        sents = split_sentences(rec["transcription"], cfg.min_sentence_chars, cfg.max_sentence_chars)
        for pos, s in enumerate(sents):
            rows.append((doc_id, rec["specialty"], rec["split"], pos, s))
    return pd.DataFrame(rows, columns=["doc_id", "specialty", "split", "position", "text"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", default="full")
    args = parser.parse_args()
    cfg = get_preset(args.preset)
    ensure_dirs()
    rng = set_seed(SEED)

    docs = load_documents()
    docs["split"] = split_documents(docs, cfg.data, rng)
    sents = build_sentences(docs, cfg.data)
    # documents need enough sentences to host a report
    counts = sents.groupby("doc_id").size()
    docs["n_sentences"] = docs.index.map(counts).fillna(0).astype(int)

    docs_out = docs.drop(columns=["transcription"]).rename_axis("doc_id").reset_index()
    docs_out.to_parquet(PROCESSED_DIR / "documents.parquet", index=False)
    sents.to_parquet(PROCESSED_DIR / "sentences.parquet", index=False)

    # Leakage checks: no document in two splits; report exact-sentence overlap honestly.
    doc_sets = {s: set(docs.index[docs["split"] == s]) for s in SPLITS}
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                assert not doc_sets[a] & doc_sets[b], f"document leakage {a}/{b}"
    train_texts = set(sents.loc[sents["split"] == "train", "text"])
    overlap = {
        s: float(sents.loc[sents["split"] == s, "text"].isin(train_texts).mean())
        for s in ("val", "test", "unseen")
    }
    summary = {
        "seed": SEED,
        "grouping": "document (deduplicated by sha256 of normalized transcription)",
        "documents": {s: len(doc_sets[s]) for s in SPLITS},
        "sentences": {s: int((sents["split"] == s).sum()) for s in SPLITS},
        "documents_by_specialty": {
            s: docs.loc[docs["split"] == s, "specialty"].value_counts().to_dict() for s in SPLITS
        },
        "doc_ids": {s: sorted(int(i) for i in doc_sets[s]) for s in SPLITS},
        "boilerplate_sentence_overlap_with_train": overlap,
        "note": "Overlap = identical boilerplate sentences ('The patient tolerated the procedure "
        "well.') shared by different documents; documents themselves never cross splits.",
    }
    write_json(PROCESSED_DIR / "splits.json", summary)
    for s in SPLITS:
        log(f"{s:>6}: {summary['documents'][s]:4d} docs, {summary['sentences'][s]:6d} sentences")
    log(f"exact boilerplate overlap with train: {overlap}")


if __name__ == "__main__":
    main()
