"""Step 2 - Train the perception models and build the candidate banks.

1. W2 CharTransformer char-LM on TRAIN documents (fluency scorer + text generator).
2. W4 SeqTextAutoencoder on TRAIN sentences (state representation + anomaly score).
3. W1 classical encoders (TF-IDF+SVD, char trigram LM) and the W6 dose checker on TRAIN.
4. W5 synthetic data: LM-generated sentences, typo noise and dosing errors per split.
5. Precompute all features and standardize them with TRAIN statistics.

Usage:  python -m src.pretrain [--preset full|quick] [--device auto|cpu|cuda]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src.components.classical import CharNGramLM, ClassicalEncoder, SpecialtyClassifier
from src.components.clinical import (
    DosePlausibility,
    corrupt_dose,
    find_doses,
    informativeness,
    surface_features,
    typo_noise,
)
from src.components.text_models import (
    CharVocab,
    ae_encode,
    lm_generate,
    lm_sentence_stats,
    load_ae,
    load_lm,
    save_model,
    train_ae,
    train_lm,
)
from src.config import (
    BANK_DIR,
    CHECKPOINTS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    SEED,
    SEEN_SPECIALTIES,
    ExperimentConfig,
    ensure_dirs,
    get_preset,
    save_config,
    to_dict,
)
from src.environment.bank import HAND_FEATURES, CandidateBank, fit_normalization
from src.utils import get_device, log, read_json, set_seed, write_json

SPLITS = ("train", "val", "test", "unseen")


def text_stream(df: pd.DataFrame, vocab: CharVocab) -> np.ndarray:
    docs = df.sort_values(["doc_id", "position"]).groupby("doc_id")["text"].apply(" ".join)
    return np.asarray(vocab.encode(" ".join(docs.tolist())), dtype=np.int64)


def make_prompts(texts: list[str], n: int, rng: np.random.Generator) -> list[int]:
    """Indices of real sentences whose prefix will prompt the LM."""
    return rng.choice(len(texts), size=min(n, len(texts)), replace=len(texts) < n).tolist()


def _prefix(text: str, n_chars: int) -> str:
    cut = text.rfind(" ", 0, n_chars)
    return text[: cut if cut > 6 else n_chars]


def build_entries(real: pd.DataFrame, split: str, cfg: ExperimentConfig, lm, vocab: CharVocab,
                  device, rng: np.random.Generator) -> pd.DataFrame:
    """Real sentences + synthetic/corrupted variants for one split."""
    real = real.reset_index(drop=True)
    rows = [
        {"text": t, "source": "real", "doc_id": int(d), "specialty": s, "position": int(p), "origin": i}
        for i, (t, d, s, p) in enumerate(
            zip(real["text"], real["doc_id"], real["specialty"], real["position"], strict=True))
    ]
    texts = real["text"].tolist()
    n_syn = cfg.bank.lm_generated_per_split[split]

    # W5 synthetic data: LM continuations of short real prompts.
    prompt_idx = make_prompts(texts, n_syn, rng)
    generated = lm_generate(lm, vocab, [_prefix(texts[i], cfg.lm.prompt_chars) for i in prompt_idx],
                            device, temperature=cfg.lm.sample_temperature,
                            max_chars=cfg.data.max_sentence_chars, seed=int(rng.integers(1 << 30)))
    for i, g in zip(prompt_idx, generated, strict=True):
        if len(g) >= cfg.data.min_sentence_chars and g != texts[i]:
            rows.append(_derived(g, "lm", real, i))

    # Fluency defects: typo noise.
    for i in rng.choice(len(texts), size=min(n_syn, len(texts)), replace=False):
        rows.append(_derived(typo_noise(texts[i], rng, cfg.bank.typo_rate), "typo", real, int(i)))
    # Factuality defects: one dosing error per sentence that mentions a dose/measurement.
    dose_idx = [i for i, t in enumerate(texts) if find_doses(t)]
    for i in dose_idx:
        bad = corrupt_dose(texts[i], rng)
        if bad and bad != texts[i]:
            rows.append(_derived(bad, "dose", real, i))
    # Harder variants for the robustness study (held-out splits only).
    if split != "train":
        for i in rng.choice(len(texts), size=min(n_syn, len(texts)), replace=False):
            rows.append(_derived(typo_noise(texts[i], rng, cfg.bank.subtle_typo_rate), "typo_subtle", real, int(i)))
        for i in dose_idx:
            bad = corrupt_dose(texts[i], rng, subtle=True)
            if bad and bad != texts[i]:
                rows.append(_derived(bad, "dose_subtle", real, i))
    return pd.DataFrame(rows)


def _derived(text: str, source: str, real: pd.DataFrame, origin: int) -> dict:
    return {"text": text, "source": source, "doc_id": int(real.at[origin, "doc_id"]),
            "specialty": real.at[origin, "specialty"], "position": -1, "origin": origin}


def compute_blocks(texts: list[str], lm, ae, vocab, device, enc: ClassicalEncoder,
                   ngram: CharNGramLM, dose: DosePlausibility, spec_prob: np.ndarray) -> dict[str, np.ndarray]:
    lm_stats = lm_sentence_stats(lm, vocab, texts, device)
    z, ae_err = ae_encode(ae, vocab, texts, device)
    hand = np.zeros((len(texts), len(HAND_FEATURES)), dtype=np.float32)
    for i, t in enumerate(texts):
        feats = {**surface_features(t), **dose.features(t), "info": informativeness(t)}
        hand[i] = [feats[k] for k in HAND_FEATURES]
    return {
        "rep_deep": z,
        "rep_classical": enc.transform(texts),
        "flu_deep": np.concatenate([lm_stats, ae_err[:, None]], 1).astype(np.float32),
        "flu_classical": ngram.features(texts),
        "hand": hand,
        "spec_prob": spec_prob.astype(np.float32),
    }


def specialty_probabilities(entries_by_split: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """W6-style specialty classifier; out-of-fold (grouped by document) on TRAIN."""
    train = entries_by_split["train"]
    real = train[train["source"] == "real"]
    texts, labels = real["text"].tolist(), real["specialty"].tolist()
    clf = SpecialtyClassifier(SEEN_SPECIALTIES, SEED).fit(texts, labels)
    out = {"train": clf.cross_fit_predict(texts, labels, real["doc_id"].to_numpy(),
                                          train["text"].tolist(), train["doc_id"].to_numpy())}
    for split, e in entries_by_split.items():
        if split != "train":
            out[split] = clf.predict_proba(e["text"].tolist())
    return out


def load_subsampled_sentences(cfg: ExperimentConfig, rng: np.random.Generator) -> pd.DataFrame:
    sents = pd.read_parquet(PROCESSED_DIR / "sentences.parquet")
    if cfg.data.max_docs_per_split:
        keep = []
        for _, g in sents.groupby("split"):
            docs = g["doc_id"].unique()
            keep.extend(rng.choice(docs, size=min(len(docs), cfg.data.max_docs_per_split), replace=False))
        sents = sents[sents["doc_id"].isin(set(keep))]
        log(f"subsampled to {sents['doc_id'].nunique()} documents ({len(sents)} sentences)")
    return sents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", default="full")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--stage", choices=("all", "features"), default="all",
                        help="'features' reuses the trained LM/AE and the generated candidates and "
                             "only recomputes the feature blocks")
    args = parser.parse_args()
    cfg = get_preset(args.preset)
    ensure_dirs()
    rng = set_seed(SEED)
    device, label = get_device(args.device)
    log(f"device: {label} | preset: {cfg.name} | stage: {args.stage}")
    t0 = time.time()
    vocab = CharVocab()
    summary_path = REPORTS_DIR / "pretrain_summary.json"

    if args.stage == "all":
        sents = load_subsampled_sentences(cfg, rng)
        train = sents[sents["split"] == "train"]
        val = sents[sents["split"] == "val"]
        # 1) W2 language model
        lm, lm_hist = train_lm(text_stream(train, vocab), vocab, cfg.lm, device, rng,
                               val_stream=text_stream(val, vocab))
        save_model(lm, CHECKPOINTS_DIR / "perception_lm.pt",
                   {"kind": "W2 CharTransformer char-LM", "hparams": to_dict(cfg.lm), "history": lm_hist})
        # 2) W4 sentence autoencoder
        ae, ae_hist = train_ae(train["text"].tolist(), vocab, cfg.ae, device, rng,
                               val_texts=val["text"].tolist())
        save_model(ae, CHECKPOINTS_DIR / "perception_ae.pt",
                   {"kind": "W4 SeqTextAutoencoder (deterministic)", "hparams": to_dict(cfg.ae),
                    "history": ae_hist})
        # 3) W5 synthetic data and W6 corruptions
        entries_by_split = {}
        for split in SPLITS:
            entries_by_split[split] = build_entries(sents[sents["split"] == split], split, cfg, lm, vocab,
                                                    device, rng)
            log(f"[bank] {split}: {len(entries_by_split[split])} candidates")
        summary: dict = {"lm_history": lm_hist, "ae_history": ae_hist, "banks": {}}
    else:
        lm = load_lm(CHECKPOINTS_DIR / "perception_lm.pt", vocab, cfg.lm, device)
        ae = load_ae(CHECKPOINTS_DIR / "perception_ae.pt", vocab, cfg.ae, device)
        entries_by_split = {s: pd.read_parquet(BANK_DIR / f"{s}_entries.parquet") for s in SPLITS}
        summary = read_json(summary_path) if summary_path.exists() else {"banks": {}}

    # 4) Classical models, dose checker and specialty classifier - TRAIN real sentences only
    train_entries = entries_by_split["train"]
    train_texts = train_entries.loc[train_entries["source"] == "real", "text"].tolist()
    enc = ClassicalEncoder(cfg.bank.classical_svd_dim, SEED).fit(train_texts)
    ngram = CharNGramLM().fit(train_texts)
    dose = DosePlausibility().fit(train_texts)
    spec = specialty_probabilities(entries_by_split)

    # 5) Features, TRAIN-fitted standardization, banks
    blocks_by_split = {}
    for split in SPLITS:
        log(f"[bank] {split}: computing features for {len(entries_by_split[split])} candidates")
        blocks_by_split[split] = compute_blocks(entries_by_split[split]["text"].tolist(), lm, ae, vocab,
                                                device, enc, ngram, dose, spec[split])
    norm = fit_normalization(blocks_by_split["train"])
    write_json(BANK_DIR / "normalization.json", norm)
    for split in SPLITS:
        e, b = entries_by_split[split], blocks_by_split[split]
        bank = CandidateBank(split, e, b, norm)
        bank.save()
        src = e["source"].to_numpy()
        summary["banks"][split] = {
            "size_by_source": e["source"].value_counts().to_dict(),
            "mean_info_by_source": pd.Series(bank.info).groupby(src).mean().round(3).to_dict(),
            "mean_lm_nll_by_source": pd.Series(b["flu_deep"][:, 0]).groupby(src).mean().round(3).to_dict(),
            "mean_oov_rate_by_source": pd.Series(b["flu_classical"][:, 1]).groupby(src).mean().round(3).to_dict(),
            "examples": {s: e.loc[e["source"] == s, "text"].head(4).tolist() for s in e["source"].unique()},
        }
    key = f"minutes_stage_{args.stage}"
    summary[key] = round((time.time() - t0) / 60, 2)
    write_json(summary_path, summary)
    save_config(cfg, REPORTS_DIR / f"config_{cfg.name}.json")
    log(f"done in {summary[key]} min")


if __name__ == "__main__":
    main()
