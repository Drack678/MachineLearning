# Workshop 6.1 — Medical Domain Adaptation & Clinical Integration (Part C)

**Team 8** | Original Domain: `flwrlabs/shakespeare` (character-level, `WINDOW_SIZE=80`, `vocab=76`) → Target Domain: **Clinical Transcriptions & Prescriptions (MTSamples, de-identified)**.

## 1. Repository Transfer-Value Audit (`W1–W5`)

| Source Model | Transfer Verdict | Role in Workshop 6.1 |
| :--- | :---: | :--- |
| **W1 Classical Baselines** (`sklearn` Pipelines) | **Adapt Methodology + Zero-Shot LM** | Zero-shot next-char LM check + full-document medical TF-IDF (`word (1,2) + char (3,5)`) classical baseline & hybrid component. |
| **W2 `CharTransformer`** (`checkpoints/model_best.pt`, 3.2M params) | **Primary Transfer Backbone** | Zero-shot domain-shift measurement, index-preserving vocab surgery (`76 → 89`), clinical LM fine-tuning, and multi-chunk attention-pooled clinical classification. |
| **W4 `SeqTextAutoencoder`** (`ae_best.pt`, `vae_best.pt`) | **Partial Value (Coarse OOD Gate)** | Near-perfect (`ROC-AUC = 1.0000`) on coarse corrupted/garbled clinical notes; honestly bounded (`ROC-AUC = 0.66–0.68`) on subtle 1–2 char dosage/unit swaps (`mg ↔ mcg`, `10×`). |
| **W3 Double+Dueling DQN** (`agent_best.pt`) | **Rejected (Negative Transfer)** | Reward hacking favors lexical novelty & penalizes repetition; `WORD_CHARS` strips digits `0–9` and dosage symbols (`/`, `%`). Unsafe for clinical prescriptions. |
| **W5 1D GAN / WGAN-GP** (`gan_*_best.pt`) | **Rejected (Negative Transfer)** | Severe mode collapse (Vanilla PPL `83.4`) and incoherent noise (WGAN-GP PPL `20,259`); unacceptable clinical risk of fabricating invalid drug names or doses. |

## 2. Directory Structure (Strictly Isolated from `W1–W5`)

```text
Workshop_6.1/
├── src/
│   ├── config.py                  # Paths, constants, Top-5 & Binary triage definitions
│   ├── medical_preprocessing.py   # MTSamples download, SHA-256, Pandera, PHI audit, splits, vocab, W1 baselines
│   ├── medical_models.py          # Vocab surgery (76->89), multi-chunk AttentionPool classifier, W4 surgery
│   ├── transfer.py                # Zero-shot shift, LM transfer, 4 mandatory ablations, W4 anomaly benchmark
│   ├── tune_optuna.py             # Leakage-free Optuna TPE + MedianPruner on train_cv + hybrid fusion
│   ├── verify_autoresearch.py     # Fast single-scalar Autoresearch Verify script (<10s, test untouched)
│   ├── medical_metrics.py         # Clinical metrics, ECE/Brier, DCA Net Benefit, doc-clustered bootstrap CI
│   ├── evaluate_medical.py        # Single-pass held-out test eval, thresholds, hidden stratification, Master Table
│   ├── interpretability.py        # Attention Rollout + Embedding Integrated Gradients (12 cases + 5 failure modes)
│   ├── build_schematics.py        # Architecture & FDA SaMD clinical monitoring diagrams
│   └── build_report_pdf.py        # Compiles reports/group8_medical_final_report.pdf
├── tests/
│   ├── test_medical_data.py       # Zero cluster leakage, W1 invariants intact, vocab prefix alignment
│   └── test_transfer_contracts.py # Embedding surgery, forward/IG gradients, W4 surgery contracts
├── checkpoints/                   # Pure CPU state_dicts (weights_only=True) + .meta.json & .joblib
├── data/                          # Isolated MTSamples raw/processed splits & medical_vocab.json
├── reports/
│   ├── group8_medical_final_report.pdf
│   ├── references.bib             # 27 verified peer-reviewed citations with DOIs
│   ├── figures/                   # 300 DPI clinical evaluation, ablation, fairness & schematic plots
│   └── interpretability/          # 12 XAI case panels + 5 documented failure modes
└── requirements.txt
```

## 3. Reproducible End-to-End Execution

```bash
PY="Workshop_6/.venv/bin/python"

# Phase 1: Download MTSamples, PHI/Pandera audit, deduplicated grouped splits, medical vocab & W1 baselines
"$PY" Workshop_6.1/src/medical_preprocessing.py

# Phase 2: Zero-shot shift, clinical LM transfer, 4 mandatory ablations & W4 anomaly boundary
"$PY" Workshop_6.1/src/transfer.py --run all --epochs 3 --lm-epochs 3

# Phase 3: Optuna Bayesian polishing (internal train_cv) + Autoresearch Verify + Guard tests
"$PY" Workshop_6.1/src/tune_optuna.py --tfidf-trials 16 --nn-trials 3 --final-epochs 3
"$PY" Workshop_6.1/src/verify_autoresearch.py
"$PY" -m pytest Workshop_6.1/tests/ tests/test_invariants.py -v

# Phase 4: Held-out Test Evaluation (single pass), thresholds, DCA, hidden stratification & Master Table
"$PY" Workshop_6.1/src/evaluate_medical.py

# Phase 5: Clinical Interpretability (Attention Rollout + Integrated Gradients + 5 failure modes)
"$PY" Workshop_6.1/src/interpretability.py

# Phase 6: Schematics & Final English Scientific PDF Report (group8_medical_final_report.pdf)
"$PY" Workshop_6.1/src/build_schematics.py
"$PY" Workshop_6.1/src/build_report_pdf.py
```

## 4. Autoresearch Polishing Configuration

- **Scope:** `Workshop_6.1/src/transfer.py`, `Workshop_6.1/src/medical_models.py` *(preprocessing, splits, and tests are strictly read-only Guard invariants)*.
- **Metric:** Single-scalar penalized validation score `SCORE = mean_acc - 2*max(0, 0.80 - f1_macro) - 2*max(0, 0.85 - sensitivity)` (higher is better).
- **Verify:** `Workshop_6/.venv/bin/python Workshop_6.1/src/verify_autoresearch.py`
- **Guard:** `Workshop_6/.venv/bin/python -m pytest Workshop_6.1/tests/ tests/test_invariants.py -q && Workshop_6/.venv/bin/ruff check Workshop_6.1/src/`

## 5. Release Checklist (`v1.0-medical-final`)

- [x] `tests/test_invariants.py` and `Workshop_6.1/tests/` pass with zero leakage.
- [x] Held-out test set evaluated once with document-clustered bootstrap 95% CIs.
- [x] `Workshop_6.1/reports/group8_medical_final_report.pdf` compiled with 12 sections, Section 10 ≥600 words, and ≥25 verified DOI references.
- [ ] Ready to commit and tag: `git tag -a v1.0-medical-final -m "Workshop 6.1 Medical Domain Adaptation Final"`
