# Final Project — Iterative Clinical Report Writing with Editor Agents (Group 8)

### Video Demostration: https://www.youtube.com/watch?v=dMTSvYKWih0

**Course:** Machine Learning 2026-III — Universidad Distrital Francisco José de Caldas
**Topic (Team 8):** *Iterative Text Generation with Editor Agents*, medical application (W6):
a writer agent drafts short clinical reports, three editor agents check fluency, coherence and
factuality (dosing), and an evaluator agent decides whether a report is publishable.

Workshops 1–6 are frozen deliverables. This project **imports** their code and data read-only
(`shared/`, `Workshop_3/src/agent.py`, `Workshop_4/src/autoencoder.py`, the Workshop 6
MTSamples copy and medical vocabulary) and never modifies them.

---

## 1. The multi-agent system

```
            case (MTSamples note)            hidden labels: clean / fluency / coherence / factuality
                     │
   ┌─────────────────▼─────────────────┐
   │  WRITER  (Double+Dueling DQN)      │  picks 1 of K=6 candidate sentences per slot (4 slots)
   └─────────────────┬─────────────────┘
                     │ draft
   ┌─────────────────▼─────────────────┐
   │  EDITORS (REINFORCE policies)      │  fluency · coherence · factuality — flag / pass
   └─────────────────┬─────────────────┘
                     │ flags + confidences
   ┌─────────────────▼─────────────────┐
   │  EVALUATOR (Double+Dueling DQN)    │  accept  |  revise (≤3 rounds)  |  reject (last round)
   └─────────────────┬─────────────────┘
                     └── revise → writer rewrites the flagged slots
```

| Agent | Observation | Action | Reward |
|---|---|---|---|
| **Writer** | for each of the K candidates: W4 latent code, W2+W1 fluency profile, surface/dose features, similarity to the case and to the previous sentence (W4 and TF-IDF spaces, specialty profile), past flags; + specialty, slot, round | choose a candidate | informativeness − 1·(#flags) − revision cost ± accept bonus — *never sees the ground truth* |
| **Fluency editor** | W2 LM NLL profile (mean, max, std, p90, share of surprising chars), W4 reconstruction error, W1 char-trigram NLL and out-of-vocabulary rate, surface ratios | flag / pass | +1 TP, −0.5 FP, −1 FN, +0.1 TN on fluency defects |
| **Coherence editor** | W4 latent, similarities to case / previous sentence, W6 specialty-classifier probabilities and their similarity to the case profile | flag / pass | same, on off-topic sentences |
| **Factuality editor** | W6 dose checker (\|z\| of log-dose per drug/unit, unit never seen with that word), digits, LM NLL | flag / pass | same, FN = −2 (patient safety) |
| **Evaluator** | per-editor flag shares and max confidences, round, draft-level features | accept / revise-or-reject | +1 clean accepted; −0.5/−0.5/−1.5 per accepted fluency/coherence/factual defect; −0.05 per revision; reject: −1 if clean, +0.3 if defective |

**Why it is a mixed game.** Defective candidates are *more informative* (LM text is wordy, a
wrong dose keeps its numbers), so the writer is tempted to include them; editors are paid to
catch them and lose reward on false alarms; the evaluator trades off publishing speed against
leaking defects. The writer only learns quality *through* the editors, so whatever an editor
cannot see is exploitable — the core of the emergent dynamics.

## 2. Integration of Workshops 1–6

| Workshop | Where | Role |
|---|---|---|
| **W1** baselines | `components/classical.py`, `agents/heuristics.py` | char n-gram TF-IDF representation (compressed with SVD), char-trigram LM + OOV rate, TF-IDF specialty classifier (features of every system; the only features of `no_deep`); rule / greedy / logistic-regression writers, best-single-feature threshold editors, rule evaluator (= `no_rl` system) |
| **W2** deep learning | `components/text_models.py` | `shared.models.CharTransformer` trained as clinical char-LM → fluency features + text generation |
| **W3** RL | `agents/learners.py` | Double + Dueling DQN (writer, evaluator) with W3's `ReplayBuffer`; REINFORCE with a learned value baseline (editors) |
| **W4** autoencoders | `components/text_models.py` | `Workshop_4 SeqTextAutoencoder` as sentence encoder: latent = state representation, reconstruction error = anomaly signal |
| **W5** generative / adversarial | `pretrain.py`, `train.py` | LM-generated synthetic sentences and corruptions (synthetic data); writer vs. editors co-trained GAN-style (alternating updates); `no_adversarial` ablation |
| **W6** medical domain | `components/clinical.py`, rewards | MTSamples + W6 vocabulary, dose-plausibility checker, 10× / mg↔mcg dosing errors, specialty classification (out-of-fold on train), safety-weighted rewards, Top-5 specialties, unseen-specialty generalization |

## 3. Setup

Python 3.12+ (developed on 3.13.2, Windows 11, CPU). From this folder:

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The data is the MTSamples CSV already stored in `../Workshop_6/data/raw/mtsamples.csv`
(with its SHA-256 in `CHECKSUMS.txt`); nothing else is downloaded.

## 4. Reproducing everything

Run from `finalProject/` with the environment active. Times are for a laptop CPU.

```
python -m src.prepare_data                                    # ~10 s   corpus + document split
python -m src.pretrain --preset full                          # ~40 min LM, AE, banks, features
# (python -m src.pretrain --stage features  recomputes only the features, ~6 min)
python -m src.train --preset full --experiments full no_deep no_adversarial    # 3 seeds each
python -m src.train --preset full --experiments scale_editors_1 scale_editors_2 scale_writers_2 scale_writers_4
python -m src.evaluate --preset full                          # all tables and figures
python -m src.demo --episodes 3                               # readable transcripts for the demo video
python -m pytest tests -q                                     # 17 tests
```

`--preset quick` runs the whole pipeline on a small subsample in a few minutes (smoke test).

### Reproducibility

* One seed (`SEED = 42`) for data, pretraining and banks; training seeds 42, 43, 44; every
  script calls `shared.device.seed_everything`.
* Every hyperparameter lives in `src/config.py` (dataclasses) and is saved as JSON next to the
  results (`runs/<experiment>/config.json`, `reports/config_full.json`).
* Splits are **by document**, stratified by specialty (`data/processed/splits.json`): a
  document never appears in two splits. LM, AE, TF-IDF, n-gram LM, dose checker, specialty
  classifier (out-of-fold predictions on TRAIN) and feature standardization are fitted on
  TRAIN only. TEST and UNSEEN banks are used only by
  `src/evaluate.py`, all systems on the same sequence of cases.
* Checkpoints are pure tensors loaded with `weights_only=True` plus a `.meta.json`.

## 5. Project structure

```
finalProject/
├── src/
│   ├── config.py               # paths, presets, all hyperparameters
│   ├── prepare_data.py         # step 1: sentences + leakage-free split
│   ├── pretrain.py             # step 2: W2 LM, W4 AE, W1 models, W5 synthetic data, banks
│   ├── train.py                # step 3: multi-agent training loop
│   ├── evaluate.py             # step 4: test evaluation, ablations, game theory, ...
│   ├── demo.py                 # episode transcripts for the live demo / video
│   ├── experiments.py          # named ablation / scalability variants
│   ├── components/             # perception & domain: clinical.py, text_models.py, classical.py
│   ├── environment/            # bank.py, editorial_env.py, rollout.py
│   ├── agents/                 # networks.py, learners.py, heuristics.py, factory.py
│   └── analysis/               # game_theory.py, plots.py
├── tests/                      # environment contracts, agents, clinical rules, game theory
├── data/                       # processed corpus and candidate banks (generated)
├── checkpoints/                # perception models + trained teams per experiment/seed
├── runs/                       # training logs: history.csv, val.csv, run.json
└── reports/                    # result tables (.csv/.json/.md) and figures/
```

## 6. Outputs

| File | Content |
|---|---|
| `runs/<exp>/seed_<s>/history.csv` | per-50-episode training metrics of every agent (learning curves, strategies) |
| `reports/ablation_summary.csv` | full vs. no_deep vs. no_adversarial vs. no_rl (W1 team), mean ± std |
| `reports/baseline_comparison.csv` | each RL role replaced by its W1 heuristic |
| `reports/game_theory.json` | payoff matrices, pure Nash equilibria, Pareto front |
| `reports/robustness.csv`, `generalization.csv`, `scalability.csv` | stress tests |
| `reports/failure_analysis.json`, `failure_examples.md` | what leaks and why |
| `reports/emergence.json` | co-adaptation indicators computed from the logs |
| `reports/figures/` | learning curves, strategy evolution, arms race, heatmaps, bars |

## 7. Main results (TEST, 600 cases, mean ± std over seeds 42/43/44)

`system_score = P(clean & accepted) − P(defective & accepted) − P(dose error & accepted)`.

| System | system score | clean & accepted | defective & accepted | dose error & accepted |
|---|---|---|---|---|
| **full** (W1+W2+W4 perception, RL agents, adversarial co-training) | **0.520 ± 0.032** | 0.755 | 0.235 | **0.000** |
| no_adversarial (editors frozen after warm-up) | 0.513 ± 0.023 | 0.744 | 0.231 | 0.000 |
| no_deep (W1 features, linear agents) | 0.354 ± 0.008 | 0.535 | 0.180 | 0.001 |
| no_rl (W1 heuristic team) | 0.120 | 0.615 | 0.385 | 0.110 |

Paired bootstrap (95% CI) of the clean-and-accepted rate: full − no_rl = +0.14 [0.10, 0.18],
full − no_deep = +0.22 [0.19, 0.25], full − no_adversarial = +0.01 [−0.01, 0.03] (not significant).
During training the writer return rises from ≈0.5 to ≈2.5, the evaluator return from ≈−0.75 to
≈+0.55 and the clean-and-accepted rate from 0.26 to 0.70 (`reports/figures/learning_curves_full.png`).

Robustness (system score, RL team vs W1 team): subtle defects 0.43 vs −0.09; defect-heavy
cases 0.41 vs −0.17; a greedy "spammer" writer gets almost no defective reports published by the
RL team (0.06%, 1 of 1800) vs 3.2% by the W1 team. Scalability: 2 writers 0.53, 4 writers 0.57
(editors and evaluator see more drafts); 1 editor −0.00, 2 editors 0.01.

**Emergent behaviours observed** (`reports/emergence.json`, `game_theory.json`, figures):

* **Policing shapes the writer.** It stops choosing the defects its editors catch (dose errors
  12.3% → 0.8% of first-draft picks, fluency 11.5% → 0.8%) but keeps ≈9% off-topic sentences,
  the weakest editor's blind spot: 158 of 161 leaked defects on TEST are coherence defects.
* **Uncovered criteria are exploited.** With only 1 or 2 editors the writer floods the uncovered
  dimension (clean & accepted 0.06 / 0.24 vs 0.76 with three editors).
* **Editor complacency.** When a defect becomes rare, its editor's recall decays (fluency
  0.95 → 0.49, factuality 1.00 → 0.83): the rational response to a lower prior, which also makes
  the system fragile if the writer changes behaviour.
* **No pure Nash equilibrium.** The writer × editors meta-game has a best-response cycle
  (RL writer → threshold editors → rule writer → RL editors → RL writer) and a single mixed
  equilibrium (writer 68% RL / 32% rule; editors 30% RL / 70% threshold) whose expected welfare
  (0.44) is 0.11 below the best cell (RL writer vs threshold editors, 0.55).

Negative or mixed results, reported as such: adversarial co-training does not significantly
beat frozen editors; the W1 threshold editors and the rule evaluator are on par with their RL
counterparts (0.53 / 0.54 vs 0.52) — the RL gain comes from the writer (0.52 vs 0.41 for the rule
writer); the logistic-regression writer trained on the hidden labels (privileged information)
beats the RL writer (0.70); on unseen specialties every system leaks many off-topic sentences
(full −0.06 vs W1 team −0.46).

## 8. Limitations (honest scope)

* The writer **composes** reports by selecting among real, generated and corrupted sentences
  (as W3's agent selected among LM candidates); it does not generate free text token by token.
* Ground-truth defect labels come from how candidates were built (simulation), not from
  clinician annotation; "clinical-grade" here means *no planted defect*.
* MTSamples is a public, de-identified corpus of transcription samples, not real EHR data.
