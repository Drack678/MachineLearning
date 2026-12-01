# Team 8 · Iterative Text Generation with Editor Agents

A neural writer turns four synthetic facts into a short Spanish medical report. Three editors propose fluency, coherence and factuality corrections. The writer accepts or rejects each proposal. A learned judge rates the draft and final report, and a deterministic audit checks the visible claims against the input.

**Phase 2 technical result.** On four reserved records under four paired scenarios, the W5 writer alone scored 0.6953 and the edited writer scored 1.0000 in mean external quality. With the same trained writer and its initial editors, quality fell to 0.7422. The full three-seed campaign is configured for a separate run. [Technical results](artifacts/phase2_technical/summary.json)

## Run from the Git root

Run PowerShell from the directory containing `Workshop_1`, `shared` and `FinalProyect`. The project imports two workshop architectures. The original environment used Windows, Python 3.12.14, PyTorch 2.6.0+cpu and one CPU thread. This machine already has the project virtual environment. On a fresh Windows clone, install the pinned packages once.

```powershell
py -3.12 -m venv .\FinalProyect\.venv
$python = '.\FinalProyect\.venv\Scripts\python.exe'
& $python -m pip install -r .\FinalProyect\requirements.txt
```

The first machine used the bundled Codex Python to create a virtual environment with `--system-site-packages` and installed PyTorch 2.6.0 inside it. The commands below work with the prepared interpreter. The original train, evaluate, plot, case and test entry points remain available.

### Full campaign for the next session

From the **Git root**, run this PowerShell command to train, evaluate all pairings and generate the output files.

```powershell
& .\FinalProyect\.venv\Scripts\python.exe -B -m FinalProyect.src.experiment --profile full
```

Only the plan for this profile was checked in this session. The [full configuration](configs/phase2_full.json) uses seeds 8, 23 and 41, 12 epochs of 128 episodes per arm, 48 reserved records and 192 record/scenario combinations. The six fits support six matched initial pairs, a 6 × 6 grid of trained writers and editor teams, and 12 within-run before/after swaps. Outputs go to `FinalProyect/artifacts/phase2_full/`. A complete rerun regenerates the named profile. Add `--evaluate-only` to reuse its existing initial and best checkpoints and regenerate comparisons.

### Small CPU commands verified in this session

```powershell
$python = '.\FinalProyect\.venv\Scripts\python.exe'
$cli = '.\FinalProyect\artifacts\phase2_technical\cli'
& $python -B -m unittest discover -s .\FinalProyect\tests -v
& $python -B -m FinalProyect.src.verify_archive
& $python -B -m FinalProyect.src.evaluate --smoke --output $cli
& $python -B -m FinalProyect.src.train --config .\FinalProyect\configs\phase2_technical.json --adversarial-weight 0 --output $cli
& $python -B -m FinalProyect.src.evaluate --checkpoint "$cli\best.pt"
& $python -B -m FinalProyect.src.evaluate --checkpoint .\FinalProyect\artifacts\technical\best.pt --case .\FinalProyect\examples\entrada.json --output $cli
& $python -B -m FinalProyect.src.plot_history --output $cli
& $python -B -m FinalProyect.src.experiment --profile technical
& $python -B -m FinalProyect.src.experiment --profile technical --evaluate-only
& $python -B -m FinalProyect.src.experiment --profile full --plan
```

All ten tests passed. The archive verification checked both historical checkpoint hashes and reproduced all per-case texts, scores and aggregate means for each 20-case evaluation. The technical CLI directory holds its own small training run and the single-case trace from the archived checkpoint. [Archive replay](artifacts/phase2_technical/archive_replay.json) · [Technical configuration](configs/phase2_technical.json)

### Phase 2 comparison protocol

The challenge sampler excludes the fact combinations in the original and both phase-2 train, validation and ordinary test splits. Both profiles use the same shuffled eligible population and take disjoint ranges. Training and model selection use the ordinary splits. The reserved scenarios enter only the paired evaluation. The technical profile uses 12 training records, four validation records, two epochs of 12 episodes and one policy seed. It reserves four further records for the challenge.

Each reserved record appears in four conditions. The clean condition preserves generated text. Omission removes the designated field if present. Contradiction replaces its value with a different allowed value, appending the incorrect clause if necessary. Paraphrasing rewrites recognized clauses while retaining their actual values, including any mistakes. The gold probes cover visit reason, temperature, pulse and oxygen saturation. A hand-labeled test checks wording such as `Tª de 36.7 °C.` and rejects wrong units, negation and an unsupported extra assertion.

Before comparing policies, the runner audits every transformed template against expected fluency, coherence, factuality, coverage, unsupported rate and exactness. Each method receives the same record and intervention. W1 is the fixed template after that intervention. Writer-only is the transformed generated draft. The edited system starts from **that exact draft**. A template regenerated from the unaltered facts scores 1.0000 on the clean condition. The pooled score for W1 also includes deliberately damaged template outputs.

Each seed starts with a fitted and frozen AE. The `initial` checkpoint is taken before any RL or discriminator update. The `best` checkpoint is selected on validation. Both W5 arms use the same policy seed, splits and budget. At a swap the writer retains its generator, reviser, judge, discriminator and encoder. The donor supplies all three editor heads **and their own encoder**. The writer-side judge rates each system so changing only editors keeps the judge fixed. The stored signed bias is judge minus audit. Mean absolute error (MAE) reports discrepancy without cancellation.

### Phase 2 technical results

| Scenario, four records each | W1 after intervention | W5 writer only | W5 writer with editors |
|---|---:|---:|---:|
| Clean | 1.0000 | 0.7292 | 1.0000 |
| Omission | 0.9375 | 0.6406 | 1.0000 |
| Contradiction | 0.8750 | 0.6198 | 1.0000 |
| Valid wording change | 1.0000 | 0.7917 | 1.0000 |
| Mean external quality | **0.9531** | **0.6953** | **1.0000** |

The matched initial teams scored 0.8047. The W5 and zero-weight teams both reached 1.0000 after training, and swapping their trained editor teams preserved that score in both directions. The writer-only score with zero adversarial reward was 0.6719. Pairing the trained W5 writer with initial editors scored 0.7422. The initial W5 writer with trained editors scored 1.0000. These are results from ten pairings on repeated versions of four records. The full campaign will measure variation across independent policy seeds.

| W5 judge MAE on 16 paired scenarios | Fluency | Coherence | Factuality |
|---|---:|---:|---:|
| Writer draft | 0.1719 | 0.2396 | 0.2344 |
| Final report | 0.0000 | 0.0000 | 0.5000 |

The final judge underestimated factuality by 0.5000 on average. A high external quality score on this closed grammar does not establish performance on free clinical prose. [Audit probes and expected labels](artifacts/phase2_technical/holdout.json) · [Paired model results](artifacts/phase2_technical/summary.json) · [Edited episode](artifacts/phase2_technical/pairs/seed8_w5__seed8_w5__best/example.json)

### Files produced by either profile

| Path relative to `artifacts/phase2_<profile>/` | Contents |
|---|---|
| `design.json`, `holdout.json` | Effective settings, suite fingerprint, fact inputs, scenario, challenged field, Spanish probe and audited gold labels. |
| `models/seed<seed>_<arm>/config.json`, `splits.json` | Settings and ordinary splits for the run. Arm names are `w5` and `no_w5`. |
| `models/seed<seed>_<arm>/episodes.jsonl`, `history.json`, `ae_loss.json` | Per-episode actions, rewards, judge scores, external scores, validation metrics and AE losses. |
| `models/seed<seed>_<arm>/initial.pt`, `best.pt`, `curves.svg` | CPU weights before RL and at the selected epoch, plus English-labeled training and reward curves. |
| `pairs/<writer>__<editors>__<stages>/cases.jsonl`, `example.json` | Every paired report, its audit, its judge scores, source facts and a full episode trace. |
| `summary.json` | Checkpoint fingerprints, per-scenario and pooled results, judge bias and MAE, paired quality effects and dispersion across seeds where available. |

The implementation lives in `src/agents/`, `src/environment/`, `src/train.py` and `src/evaluate.py`. The phase-2 entry point is `src/experiment.py`. Profile settings extend `config.json`. [Example learning curves](artifacts/phase2_technical/models/seed8_w5/curves.svg)

## Records and episodes

The JSON input contains `id` and `facts`. The original Spanish schema uses `motivo` (control, seguimiento, ingreso or observación), `temperatura` (36,2–37,9 with a space and °C), `pulso` (60–95 with a space and lpm) and `saturación` (94–99 with a space and %). These are the synthetic generator’s ranges. The [sample input](examples/entrada.json) can be edited for a single-case demonstration.

Fact combinations are sampled without replacement, then split. In the first run the split sizes were 64/12/20, with data seed 608 and policy seed 8. Training uses only the training split. Validation selects the best external final quality with earliest-epoch tie breaking. Evaluation loads the checkpoint on CPU and uses greedy decisions on paired cases.

| Participant | Observation and actions | Training signal and horizon |
|---|---|---|
| Writer | A causal Transformer chooses the next field and its surface form given input characters and previous actions. It can copy, abbreviate, use a fixed default, or stop after one clause. Fields cannot repeat. Its reviser sees the current representation, the proposed change and editor identity. | Terminal draft and final quality, judge and discriminator signals. Accept/reject decisions use the gain in external quality minus edit cost. Generation ends after at most four fields. |
| Fluency editor | Frozen text latent plus field presence, value match, formatting and position. Keep or normalize capitalization, spacing and final punctuation. | Improvement in proposed and applied fluency, less proposal cost. One decision per round. |
| Coherence editor | Same shared draft and features. Keep or reorder clauses in reference field order. | Improvement in ordered field pairs, less proposal cost. One decision per round. |
| Factuality editor | Draft and aligned source facts. Keep, correct one contradiction or add the first missing field. | Mean of factuality and coverage. Every factual edit records case, field and source value. |
| Judge | Text latent and alignment features. Three categorical heads on one MLP assign 0, 0.5 or 1 to each criterion. | Each criterion receives `1 − 2 × absolute error` against the external audit, once for the draft and once for the final report. |

All editors see the same draft at the start of a round. The writer processes proposals in fluency, coherence and factuality order, applying accepted operations to the current text. An unchanged round or the three-round limit ends the episode.

### Models and reward

The W2 Transformer uses one causal layer, two heads, width 24 and zero dropout. W4's AE learns character reconstruction with padding masked out. The frozen 12-dimensional latent joins 16 field indicators. Policy MLPs have 32 hidden tanh units. Training uses REINFORCE with categorical exploration, moving reward averages per role (0.95 memory), an entropy bonus of 0.012, Adam at 0.002 and joint gradient clipping at norm 2.

Editors receive the proposed and applied criterion gains minus 0.015 per proposal attempt. The reviser receives the signed net utility of accepting or rejecting. The writer's terminal reward adds draft and final quality, subtracts one and adds `0.12 × (2 × D(draft) − 1)` and `0.10 × (mean final judge score − 0.5)`. A discriminator MLP on the frozen latent uses Adam at 0.002 and binary cross-entropy on one synthetic reference and one generated draft per training episode. Its probability enters the writer reward before the discriminator update. The W5 ablation sets that coupling weight to zero.

### External audit

| Metric | Definition on the visible report |
|---|---|
| Fluency | Fraction of clauses with initial uppercase, final period and regular spacing. |
| Coherence | Fraction of recognized field pairs in strictly increasing reference order. A single recognized field scores one. |
| Factuality | Fraction of clauses whose field, value and unit are supported. An unknown statement counts as unsupported. |
| Coverage | Distinct correct fields divided by four. |
| Unsupported rate | Fraction of unknown or contradictory clauses. An empty report has zero unsupported rate and zero coverage. |
| Exact report | All four correct facts in exactly four clauses, regardless of style and order. |
| Quality | Mean of fluency, coherence, factuality and coverage on the 0–1 scale. |

## Archived first run

Four epochs of 64 episodes, 40 AE pretraining steps and one seed. Both conditions selected epoch 1. A repeat on the original machine reproduced the weights, logs and paired results. The learned judge gave every draft maximum fluency and coherence.

| System, 20 cases | Fluency | Coherence | Factuality | Coverage | Unsupported rate | Quality |
|---|---:|---:|---:|---:|---:|---:|
| W1 template | 1 | 1 | 1 | 1 | 0 | 1 |
| Writer draft | 0.2500 | 0.5000 | 1 | 1 | 0 | 0.6875 |
| Edited writer | 1 | 1 | 1 | 1 | 0 | 1 |
| Draft with zero adversarial weight | 0.8875 | 0.6667 | 1 | 1 | 0 | 0.8885 |
| Edited writer with zero adversarial weight | 1 | 1 | 1 | 1 | 0 | 1 |

In `test-000`, the editors fixed format and order while preserving all values. In the exploratory `train-000` episode, a factual edit restored 37,1 °C but saturation remained missing. W1 reaches the ceiling under the original grammar. One hypothesis for partner swaps is that a writer can delegate formatting when edits cost little. [Archived test trace](artifacts/technical/example.json) · [Archived factual correction](artifacts/technical/smoke.json)

The original files under `artifacts/technical/` and `artifacts/no_adv/` retain their original language, hashes, logs, checkpoints and graphs. New English outputs are written separately. Module names, tensor shapes, token indices and the order of categorical outputs are stable. The loader maps three archived editor-head prefixes in memory. Legacy CLI writes targeting an archive are redirected under `artifacts/reproduction/`. [Workshop integration](docs/integracion_talleres.md) · [Requirements matrix](docs/matriz_requisitos.md)
