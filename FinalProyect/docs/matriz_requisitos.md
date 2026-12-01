# Team 8 delivery requirements

Page 6 of *Machine Learning — Final Project* assigns the Team 8 task. Pages 7–12 describe integration, deliverables and assessment. Paths start at `FinalProyect/`.

| Pages | Requirement | Evidence and current status | Work needed for delivery |
|---|---|---|---|
| 2, 6–7 | Writer, fluency/coherence/factuality editors, judge, W1–W6 integration | Implemented in a closed Spanish report grammar. See the [integration inventory](integracion_talleres.md). | Expand writing styles and cases beyond the current four fields. |
| 8 | **5–10 page system design** covering agent objectives, observations, actions, rewards, integration and emergence hypotheses | The README documents the episode, networks and rewards. | Write the paginated design, diagram interactions and justify the order and cost of edits. |
| 7–8 | Reproducible implementation and training, neural and RL components per agent type | CPU training and inference, deterministic seeds, loss logs, policy checkpoints and automated tests. | Reproduce from a clean clone on another machine. |
| 8, 10–11 | **10–15 page experimental results**, learning curves, convergence and strategy evolution | Single-seed histories and per-role curves. Phase 2 pairs pre-RL and validation-selected policies. | Run the full multi-seed profile, quantify variation and convergence, and chart action frequencies. |
| 8, 10–11 | Compare W1 and ablate RL, deep networks and adversarial training | Phase 2 includes W1, writer alone, the edited writer, initial policies and a matched W5 reward ablation. | Run the prepared campaign, add feature and Transformer ablations, and estimate paired effects across seeds. |
| 8, 11 | Failure analysis and negative results | The historical judge overestimated fluency and coherence. Phase 2 compares the judge to the audit by criterion and scenario. | Review failures blind, analyze unit errors and report performance by subgroup. |
| 8–10 | **8–10 page multi-agent analysis**, adaptation, emergent properties and game theory | Writer/editor swaps test partner dependence. Roles are predefined. | Test matched-pair advantages across independent seeds, freeze partners over time and estimate quality/cost Pareto trade-offs. |
| 9, 11 | Scalability, robustness and generalization | Held-out fact combinations with omissions, contradictions and valid paraphrases. | Vary editor count and horizon, measure time and memory, and reserve new report structures and adversarial proposals. |
| 9, 11 | **5–8 page domain validation**, expert utility, deployment limits and clinical integration | Synthetic scoring checks visible facts and input provenance. | Obtain blinded expert review, define a clinical error rubric and document workflow, privacy and oversight. |
| 9, 12 | **group8_final_project.pdf**, **40–50 pages recommended**, at least **30 peer-reviewed references** | Technical evidence and a writing plan are available. | Combine the four sections with abstract, introduction and related work, background, design, implementation, experiments, multi-agent dynamics, domain integration, conclusions, future work and references. |
| 9, 11–12 | Reproducible repository, checkpoints, logs and visualizations | The first run is archived. Phase 2 separates the technical and full profiles and records checkpoint hashes. | Archive the completed campaign, review artifact sizes and reproduce it on another machine. |
| 9, 12 | Live demo or **5–10 minute** narrated video showing interaction and learning | The case CLI generates an inspectable episode. | Select a successful case and a failure, prepare visuals and rehearse or record narration. |
| 12 | **30-minute presentation** and **v1.0-final** tag | Reserved for submission. | Prepare slides and timings, rehearse and tag the verified delivery commit. |

## Grading criteria

### Phase 2 evidence available for grading

- **Implementation and reproducibility, pages 7–8 and 12.** Ten CPU tests passed. Both first-run checkpoints reproduced all 20 archived paired cases and scores exactly. Reports and input facts remain in Spanish. [Archive verification](../artifacts/phase2_technical/archive_replay.json)
- **Results and robustness, pages 8–11.** Four reserved records yielded 16 clean, omission, contradiction and paraphrase probes. Expected audit scores were verified before model comparison. Pooled quality was 0.9531 for the perturbed W1 comparison, 0.6953 for the W5 writer and 1.0000 for the edited W5 writer. Final factuality MAE was 0.5000. [Holdout](../artifacts/phase2_technical/holdout.json) · [Results](../artifacts/phase2_technical/summary.json)
- **Partner dependence, pages 8–10.** Matched initial quality was 0.8047. The trained W5 writer scored 0.7422 with initial editors and 1.0000 with trained editors. Swapping trained editors between W5 arms produced zero change in final quality in seed 8. [Pair-level evidence](../artifacts/phase2_technical/pairs/seed8_w5__seed8_w5__best_writer_initial_editors/example.json)
- **Next experiment.** The full profile is prepared with three policy seeds, six fits, 48 new reserved records and 54 evaluated pairings. Only its plan has been executed. Multi-seed uncertainty, expert review, scalability and the final presentation remain open. [Full profile](../configs/phase2_full.json)

### Rubric weights

| Page 10 component | Weight | Evidence needed |
|---|---:|---|
| Design | 15% | Paginated design with justified decisions. |
| Implementation | 20% | Clean-clone reproduction, tests and archived policies. |
| Learning and convergence | 20% | Multi-seed curves against initial and fixed policies. |
| Emergence | 15% | Controlled partner swaps and frozen-policy experiments. |
| Workshop integration | 15% | Traceability across W1–W6 and matched-budget ablations. |
| Analysis and interpretation | 10% | Attributed gains, failures and sensitivity to partner and scenario. |
| Domain relevance and validation | 5% | Expert assessment of utility, factuality and limitations. |

Report sample size, dispersion and direction even when W1 wins or ties. Error rates by visit reason and infrequent values can inform an assessment of subgroup differences.
