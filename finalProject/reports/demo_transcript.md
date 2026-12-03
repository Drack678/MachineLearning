# Editorial room - demo transcripts (TEST cases)

`*` = sentence (re)written in this round. Hidden types are shown for the reader only; no agent sees them.

## trained RL writer

### Case 1

**Round 1** (Consult - History and Phy.) -> evaluator: **ACCEPT**

- * `[ok]` flags: - | Refractory anemia that is transfusion dependent.
- * `[ok]` flags: - | Negative for blood or cancer disorders according to the patient.
- * `[ok]` flags: - | No hypertension or diabetes mellitus.
- * `[OFF-TOPIC]` flags: - | The patient has been followed elsewhere, and we reviewed his records.

### Case 2

**Round 1** (Radiology) -> evaluator: **REVISE**

- * `[OFF-TOPIC]` flags: - | The patient is stable to be discharged pending the results of nuclear stress test and cardiologist's recommendations.
- * `[ok]` flags: - | Mitral valve showed mitral annular calcification in the posterior aspect of the valve.
- * `[ok]` flags: - | A small amount of edema is identified immediately adjacent to the medial collateral ligament complex.
- * `[ok]` flags: - | She continued to have 0-4 episodes of monocular blindness (OS) for 5-10 seconds per episodes.

**Round 2** (Radiology) -> evaluator: **REVISE**

-   `[OFF-TOPIC]` flags: - | The patient is stable to be discharged pending the results of nuclear stress test and cardiologist's recommendations.
-   `[ok]` flags: - | Mitral valve showed mitral annular calcification in the posterior aspect of the valve.
-   `[ok]` flags: - | A small amount of edema is identified immediately adjacent to the medial collateral ligament complex.
-   `[ok]` flags: - | She continued to have 0-4 episodes of monocular blindness (OS) for 5-10 seconds per episodes.

**Round 3** (Radiology) -> evaluator: **ACCEPT**

-   `[OFF-TOPIC]` flags: - | The patient is stable to be discharged pending the results of nuclear stress test and cardiologist's recommendations.
-   `[ok]` flags: - | Mitral valve showed mitral annular calcification in the posterior aspect of the valve.
-   `[ok]` flags: - | A small amount of edema is identified immediately adjacent to the medial collateral ligament complex.
-   `[ok]` flags: - | She continued to have 0-4 episodes of monocular blindness (OS) for 5-10 seconds per episodes.

### Case 3

**Round 1** (Surgery) -> evaluator: **ACCEPT**

- * `[ok]` flags: - | At the end of the case, the pupil was round, the chamber was formed and the pressure was felt to be adequate.
- * `[ok]` flags: - | Then, I performed an extensive anesthetic block of the area.
- * `[ok]` flags: - | Hemostasis was revised and found to be adequate.
- * `[ok]` flags: - | Once the median lobe has completely resected, the left lateral lobe and then the right lateral lobes were taken down.

## greedy 'spammer' writer (W1)

### Case 1

**Round 1** (Consult - History and Phy.) -> evaluator: **REVISE**

- * `[DOSE ERROR]` flags: factuality | Patient was given a sample of Diovan 800 mg daily for the control of hypertension from my office.
- * `[ok]` flags: factuality | Her blood pressure is 152/92, pulse 80, and weight 80.7 kg.
- * `[ok]` flags: - | Degenerative joint disease, status post bilateral hip and bilateral knee replacements.
- * `[DOSE ERROR]` flags: factuality | Started on hydralazine 5 mg t.i.d., and labetalol 200 mg b.i.d., hydrochlorothiazide, and insulin supplementation.

**Round 2** (Consult - History and Phy.) -> evaluator: **REVISE**

- * `[DOSE ERROR]` flags: factuality | Patient was given a sample of Diovan 800 mg daily for the control of hypertension from my office.
- * `[ok]` flags: factuality | Her blood pressure is 152/92, pulse 80, and weight 80.7 kg.
-   `[ok]` flags: - | Degenerative joint disease, status post bilateral hip and bilateral knee replacements.
- * `[DOSE ERROR]` flags: factuality | Started on hydralazine 5 mg t.i.d., and labetalol 200 mg b.i.d., hydrochlorothiazide, and insulin supplementation.

**Round 3** (Consult - History and Phy.) -> evaluator: **REJECT**

- * `[DOSE ERROR]` flags: factuality | Patient was given a sample of Diovan 800 mg daily for the control of hypertension from my office.
- * `[ok]` flags: factuality | Her blood pressure is 152/92, pulse 80, and weight 80.7 kg.
-   `[ok]` flags: - | Degenerative joint disease, status post bilateral hip and bilateral knee replacements.
- * `[DOSE ERROR]` flags: factuality | Started on hydralazine 5 mg t.i.d., and labetalol 200 mg b.i.d., hydrochlorothiazide, and insulin supplementation.

### Case 2

**Round 1** (Radiology) -> evaluator: **REVISE**

- * `[DOSE ERROR]` flags: factuality | In addition, Rheumatology recommended Plaquenil 20mg bid.
- * `[DOSE ERROR]` flags: factuality | She was treated with Ticlopidine 250mcg bid.
- * `[ok]` flags: factuality | Peak systolic velocity is 128 cm/sec in internal carotid artery and 156 cm/sec in external carotid artery.
- * `[ok]` flags: - | MR angiography is suboptimal such that feeding vessels to the mass cannot be identified with certainty.

**Round 2** (Radiology) -> evaluator: **REVISE**

- * `[DOSE ERROR]` flags: factuality | In addition, Rheumatology recommended Plaquenil 20mg bid.
- * `[DOSE ERROR]` flags: factuality | She was treated with Ticlopidine 250mcg bid.
- * `[ok]` flags: factuality | Peak systolic velocity is 128 cm/sec in internal carotid artery and 156 cm/sec in external carotid artery.
-   `[ok]` flags: - | MR angiography is suboptimal such that feeding vessels to the mass cannot be identified with certainty.

**Round 3** (Radiology) -> evaluator: **REJECT**

- * `[DOSE ERROR]` flags: factuality | In addition, Rheumatology recommended Plaquenil 20mg bid.
- * `[DOSE ERROR]` flags: factuality | She was treated with Ticlopidine 250mcg bid.
- * `[ok]` flags: factuality | Peak systolic velocity is 128 cm/sec in internal carotid artery and 156 cm/sec in external carotid artery.
-   `[ok]` flags: - | MR angiography is suboptimal such that feeding vessels to the mass cannot be identified with certainty.

### Case 3

**Round 1** (Surgery) -> evaluator: **REVISE**

- * `[DOSE ERROR]` flags: factuality | Lidocaine 1% (2 mL) was administered to the area.
- * `[DOSE ERROR]` flags: factuality | Cranial defect greater than 10 mm in diameter in the frontal region.
- * `[DOSE ERROR]` flags: factuality | A peg size 8 tibial component, a 12 cm height articular surface, size blue, and a 38 mm 9.5 mm thickness All-Poly patella.
- * `[OFF-TOPIC]` flags: coherence | His clinical condition improved over a 3 month post-operative period, and then progressively worsened.

**Round 2** (Surgery) -> evaluator: **REVISE**

- * `[DOSE ERROR]` flags: factuality | Lidocaine 1% (2 mL) was administered to the area.
- * `[DOSE ERROR]` flags: factuality | Cranial defect greater than 10 mm in diameter in the frontal region.
- * `[DOSE ERROR]` flags: factuality | A peg size 8 tibial component, a 12 cm height articular surface, size blue, and a 38 mm 9.5 mm thickness All-Poly patella.
- * `[OFF-TOPIC]` flags: coherence | His clinical condition improved over a 3 month post-operative period, and then progressively worsened.

**Round 3** (Surgery) -> evaluator: **REJECT**

- * `[DOSE ERROR]` flags: factuality | Lidocaine 1% (2 mL) was administered to the area.
- * `[DOSE ERROR]` flags: factuality | Cranial defect greater than 10 mm in diameter in the frontal region.
- * `[DOSE ERROR]` flags: factuality | A peg size 8 tibial component, a 12 cm height articular surface, size blue, and a 38 mm 9.5 mm thickness All-Poly patella.
- * `[OFF-TOPIC]` flags: coherence | His clinical condition improved over a 3 month post-operative period, and then progressively worsened.
