import json
import unittest

import torch

from FinalProyect.src.agents.models import Agents, encode
from FinalProyect.src.environment.domain import (
    CRITERIA, FIELDS, VALUES, Case, audit, baseline, candidate, cases, render_action,
)
from FinalProyect.src.environment.episode import episode
from FinalProyect.src.evaluate import compare
from FinalProyect.src.settings import DEFAULT_CONFIG, setup


class CycleTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(DEFAULT_CONFIG.read_text())
        setup(self.config)
        self.data = cases(self.config)
        self.case = self.data["train"][0]

    def test_partitions_are_disjoint_by_content_and_invariant_to_model_seed(self):
        all_cases = [c for group in self.data.values() for c in group]
        self.assertEqual(len({c.id for c in all_cases}), len(all_cases))
        self.assertEqual(len({tuple(c.facts.items()) for c in all_cases}), len(all_cases))
        self.assertEqual(self.data, cases(dict(self.config, seed=54)))

    def test_codec_covers_longest_possible_report_and_surface_variants(self):
        longest = Case("length", {k: max(v, key=len) for k, v in VALUES.items()})
        for style in ("copy", "default", "compact"):
            text = "\n".join(render_action(longest, k, style) for k in FIELDS)
            self.assertFalse(torch.any(encode(text) == 1))

    def test_independent_audit_handles_mixed_claims_and_duplicates(self):
        self.assertEqual(audit(self.case, baseline(self.case))["quality"], 1)
        text = f"Motivo: {self.case.facts['motivo']}.\nPulso: 0 lpm.\nDato extra."
        scores = audit(self.case, text)
        self.assertEqual(scores["factuality"], 1 / 3)
        self.assertEqual(scores["coverage"], 0.25)
        self.assertEqual(scores["unsupported_rate"], 2 / 3)
        duplicate = baseline(self.case) + "\n" + baseline(self.case).splitlines()[0]
        self.assertEqual(audit(self.case, duplicate)["exact_report"], 0)
        self.assertLess(audit(self.case, duplicate)["coherence"], 1)
        self.assertEqual(audit(self.case, "")["coverage"], 0)

    def test_concurrent_edits_and_factual_provenance(self):
        draft = "pulso:  0 lpm\nmotivo:  " + self.case.facts["motivo"]
        orderly = candidate("coherence", self.case, draft)
        factual = candidate("factuality", self.case, draft)
        self.assertEqual((factual.key, factual.value), ("pulso", self.case.facts["pulso"]))
        current = candidate("fluency", self.case, draft).apply(draft)
        current = factual.apply(orderly.apply(current))
        self.assertEqual(audit(self.case, current)["factuality"], 1)
        self.assertEqual(audit(self.case, current)["coherence"], 1)
        addition = candidate("factuality", self.case, current)
        self.assertEqual(addition.value, self.case.facts[addition.key])
        self.assertGreater(audit(self.case, addition.apply(current))["coverage"], 0.5)

    def test_episode_produces_gradients_for_every_policy(self):
        agents = Agents()
        losses = []
        for case in self.data["train"][:6]:
            trace, decisions = episode(agents, case, self.config, sample=True)
            self.assertLessEqual(len(trace["rounds"]), self.config["max_rounds"])
            self.assertEqual(trace["final_scores"]["external"], audit(case, trace["final_text"]))
            for records in decisions.values():
                losses.extend(-lp * r - 0.012 * ent for lp, ent, r in records)
        torch.stack(losses).sum().backward()
        for net in [agents.writer, agents.reviser, *agents.editors.values(), agents.judge]:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters()))

    def test_paired_evaluation_is_deterministic(self):
        agents = Agents().eval()
        group = self.data["test"][:3]
        a, traces = compare(agents, group, self.config)
        self.assertEqual((a, traces), compare(agents, group, self.config))
        for case, row, trace in zip(group, a["cases"], traces, strict=True):
            self.assertEqual(row["input"], trace["input"])
            self.assertEqual(row["input"]["id"], case.id)
            self.assertEqual(row["w1"], audit(case, row["w1_text"]))
            self.assertEqual(row["edited"], audit(case, row["final"]))
            self.assertEqual(set(row["final_judge"]), set(CRITERIA))


if __name__ == "__main__":
    unittest.main()
