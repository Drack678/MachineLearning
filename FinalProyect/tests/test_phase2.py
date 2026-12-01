import unittest
from unittest.mock import patch

import torch

from FinalProyect.src.agents.models import Agents, encode
from FinalProyect.src.environment.challenge import SCENARIOS, Scenario, verify_suite
from FinalProyect.src.environment.domain import FIELDS, VALUES, Case, audit, baseline, cases
from FinalProyect.src.environment.episode import episode
from FinalProyect.src.experiment import PROFILES, reserved_suite
from FinalProyect.src.settings import DEFAULT_CONFIG, read_config, setup


class PhaseTwoTests(unittest.TestCase):
    def setUp(self):
        self.config = read_config(PROFILES["technical"])
        setup(self.config)
        self.case = Case("fixture", dict(zip(FIELDS, ("control", "36,7 °C", "70 lpm", "96 %"),
                                            strict=True)))

    def test_hand_labeled_spanish_wording_and_false_friends(self):
        text = "Acude por control. Tª de 36.7 °C. FC de 70 lpm. SpO2 de 96 %."
        self.assertEqual(audit(self.case, text)["quality"], 1)
        for bad in ("Tª de 36.7 °F.", "Sin FC de 70 lpm.", "FC de 70 lpm y fiebre."):
            self.assertEqual(audit(self.case, bad)["unsupported_rate"], 1)
        self.assertEqual(audit(self.case, text.replace("FC de 70 lpm. ", ""))["coverage"], 0.75)
        wrong = audit(self.case, text.replace("70 lpm", "71 lpm"))
        self.assertEqual((wrong["factuality"], wrong["coverage"]), (0.75, 0.75))

    def test_holdout_gold_and_disjointness_by_facts(self):
        suite = reserved_suite(self.config)
        self.assertEqual(len(verify_suite(suite)), len(SCENARIOS) * self.config["heldout_cases"])
        held = {tuple(s.case.facts.values()) for s in suite}
        self.assertEqual(len(held), self.config["heldout_cases"])
        for path in (DEFAULT_CONFIG, *PROFILES.values()):
            for group in cases(read_config(path)).values():
                self.assertTrue(held.isdisjoint(tuple(c.facts.values()) for c in group))
        later = reserved_suite(read_config(PROFILES["full"]) | {"heldout_cases": 2})
        self.assertTrue(held.isdisjoint(tuple(s.case.facts.values()) for s in later))

    def test_longest_variant_is_representable_without_truncation(self):
        longest = Case("longest", {key: max(values, key=len) for key, values in VALUES.items()})
        for kind in SCENARIOS:
            for field in FIELDS:
                row = Scenario(longest, kind, field).transform(baseline(longest))
                self.assertEqual(encode(row).numel(), 96)

    def test_swapped_editors_use_their_own_encoder_and_preserve_writer_draft(self):
        writer, donor = Agents().eval(), Agents().eval()
        with torch.inference_mode():
            draft = writer.draft(self.case, sample=False)[0]
            with patch.object(donor, "observe", wraps=donor.observe) as observe:
                result, _ = episode(writer, self.case, self.config, editor_team=donor,
                                    transform=Scenario(self.case, "contradiction", "pulso").transform)
        self.assertEqual(observe.call_count, len(result["rounds"]))
        self.assertEqual(result["generated_text"], draft)
        self.assertNotEqual(result["draft_scores"]["external"]["unsupported_rate"], 0)
        self.assertEqual(result["draft_scores"]["external"], audit(self.case, result["draft"]))


if __name__ == "__main__":
    unittest.main()
