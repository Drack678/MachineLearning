"""Paired interventions on synthetic reports with independently specified audit targets."""

import itertools
import random
from dataclasses import asdict, dataclass

from .domain import FIELDS, VALUES, Case, audit, baseline, claim, clause, lines


SCENARIOS = ("clean", "omission", "contradiction", "paraphrase")
# Expected factuality, coverage, unsupported rate and exactness for template probes.
EXPECTED = {
    "clean": (1., 1., 0., 1.),
    "omission": (1., 0.75, 0., 0.),
    "contradiction": (0.75, 0.75, 0.25, 0.),
    "paraphrase": (1., 1., 0., 1.),
}


@dataclass(frozen=True)
class Scenario:
    case: Case
    kind: str
    field: str

    def transform(self, text):
        if self.kind == "clean":
            return text
        rows = lines(text)
        if self.kind == "paraphrase":
            prefixes = dict(zip(FIELDS, ("Acude por ", "Tª de ", "FC de ", "SpO2 de "), strict=True))
            result = []
            for row in rows:
                key, value = claim(row)
                if key in prefixes:
                    if key == "temperatura":
                        value = value.replace(",", ".")
                    row = prefixes[key] + value + "."
                result.append(row)
            return "\n".join(result)
        if self.kind == "omission":
            return "\n".join(row for row in rows if claim(row)[0] != self.field)
        if self.kind != "contradiction":
            raise ValueError(f"Unknown scenario {self.kind}")
        options = VALUES[self.field]
        wrong = options[(options.index(self.case.facts[self.field]) + 1) % len(options)]
        replacement = clause(self.field, wrong)
        for index, row in enumerate(rows):
            if claim(row)[0] == self.field:
                rows[index] = replacement
                break
        else:
            rows.append(replacement)
        return "\n".join(rows)


def build_suite(config, excluded):
    """Reserve unseen fact combinations by content, independently of policy seeds."""
    seen = {tuple(c.facts[k] for k in FIELDS) for c in excluded}
    pool = [facts for facts in itertools.product(*VALUES.values()) if facts not in seen]
    random.Random(config["heldout_seed"]).shuffle(pool)
    start, count = config["heldout_offset"], config["heldout_cases"]
    if start < 0 or count <= 0 or start + count > len(pool):
        raise ValueError("Requested holdout is outside the eligible population")
    result = []
    for i in range(start, start + count):
        case = Case(f"reserved-{i:04}", dict(zip(FIELDS, pool[i], strict=True)))
        result.extend(Scenario(case, kind, FIELDS[i % len(FIELDS)]) for kind in SCENARIOS)
    return result


def verify_suite(suite):
    manifest = []
    for item in suite:
        text = item.transform(baseline(item.case))
        scores = audit(item.case, text)
        expected = dict(zip(("factuality", "coverage", "unsupported_rate", "exact_report"),
                            EXPECTED[item.kind], strict=True))
        expected.update(fluency=1., coherence=1.)
        if any(scores[k] != value for k, value in expected.items()):
            raise ValueError(f"Audit failed for {item.case.id}/{item.kind}: {scores}")
        manifest.append({"input": asdict(item.case), "scenario": item.kind, "field": item.field,
                         "probe_text": text, "expected": expected, "audit": scores})
    return manifest
