"""Four-field synthetic reports and an audit of the visible text."""

import itertools
import random
import re
from dataclasses import dataclass
from statistics import mean


FIELDS = ("motivo", "temperatura", "pulso", "saturación")
FIELD_NAMES = dict(zip(FIELDS, ("reason", "temperature", "pulse", "saturation"), strict=True))
VALUES = {
    "motivo": ("control", "seguimiento", "ingreso", "observación"),
    "temperatura": tuple(f"{n // 10},{n % 10} °C" for n in range(362, 380)),
    "pulso": tuple(f"{n} lpm" for n in range(60, 96)),
    "saturación": tuple(f"{n} %" for n in range(94, 100)),
}
CRITERIA = ("fluency", "coherence", "factuality")


@dataclass
class Case:
    id: str
    facts: dict[str, str]


def cases(config):
    """Sample unique fact combinations before assigning the three splits."""
    universe = list(itertools.product(*VALUES.values()))
    sizes = config["split_sizes"]
    names = ("train", "validation", "test")
    if set(sizes) != set(names) or any(sizes[name] < 1 for name in names):
        raise ValueError("All three splits must exist and contain at least one case.")
    chosen = iter(random.Random(config["data_seed"]).sample(universe, sum(sizes.values())))
    return {
        name: [Case(f"{name}-{i:03}", dict(zip(FIELDS, next(chosen), strict=True)))
               for i in range(sizes[name])]
        for name in names
    }


def clause(field, value):
    return f"{field.capitalize()}: {value}."


def baseline(case):
    return "\n".join(clause(key, case.facts[key]) for key in FIELDS)


def lines(text):
    return [s.strip() for s in re.split(r"\n+|(?<=[.!?])\s+", text.strip()) if s.strip()]


def claim(line):
    body = " ".join(line.rstrip(".!?").split())
    key, separator, value = body.partition(":")
    if separator:
        return key.strip().lower(), value.strip()
    # Match whole clauses so trailing, unsupported assertions cannot disappear.
    for field, prefix in zip(FIELDS, ("Acude por ", "Tª de ", "FC de ", "SpO2 de "), strict=True):
        if body.casefold().startswith(prefix.casefold()):
            value = body[len(prefix):]
            if field == "temperatura":
                value = re.sub(r"^(\d{2})\.(\d) °C$", r"\1,\2 °C", value)
            return field, value
    return body.lower(), ""


def fluent(line):
    return line[:1].isupper() and line.endswith(".") and "  " not in line


def audit(case, text):
    sentences = lines(text)
    claims = [claim(line) for line in sentences]
    supported = [(k, v) for k, v in claims if case.facts.get(k) == v]
    indices = [FIELDS.index(k) for k, _ in claims if k in FIELDS]
    pairs = list(itertools.combinations(indices, 2))
    order = mean(i < j for i, j in pairs) if pairs else float(bool(indices))
    count = len(sentences)
    factuality = len(supported) / count if count else 0.0
    coverage = len(set(supported)) / len(case.facts)
    scores = {
        "fluency": mean(map(fluent, sentences)) if count else 0.0,
        "coherence": order,
        "factuality": factuality,
        "coverage": coverage,
        "unsupported_rate": (count - len(supported)) / count if count else 0.0,
        "exact_report": float(count == len(FIELDS) and coverage == 1),
    }
    scores["quality"] = mean(scores[k] for k in (*CRITERIA, "coverage"))
    return scores


def render_action(case, field, style):
    # The writer can copy a fact, use compact wording or select a fixed default.
    value = VALUES[field][0] if style == "default" else case.facts[field]
    if style == "compact":
        return f"{field}:  {value}"
    return clause(field, value)


@dataclass(frozen=True)
class Edit:
    role: str
    key: str = ""
    value: str = ""

    def apply(self, text):
        rows = lines(text)
        if self.role == "fluency":
            return "\n".join(
                s[:1].upper() + " ".join(s.split())[1:].rstrip(".!?") + "." for s in rows
            )
        if self.role == "coherence":
            order = {key: i for i, key in enumerate(FIELDS)}
            return "\n".join(sorted(rows, key=lambda s: order.get(claim(s)[0], len(order))))
        for i, row in enumerate(rows):
            k, v = claim(row)
            if k == self.key and v != self.value:
                rows[i] = clause(k, self.value)
                break
        else:
            if not any(claim(row)[0] == self.key for row in rows):
                rows.append(clause(self.key, self.value))
        return "\n".join(rows)


def candidate(role, case, text):
    if role != "factuality":
        return Edit(role)
    claims = [claim(s) for s in lines(text)]
    for k, v in claims:
        if k in case.facts and v != case.facts[k]:
            return Edit(role, k, case.facts[k])
    for k in FIELDS:
        if (k, case.facts[k]) not in claims:
            return Edit(role, k, case.facts[k])
    return None


def criterion_value(role, scores):
    if role == "factuality":
        return (scores[role] + scores["coverage"]) / 2
    return scores[role]
