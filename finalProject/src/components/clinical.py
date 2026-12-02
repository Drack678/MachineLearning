"""Clinical domain knowledge (W6): text cleaning, dose parsing, dose plausibility and corruptions.

Everything here is deterministic given an RNG, so the candidate banks are reproducible.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Cleaning and sentence segmentation of MTSamples transcriptions
# ---------------------------------------------------------------------------
_SECTION_HEADER = re.compile(r"^[A-Z][A-Z0-9 /&()'-]{2,}:\s*")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def clean_transcription(text: str) -> str:
    """Undo the MTSamples export artefacts (``". ,HEADER: ,"``) while keeping clinical content."""
    s = str(text).replace("\r", " ").replace("\n", " ")
    s = re.sub(r":\s*,\s*", ": ", s)  # "DIAGNOSIS: , Morbid" -> "DIAGNOSIS: Morbid"
    s = re.sub(r"([.!?])\s*,\s*(?=[A-Z0-9])", r"\1\n", s)  # ". ,NEXT" -> sentence break
    s = re.sub(r",\s*(?=[A-Z][A-Z /&()'-]{2,}:)", "\n", s)  # ",HEADER:" -> section break
    s = re.sub(r"\s+,(?=[A-Za-z])", " ", s)  # stray " ,word" export commas
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def split_sentences(text: str, min_chars: int, max_chars: int) -> list[str]:
    """Split a cleaned transcription into sentences and drop section labels.

    Section labels (``"PROCEDURE:"``) are removed because they reveal the specialty
    trivially (W6 showed they leak the label) and are not prose.
    """
    out: list[str] = []
    for block in clean_transcription(text).split("\n"):
        for sent in _SENT_SPLIT.split(block):
            sent = _SECTION_HEADER.sub("", sent.strip()).strip(" ,;")
            if not (min_chars <= len(sent) <= max_chars):
                continue
            if len(sent.split()) < 4 or not re.search(r"[a-z]", sent):
                continue
            out.append(sent)
    return out


# ---------------------------------------------------------------------------
# Dose / measurement parsing
# ---------------------------------------------------------------------------
DOSE_PATTERN = re.compile(
    r"(?:(?P<prev>[A-Za-z][A-Za-z-]{1,})\s+)?(?P<num>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>mcg|mg|gm|g|mL|ml|cc|L|units?|IU|mEq|mmHg|bpm|kg|cm|mm|%)(?![A-Za-z])"
)
UNIT_NORMAL = {"ml": "ml", "mL": "ml", "cc": "ml", "gm": "g", "units": "unit", "IU": "unit"}
# Unit swaps that keep the sentence readable but change the magnitude (W6 dosage errors).
UNIT_SWAPS = {"mg": "mcg", "mcg": "mg", "ml": "L", "L": "mL", "cm": "mm", "mm": "cm", "g": "mg"}


@dataclass(frozen=True)
class DoseMention:
    prev: str
    value: float
    unit: str
    start: int
    end: int
    num_start: int
    num_end: int


def norm_unit(unit: str) -> str:
    return UNIT_NORMAL.get(unit, unit.lower() if unit not in ("L",) else "L")


def find_doses(text: str) -> list[DoseMention]:
    mentions = []
    for m in DOSE_PATTERN.finditer(text):
        try:
            value = float(m.group("num"))
        except ValueError:
            continue
        mentions.append(
            DoseMention(
                prev=(m.group("prev") or "").lower(),
                value=value,
                unit=norm_unit(m.group("unit")),
                start=m.start(),
                end=m.end(),
                num_start=m.start("num"),
                num_end=m.end("num"),
            )
        )
    return mentions


class DosePlausibility:
    """Statistical dose checker fitted on TRAIN sentences only.

    For every ``(previous word, unit)`` pair (e.g. ``("crestor", "mg")``) it stores the
    mean/std of ``log10(value)``; it backs off to unit-level statistics. A corrupted dose
    (x10, mg<->mcg) shows up as a large |z| or as a unit never seen with that word.
    """

    def __init__(self, min_pair: int = 3, min_unit: int = 5) -> None:
        self.min_pair, self.min_unit = min_pair, min_unit
        self.pair_stats: dict[tuple[str, str], tuple[float, float, int]] = {}
        self.unit_stats: dict[str, tuple[float, float, int]] = {}
        self.word_units: dict[str, set[str]] = defaultdict(set)

    @staticmethod
    def _stats(values: list[float]) -> tuple[float, float, int]:
        arr = np.log10(np.clip(np.asarray(values, dtype=np.float64), 1e-3, None))
        return float(arr.mean()), float(max(arr.std(), 0.15)), len(arr)

    def fit(self, sentences: list[str]) -> DosePlausibility:
        pairs: dict[tuple[str, str], list[float]] = defaultdict(list)
        units: dict[str, list[float]] = defaultdict(list)
        for s in sentences:
            for d in find_doses(s):
                units[d.unit].append(d.value)
                if d.prev:
                    pairs[(d.prev, d.unit)].append(d.value)
                    self.word_units[d.prev].add(d.unit)
        self.unit_stats = {u: self._stats(v) for u, v in units.items() if len(v) >= self.min_unit}
        self.pair_stats = {p: self._stats(v) for p, v in pairs.items() if len(v) >= self.min_pair}
        return self

    def features(self, text: str) -> dict[str, float]:
        """Return dose features for one sentence (all zeros if it has no dose)."""
        doses = find_doses(text)
        if not doses:
            return {"has_dose": 0.0, "n_dose": 0.0, "dose_max_absz": 0.0,
                    "dose_unit_unseen": 0.0, "dose_support": 0.0}
        max_z, unseen, support = 0.0, 0.0, 0.0
        for d in doses:
            stats = self.pair_stats.get((d.prev, d.unit)) or self.unit_stats.get(d.unit)
            if stats is not None:
                mu, sd, n = stats
                z = abs(math.log10(max(d.value, 1e-3)) - mu) / sd
                max_z = max(max_z, min(z, 8.0))
                support = max(support, math.log1p(n))
            else:
                max_z = max(max_z, 3.0)  # unknown unit: moderately suspicious
            if d.prev and d.prev in self.word_units and d.unit not in self.word_units[d.prev]:
                unseen = 1.0
        return {"has_dose": 1.0, "n_dose": float(min(len(doses), 4)), "dose_max_absz": max_z,
                "dose_unit_unseen": unseen, "dose_support": support}


# ---------------------------------------------------------------------------
# Corruptions (synthetic defects)
# ---------------------------------------------------------------------------
def _fmt(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def corrupt_dose(text: str, rng: np.random.Generator, subtle: bool = False) -> str | None:
    """Introduce one factual dosing/measurement error. Returns None if the sentence has no dose.

    Standard profile: x10, /10 or unit swap (mg<->mcg ...): the classic 10-fold medication
    errors. Subtle profile: x2 or /2, much harder to detect statistically.
    """
    doses = find_doses(text)
    if not doses:
        return None
    d = doses[int(rng.integers(len(doses)))]
    ops = ["x2", "half"] if subtle else ["x10", "div10", "unit"]
    op = ops[int(rng.integers(len(ops)))]
    if op == "unit" and d.unit in UNIT_SWAPS:
        unit_start = d.num_end + (len(text[d.num_end:d.end]) - len(text[d.num_end:d.end].lstrip()))
        return text[:unit_start] + UNIT_SWAPS[d.unit] + text[d.end:]
    factor = {"x10": 10.0, "div10": 0.1, "x2": 2.0, "half": 0.5}.get(op, 10.0)
    new_value = d.value * factor
    if new_value == d.value:
        new_value = d.value + 10.0
    return text[: d.num_start] + _fmt(new_value) + text[d.num_end :]


def typo_noise(text: str, rng: np.random.Generator, rate: float) -> str:
    """Character-level noise on letters (swap, drop, duplicate, replace): a fluency defect."""
    chars = list(text)
    out: list[str] = []
    i = 0
    letters = "abcdefghijklmnopqrstuvwxyz"
    changed = False
    while i < len(chars):
        c = chars[i]
        if c.isalpha() and rng.random() < rate:
            op = int(rng.integers(4))
            changed = True
            if op == 0 and i + 1 < len(chars):
                out.extend([chars[i + 1], c])
                i += 2
                continue
            if op == 1:
                i += 1
                continue
            if op == 2:
                out.extend([c, c])
            else:
                out.append(letters[int(rng.integers(26))])
            i += 1
            continue
        out.append(c)
        i += 1
    if not changed and len(chars) > 3:  # guarantee at least one error
        j = int(rng.integers(1, len(chars) - 1))
        out = chars[:j] + chars[j + 1 :]
    return "".join(out)


# ---------------------------------------------------------------------------
# Writer's intrinsic utility
# ---------------------------------------------------------------------------
_WORD = re.compile(r"[A-Za-z]{7,}")


def informativeness(text: str) -> float:
    """Proxy for clinical content density in [0, 1]: long (technical) words, measurements, length.

    It is the writer's *intrinsic* reward. Defective candidates tend to score high on it
    (generated text is long and wordy, corrupted doses keep their numbers), which creates
    the tension the editors must police.
    """
    n_terms = len(_WORD.findall(text))
    has_dose = 1.0 if DOSE_PATTERN.search(text) else 0.0
    return float(0.4 * min(1.0, n_terms / 8.0) + 0.3 * has_dose + 0.3 * min(1.0, len(text) / 110.0))


def surface_features(text: str) -> dict[str, float]:
    n = max(1, len(text))
    return {
        "len_norm": len(text) / 124.0,
        "digit_ratio": sum(c.isdigit() for c in text) / n,
        "upper_ratio": sum(c.isupper() for c in text) / n,
        "punct_ratio": sum((not c.isalnum()) and c != " " for c in text) / n,
    }
