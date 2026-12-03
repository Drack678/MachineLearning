"""Fixtures: a small synthetic candidate bank, so tests need no data download or pretraining."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.config import SEEN_SPECIALTIES, EnvConfig  # noqa: E402
from src.environment.bank import CandidateBank, fit_normalization  # noqa: E402
from src.environment.editorial_env import EditorialEnv  # noqa: E402


def _synthetic_bank(seed: int = 0) -> CandidateBank:
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(30):
        spec = SEEN_SPECIALTIES[d % len(SEEN_SPECIALTIES)]
        for p in range(10):
            rows.append({"text": f"doc {d} sentence {p} about {spec}.", "source": "real",
                         "doc_id": d, "specialty": spec, "position": p, "origin": len(rows)})
    n_real = len(rows)
    for src in ("lm", "typo", "dose"):
        for i in range(60):
            o = rows[int(rng.integers(n_real))]
            rows.append({"text": f"{src} variant {i}", "source": src, "doc_id": o["doc_id"],
                         "specialty": o["specialty"], "position": -1, "origin": 0})
    entries = pd.DataFrame(rows)
    n = len(entries)
    blocks = {
        "rep_deep": rng.normal(size=(n, 8)).astype(np.float32),
        "rep_classical": rng.normal(size=(n, 8)).astype(np.float32),
        "flu_deep": rng.normal(size=(n, 6)).astype(np.float32),
        "flu_classical": rng.normal(size=(n, 2)).astype(np.float32),
        "hand": rng.uniform(size=(n, 10)).astype(np.float32),
        "spec_prob": rng.dirichlet(np.ones(5), size=n).astype(np.float32),
    }
    return CandidateBank("train", entries, blocks, fit_normalization(blocks))


@pytest.fixture()
def bank() -> CandidateBank:
    return _synthetic_bank()


@pytest.fixture()
def env(bank) -> EditorialEnv:
    return EditorialEnv(bank, EnvConfig(), np.random.default_rng(0))
