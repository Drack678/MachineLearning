"""Small shared helpers: seeding, device, logging, JSON and read-only workshop imports."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from src.config import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.device import resolve_device, seed_everything  # noqa: E402


def set_seed(seed: int) -> np.random.Generator:
    """Seed Python, NumPy and PyTorch (via the shared W1-W6 helper) and return an RNG."""
    seed_everything(seed, deterministic=True)
    return np.random.default_rng(seed)


def get_device(preferred: str = "auto"):
    device, label = resolve_device(preferred)
    return device, label


def load_workshop_module(workshop: int, module: str) -> ModuleType:
    """Import ``Workshop_<n>/src/<module>.py`` without touching the frozen workshop folders.

    Every workshop names its package ``src``, which clashes with this project's ``src``;
    loading the file under a unique module name avoids the collision.
    """
    path = REPO_ROOT / f"Workshop_{workshop}" / "src" / f"{module}.py"
    if not path.exists():
        raise FileNotFoundError(f"Workshop module not found: {path}")
    name = f"w{workshop}_{module}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


class LinearSchedule:
    """Linear decay from ``start`` to ``end`` over ``duration`` steps (epsilon-greedy)."""

    def __init__(self, start: float, end: float, duration: int) -> None:
        self.start, self.end, self.duration = start, end, max(1, duration)

    def __call__(self, step: int) -> float:
        frac = min(1.0, step / self.duration)
        return self.start + frac * (self.end - self.start)
