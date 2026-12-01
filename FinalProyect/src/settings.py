import hashlib
import json
import random
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config.json"
ARCHIVES = (ROOT / "artifacts" / "technical", ROOT / "artifacts" / "no_adv")
DEFAULT_OUTPUT = ROOT / "artifacts" / "reproduction"


def output_directory(path):
    path = Path(path).resolve()
    for archive in ARCHIVES:
        if path.is_relative_to(archive):
            target = DEFAULT_OUTPUT / archive.name / path.relative_to(archive)
            print(f"Writing to {target} to preserve the first-run archive.")
            return target
    return path


def read_config(path=DEFAULT_CONFIG):
    defaults = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    return defaults | json.loads(Path(path).read_text(encoding="utf-8"))


def setup(config):
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
