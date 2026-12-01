"""Replay both first-run checkpoints and compare every paired case and score."""

import argparse
import json
from pathlib import Path

from .compatibility import english_keys, load_agents
from .environment.domain import cases
from .evaluate import compare
from .settings import ARCHIVES, ROOT, fingerprint, output_directory, setup, write_json


def verify(directory):
    saved = english_keys(json.loads((directory / "test.json").read_text(encoding="utf-8")))
    path = directory / "best.pt"
    digest = fingerprint(path)
    if digest != saved["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint fingerprint differs for {directory.name}")
    agents, config, epoch = load_agents(path)
    setup(config)
    replay, _ = compare(agents, cases(config)["test"], config)
    for key in ("n", "cases", "means"):
        if replay[key] != saved[key]:
            raise ValueError(f"Historical {key} differ for {directory.name}")
    return {"checkpoint_sha256": digest, "epoch": epoch, "case_count": replay["n"],
            "exact_match": True, "means": replay["means"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "phase2_technical")
    args = parser.parse_args()
    result = {d.name: verify(d) for d in ARCHIVES}
    write_json(output_directory(args.output) / "archive_replay.json", result)
    print("Both archived checkpoints reproduced every case, text and score.")


if __name__ == "__main__":
    main()
