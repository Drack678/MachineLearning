"""Compare systems on paired inputs or trace a single episode."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch

from .agents.models import Agents
from .compatibility import load_agents
from .environment.domain import FIELDS, VALUES, Case, audit, baseline, cases
from .environment.episode import episode
from .settings import ARCHIVES, DEFAULT_CONFIG, DEFAULT_OUTPUT, fingerprint, output_directory, read_config, setup, write_json


@torch.inference_mode()
def compare(agents, group, config):
    rows, traces = [], []
    for case in group:
        run, _ = episode(agents, case, config)
        reference = baseline(case)
        rows.append({
            "input": asdict(case), "w1_text": reference, "w1": audit(case, reference),
            "draft": run["draft_scores"]["external"],
            "edited": run["final_scores"]["external"],
            "draft_judge": run["draft_scores"]["judge"],
            "final_judge": run["final_scores"]["judge"], "final": run["final_text"],
        })
        traces.append(run)
    groups = ("w1", "draft", "edited", "draft_judge", "final_judge")
    means = {g: {k: mean(row[g][k] for row in rows) for k in rows[0][g]} for g in groups}
    return {"n": len(rows), "means": means, "cases": rows}, traces


def read_case(path):
    item = json.loads(path.read_text(encoding="utf-8-sig"))
    facts = item["facts"]
    if set(facts) != set(FIELDS) or any(facts[k] not in VALUES[k] for k in FIELDS):
        raise ValueError("Input is outside the synthetic schema. See the README for valid fields and values.")
    return Case(str(item["id"]), facts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run one untrained exploratory episode")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Configuration for the smoke test")
    parser.add_argument("--checkpoint", type=Path, help="CPU checkpoint to evaluate")
    parser.add_argument("--output", type=Path, help="Directory for results and traces")
    parser.add_argument("--case", type=Path, help="JSON file with id and facts for one episode")
    args = parser.parse_args()
    checkpoint = args.checkpoint or DEFAULT_OUTPUT / "best.pt"
    if args.checkpoint is None and not checkpoint.exists():
        checkpoint = ARCHIVES[0] / "best.pt"
    out = output_directory(args.output or (DEFAULT_OUTPUT if args.smoke else checkpoint.parent))
    if args.smoke:
        config = read_config(args.config)
        setup(config)
        model = Agents().eval()
    else:
        model, config, epoch = load_agents(checkpoint)
        setup(config)
    data = cases(config)
    if args.smoke or args.case:
        case = read_case(args.case) if args.case else data["train"][0]
        with torch.inference_mode():
            trace, _ = episode(model, case, config, sample=args.smoke)
        trace["seed"] = config["seed"]
        trace["mode"] = "untrained smoke test" if args.smoke else "checkpoint inference"
        name = "smoke.json" if args.smoke else "inference.json"
        write_json(out / name, trace)
        print(case.id, trace["stop_reason"], "->", out / name)
        return
    result, traces = compare(model, data["test"], config)
    result.update({"purpose": "technical test", "seed": config["seed"],
                   "checkpoint_sha256": fingerprint(checkpoint), "epoch": epoch})
    write_json(out / "test.json", result)
    # Select the first edited case, falling back to the first case.
    example = next((t for t in traces if t["draft"] != t["final_text"]), traces[0])
    write_json(out / "example.json", example)
    print(json.dumps(result["means"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
