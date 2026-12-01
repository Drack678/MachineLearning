"""Run the paired CPU study with a small technical profile or a full campaign."""

import argparse
import json
from dataclasses import asdict
from itertools import product
from statistics import mean, stdev

import torch

from .compatibility import load_agents
from .environment.challenge import SCENARIOS, build_suite, verify_suite
from .environment.domain import CRITERIA, audit, baseline, cases
from .environment.episode import episode
from .plot_history import plot
from .settings import DEFAULT_CONFIG, ROOT, fingerprint, read_config, setup, write_json
from .train import train


PROFILES = {name: ROOT / "configs" / f"phase2_{name}.json" for name in ("technical", "full")}
SYSTEMS = ("w1", "writer", "edited")


def reserved_suite(config):
    excluded = []
    for path in (DEFAULT_CONFIG, *PROFILES.values()):
        for group in cases(read_config(path)).values():
            excluded.extend(group)
    return build_suite(config, excluded)


def summarize(rows):
    result = {}
    for system in SYSTEMS:
        scores = {k: mean(row[system]["audit"][k] for row in rows) for k in rows[0][system]["audit"]}
        errors = {k: [row[system]["judge"][k] - row[system]["audit"][k] for row in rows]
                  for k in CRITERIA}
        result[system] = {
            "audit": scores, "judge_mae": {k: mean(map(abs, e)) for k, e in errors.items()},
            "judge_bias": {k: mean(e) for k, e in errors.items()},
        }
    result["rows"] = len(rows)
    result["changed_reports"] = sum(r["writer"]["text"] != r["edited"]["text"] for r in rows)
    return result


@torch.inference_mode()
def evaluate_pair(writer, editors, config, suite, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    example = None
    with (out / "cases.jsonl").open("w", encoding="utf-8") as log:
        for scenario in suite:
            case = scenario.case
            template = scenario.transform(baseline(case))
            trace, _ = episode(writer, case, config, editor_team=editors, transform=scenario.transform)
            w1_judge, _, _ = writer.judgement(writer.observe(case, template), sample=False)
            row = {"input": asdict(case), "scenario": scenario.kind, "field": scenario.field,
                   "original_writer_text": trace["generated_text"],
                   "w1": {"text": template, "audit": audit(case, template), "judge": w1_judge}}
            for system, stage, key in (("writer", "draft_scores", "draft"),
                                       ("edited", "final_scores", "final_text")):
                row[system] = {"text": trace[key], "audit": trace[stage]["external"],
                               "judge": trace[stage]["judge"]}
            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if example is None or (not example["changed"] and trace["draft"] != trace["final_text"]):
                example = {"scenario": scenario.kind, "changed": trace["draft"] != trace["final_text"],
                           "episode": trace}
    write_json(out / "example.json", example)
    return {"overall": summarize(rows),
            "scenarios": {s: summarize([r for r in rows if r["scenario"] == s]) for s in SCENARIOS}}


def effects(results, seeds):
    """Hold the writer fixed when swapping editor teams. Pool only across policy seeds."""
    def quality(writer, editors, stage):
        return results[f"{writer}__{editors}__{stage}"]["overall"]["edited"]["audit"]["quality"]

    per_seed = []
    for seed in seeds:
        on, off = (f"seed{seed}_{arm}" for arm in ("w5", "no_w5"))
        matched = quality(on, on, "best")
        control = quality(off, off, "best")
        per_seed.append({
            "seed": seed,
            "w5_trained_minus_initial": matched - quality(on, on, "initial"),
            "no_w5_trained_minus_initial": control - quality(off, off, "initial"),
            "w5_minus_no_w5": matched - control,
            "w5_writer_swapped_minus_home": quality(on, off, "best") - matched,
            "no_w5_writer_swapped_minus_home": quality(off, on, "best") - control,
            "w5_initial_editors_minus_trained_editors": quality(on, on, "best_writer_initial_editors") - matched,
            "w5_initial_writer_gain_from_trained_editors": (
                quality(on, on, "initial_writer_best_editors") - quality(on, on, "initial")
            ),
        })
    pooled = {}
    for key in per_seed[0]:
        if key != "seed":
            values = [row[key] for row in per_seed]
            pooled[key] = {"mean": mean(values), "seed_sd": stdev(values) if len(values) > 1 else None}
    return {"per_seed": per_seed, "across_seeds": pooled}


def run(profile, plan=False, evaluate_only=False):
    config = read_config(PROFILES[profile])
    seeds = config["seeds"]
    runs = 2 * len(seeds)
    out = ROOT / "artifacts" / f"phase2_{profile}"
    design = {"profile": profile, "policy_seeds": seeds, "training_runs": runs,
              "episodes_per_run": config["epochs"] * config["episodes_per_epoch"],
              "reserved_records": config["heldout_cases"], "scenarios": list(SCENARIOS),
              "initial_matched_pairs": runs, "trained_pairs_including_swaps": runs ** 2,
              "within_run_cross_stage_pairs": 2 * runs,
              "output": out.relative_to(ROOT).as_posix()}
    print(json.dumps(design, indent=2), flush=True)
    if plan:
        return
    setup(config)
    suite = reserved_suite(config)
    manifest = verify_suite(suite)
    write_json(out / "holdout.json", manifest)
    write_json(out / "design.json", design | {"configuration": config,
                                             "holdout_sha256": fingerprint(out / "holdout.json")})
    policies, checkpoints = {}, {}
    for seed in seeds:
        for arm, weight in (("w5", config["adversarial_weight"]), ("no_w5", 0.0)):
            name = f"seed{seed}_{arm}"
            directory = out / "models" / name
            run_config = config | {"seed": seed, "adversarial_weight": weight}
            if not evaluate_only:
                print(f"Training {name}", flush=True)
                train(run_config, directory, save_initial=True)
                plot(directory)
            policies[name], checkpoints[name] = {}, {}
            for stage in ("initial", "best"):
                path = directory / f"{stage}.pt"
                model, saved_config, epoch = load_agents(path)
                if saved_config != run_config:
                    raise ValueError(f"Checkpoint configuration differs from this profile: {path}")
                policies[name][stage] = model
                checkpoints[name][stage] = {"epoch": epoch, "sha256": fingerprint(path),
                                            "path": path.relative_to(out).as_posix()}
    results = {}
    pairs = [(writer, editor, "best", "best") for writer, editor in product(policies, repeat=2)]
    for name in policies:
        pairs.extend((name, name, w, e) for w, e in (
            ("initial", "initial"), ("best", "initial"), ("initial", "best")))
    for writer, editor, writer_stage, editor_stage in pairs:
        stages = writer_stage if writer_stage == editor_stage else f"{writer_stage}_writer_{editor_stage}_editors"
        key = f"{writer}__{editor}__{stages}"
        print(f"Evaluating {key}", flush=True)
        results[key] = evaluate_pair(policies[writer][writer_stage], policies[editor][editor_stage], config, suite,
                                     out / "pairs" / key)
    summary = {"design": design, "checkpoints": checkpoints, "pairs": results,
               "paired_quality_effects": effects(results, seeds)}
    write_json(out / "summary.json", summary)
    print(f"Saved {len(results)} policy comparisons to {out / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--plan", action="store_true", help="Print the design without running it")
    parser.add_argument("--evaluate-only", action="store_true", help="Reuse checkpoints from the same profile")
    args = parser.parse_args()
    run(args.profile, args.plan, args.evaluate_only)


if __name__ == "__main__":
    main()
