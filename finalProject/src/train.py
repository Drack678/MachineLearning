"""Step 3 - Multi-agent training loop (writers, editors and evaluator learn simultaneously).

Schedule per run (one experiment x one seed):

1. **Editor warm-up** - editors learn on drafts of a random writer (W5 synthetic defects),
   like pre-training a discriminator before the adversarial game starts.
2. **Co-training** - every episode the writer(s) and the evaluator store transitions and do
   DQN updates; editors do a REINFORCE update every ``editor_update_every`` episodes on the
   writer's *current* outputs (GAN-style alternating updates). Exploration: epsilon-greedy
   for DQN agents, stochastic flags for editors.
3. **Validation** every ``val_every`` episodes with greedy policies on the VAL bank; the
   team with the best ``system_score`` is checkpointed.

Outputs: ``runs/<experiment>/seed_<s>/{history.csv, val.csv, run.json}`` and
``checkpoints/<experiment>/seed_<s>/*.pt`` (+ ``.meta.json``).

Usage:  python -m src.train --preset full --experiments full no_deep no_adversarial --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src.agents.factory import Team, build_team, save_team
from src.agents.heuristics import RandomWriter, RuleEvaluator
from src.config import CHECKPOINTS_DIR, RUNS_DIR, ExperimentConfig, ensure_dirs, get_preset, save_config, to_dict
from src.environment.bank import CandidateBank
from src.environment.editorial_env import EditorialEnv
from src.environment.rollout import run_episode, summarize
from src.experiments import EXPERIMENTS, make_experiment
from src.utils import LinearSchedule, get_device, log, set_seed, write_json


def evaluate_team(env: EditorialEnv, team: Team, n_episodes: int) -> dict[str, float]:
    """Greedy evaluation (no exploration, no learning)."""
    eps = [run_episode(env, team.writers, team.editors, team.evaluator) for _ in range(n_episodes)]
    return summarize(eps, env.editor_names)


def warmup_editors(env: EditorialEnv, team: Team, steps: int) -> None:
    writers = [RandomWriter(env) for _ in team.writers]
    rule = RuleEvaluator()
    for _ in range(steps):
        run_episode(env, writers, team.editors, rule, explore_editors=True, learn=True)
        for e in team.editors.values():
            e.update()


def train_run(cfg: ExperimentConfig, seed: int, banks: dict[str, CandidateBank], device) -> dict:
    run_dir = RUNS_DIR / cfg.name / f"seed_{seed}"
    ckpt_dir = CHECKPOINTS_DIR / cfg.name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = set_seed(seed)
    deep = cfg.agent.use_deep_features
    env = EditorialEnv(banks["train"], cfg.env, rng, use_deep=deep)
    val_env = EditorialEnv(banks["val"], cfg.env, np.random.default_rng(seed + 10_000), use_deep=deep)
    team = build_team(env, cfg.agent, device)
    tc = cfg.train
    t0 = time.time()

    warmup_editors(env, team, tc.warmup_editor_steps)
    if not tc.adversarial_editors:
        for e in team.editors.values():
            e.learning = False
    for w in team.writers:
        w.learning = tc.learn_writer
    team.evaluator.learning = tc.learn_evaluator
    if not tc.learn_editors:
        for e in team.editors.values():
            e.learning = False

    eps_schedule = LinearSchedule(tc.epsilon_start, tc.epsilon_end, int(tc.episodes * tc.epsilon_decay_frac))
    history, val_rows, window = [], [], []
    losses: dict[str, list[float]] = {"writer": [], "evaluator": [], "editors": []}
    best_score, best_episode = -np.inf, 0

    for ep in range(1, tc.episodes + 1):
        epsilon = eps_schedule(ep)
        window.append(run_episode(env, team.writers, team.editors, team.evaluator,
                                  epsilon=epsilon, explore_editors=True, learn=True))
        if ep >= tc.learning_starts:
            for w in team.writers:
                for _ in range(tc.writer_updates_per_episode):
                    if (loss := w.update()) is not None:
                        losses["writer"].append(loss)
            for _ in range(tc.evaluator_updates_per_episode):
                if (loss := team.evaluator.update()) is not None:
                    losses["evaluator"].append(loss)
        if ep % tc.editor_update_every == 0:
            for e in team.editors.values():
                if (loss := e.update()) is not None:
                    losses["editors"].append(loss)

        if ep % tc.log_every == 0:
            row = {"episode": ep, "epsilon": epsilon, **summarize(window, env.editor_names)}
            for k, v in losses.items():
                row[f"loss_{k}"] = float(np.mean(v)) if v else np.nan
            history.append(row)
            window, losses = [], {k: [] for k in losses}

        if ep % tc.val_every == 0 or ep == tc.episodes:
            val = evaluate_team(val_env, team, tc.val_episodes)
            val_rows.append({"episode": ep, **val})
            if val["system_score"] > best_score:
                best_score, best_episode = val["system_score"], ep
                save_team(team, ckpt_dir, {"experiment": cfg.name, "seed": seed, "episode": ep,
                                           "val_system_score": best_score})
            log(f"[{cfg.name} s{seed}] ep {ep}/{tc.episodes} eps={epsilon:.2f} "
                f"val score={val['system_score']:.3f} clean_acc={val['clean_accept_rate']:.3f} "
                f"leak={val['defect_leak_rate']:.3f} info={val['mean_info']:.3f}")

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    pd.DataFrame(val_rows).to_csv(run_dir / "val.csv", index=False)
    summary = {"experiment": cfg.name, "seed": seed, "best_val_system_score": best_score,
               "best_episode": best_episode, "minutes": round((time.time() - t0) / 60, 2),
               "config": to_dict(cfg)}
    write_json(run_dir / "run.json", summary)
    return summary


def load_banks(splits=("train", "val")) -> dict[str, CandidateBank]:
    return {s: CandidateBank.load(s) for s in splits}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", default="full")
    parser.add_argument("--experiments", nargs="+", default=["full"], choices=EXPERIMENTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--device", default="cpu", help="agents are tiny MLPs: CPU is usually fastest")
    args = parser.parse_args()
    base = get_preset(args.preset)
    ensure_dirs()
    device, label = get_device(args.device)
    banks = load_banks()
    log(f"device: {label} | train bank {banks['train'].n} candidates | val bank {banks['val'].n}")
    for name in args.experiments:
        cfg = make_experiment(name, base)
        save_config(cfg, RUNS_DIR / name / "config.json")
        for seed in args.seeds or cfg.train.seeds:
            s = train_run(cfg, seed, banks, device)
            log(f"[{name} s{seed}] best val score {s['best_val_system_score']:.3f} "
                f"@ep {s['best_episode']} ({s['minutes']} min)")


if __name__ == "__main__":
    main()
