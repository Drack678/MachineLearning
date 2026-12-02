"""Readable transcripts of the agents interacting (material for the live demo / video).

For each TEST case it shows every round: the draft, the hidden type of each sentence, which
editors flagged it and what the evaluator decided. The same cases are replayed with the
trained writer and with the greedy "spammer" writer to show how the editors react.

Usage:  python -m src.demo [--preset full] [--seed 42] [--episodes 3]
Writes: reports/demo_transcript.md
"""

from __future__ import annotations

import argparse

import numpy as np

from src.agents.factory import load_team
from src.agents.heuristics import GreedyInfoWriter
from src.config import CHECKPOINTS_DIR, REPORTS_DIR, get_preset
from src.environment.bank import CandidateBank
from src.environment.editorial_env import EditorialEnv
from src.environment.rollout import run_episode
from src.experiments import make_experiment
from src.utils import set_seed

MARK = {"clean": "ok", "fluency": "FLUENCY DEFECT", "coherence": "OFF-TOPIC", "factuality": "DOSE ERROR"}


def render(trace: list[dict], title: str) -> list[str]:
    lines = [f"### {title}", ""]
    for r in trace:
        lines.append(f"**Round {r['round']}** ({r['specialty']}) -> evaluator: **{r['decision'].upper()}**")
        lines.append("")
        for s in r["sentences"]:
            flags = ", ".join(s["flags"]) if s["flags"] else "-"
            new = "*" if s["rewritten"] else " "
            lines.append(f"- {new} `[{MARK[s['hidden_kind']]}]` flags: {flags} | {s['text']}")
        lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=3)
    args = parser.parse_args()
    cfg = make_experiment("full", get_preset(args.preset))
    bank = CandidateBank.load("test")
    out = ["# Editorial room - demo transcripts (TEST cases)", "",
           "`*` = sentence (re)written in this round. Hidden types are shown for the reader only; "
           "no agent sees them.", ""]
    for writer_name in ("trained RL writer", "greedy 'spammer' writer (W1)"):
        env = EditorialEnv(bank, cfg.env, np.random.default_rng(7), use_deep=True)
        team = load_team(env, cfg.agent, CHECKPOINTS_DIR / "full" / f"seed_{args.seed}")
        writers = team.writers if writer_name.startswith("trained") else [GreedyInfoWriter(env)]
        set_seed(args.seed)
        out += [f"## {writer_name}", ""]
        for i in range(args.episodes):
            trace: list = []
            run_episode(env, writers, team.editors, team.evaluator, trace=trace)
            out += render(trace, f"Case {i + 1}")
    text = "\n".join(out)
    (REPORTS_DIR / "demo_transcript.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
