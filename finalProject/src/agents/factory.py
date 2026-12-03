"""Build, save and load the full team of learning agents for one run."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.agents.learners import EditorAgent, EvaluatorAgent, WriterAgent
from src.config import AgentConfig
from src.environment.editorial_env import EVAL_FEATURES, EditorialEnv


@dataclass
class Team:
    writers: list[WriterAgent]
    editors: dict[str, EditorAgent]
    evaluator: EvaluatorAgent


def build_team(env: EditorialEnv, cfg: AgentConfig, device="cpu") -> Team:
    h = cfg.hidden_dim
    writers = [
        WriterAgent(env.K, env.cand_dim, env.ctx_dim, h, cfg.writer_lr, cfg.writer_gamma,
                    cfg.writer_tau, cfg.writer_batch, cfg.writer_buffer, device)
        for _ in range(env.cfg.n_writers)
    ]
    editors = {
        name: EditorAgent(name, env.editor_obs_dim(name), h, cfg.editor_lr, cfg.editor_entropy,
                          cfg.editor_batch, cfg.editor_epochs, device)
        for name in env.editor_names
    }
    evaluator = EvaluatorAgent(len(EVAL_FEATURES), h, cfg.eval_lr, cfg.eval_gamma, cfg.eval_tau,
                               cfg.eval_batch, cfg.eval_buffer, device)
    return Team(writers, editors, evaluator)


def save_team(team: Team, directory: Path, meta: dict) -> None:
    for i, w in enumerate(team.writers):
        w.save(directory / f"writer_{i}.pt", {**meta, "agent": "writer", "index": i})
    for name, e in team.editors.items():
        e.save(directory / f"editor_{name}.pt", {**meta, "agent": f"editor_{name}"})
    team.evaluator.save(directory / "evaluator.pt", {**meta, "agent": "evaluator"})


def load_team(env: EditorialEnv, cfg: AgentConfig, directory: Path, device="cpu") -> Team:
    team = build_team(env, cfg, device)
    for i, w in enumerate(team.writers):
        w.load(directory / f"writer_{i}.pt")
    for name, e in team.editors.items():
        e.load(directory / f"editor_{name}.pt")
    team.evaluator.load(directory / "evaluator.pt")
    for agent in [*team.writers, *team.editors.values(), team.evaluator]:
        agent.learning = False
    return team
