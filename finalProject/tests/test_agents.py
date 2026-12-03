import numpy as np
import torch

from src.agents.factory import build_team, load_team, save_team
from src.agents.learners import EditorAgent
from src.agents.networks import CandidateDuelingQNet
from src.analysis.game_theory import pareto_front, pure_nash
from src.config import AgentConfig
from src.environment.rollout import run_episode


def test_candidate_qnet_is_permutation_equivariant():
    torch.manual_seed(0)
    net = CandidateDuelingQNet(n_candidates=5, cand_dim=7, ctx_dim=3, hidden_dim=16).eval()
    cands = torch.randn(2, 5, 7)
    ctx = torch.randn(2, 3)
    perm = torch.tensor([3, 0, 4, 1, 2])
    q = net(torch.cat([cands.flatten(1), ctx], 1))
    q_perm = net(torch.cat([cands[:, perm].flatten(1), ctx], 1))
    assert torch.allclose(q[:, perm], q_perm, atol=1e-5)


def test_linear_variant_has_no_hidden_layers():
    net = CandidateDuelingQNet(5, 7, 3, hidden_dim=0)
    assert sum(isinstance(m, torch.nn.Linear) for m in net.modules()) == 2


def test_editor_reinforce_learns_a_separable_criterion():
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    np.random.seed(0)
    ed = EditorAgent("factuality", obs_dim=2, hidden_dim=16, lr=5e-3, entropy_coef=0.0, min_batch=64)
    for _ in range(300):
        x = rng.normal(size=(128, 2)).astype(np.float32)
        defect = x[:, 0] > 0.5
        flags, _ = ed.act(x, explore=True)
        r = np.where(flags, np.where(defect, 1.0, -0.5), np.where(defect, -1.0, 0.1)).astype(np.float32)
        ed.store(x, flags, r)
        ed.update()
    x = rng.normal(size=(2000, 2)).astype(np.float32)
    flags, _ = ed.act(x, explore=False)
    assert (flags == (x[:, 0] > 0.5)).mean() > 0.9


def test_team_trains_and_round_trips_checkpoints(env, tmp_path):
    cfg = AgentConfig(hidden_dim=16, writer_batch=8, eval_batch=8, editor_batch=8)
    team = build_team(env, cfg)
    for _ in range(10):
        run_episode(env, team.writers, team.editors, team.evaluator, epsilon=0.5,
                    explore_editors=True, learn=True)
    assert team.writers[0].update() is not None
    assert team.evaluator.update() is not None
    assert all(e.update() is not None for e in team.editors.values())
    save_team(team, tmp_path, {"test": True})
    loaded = load_team(env, cfg, tmp_path)
    env.reset()
    obs = env.writer_obs(0, 0)
    assert np.allclose(loaded.writers[0].q_values(obs), team.writers[0].q_values(obs), atol=1e-6)
    assert not loaded.writers[0].learning


def test_pure_nash_and_pareto_on_prisoners_dilemma():
    # actions: cooperate, defect
    row = np.array([[3, 0], [5, 1]], dtype=float)
    col = row.T.copy()
    assert pure_nash(row, col) == [(1, 1)]
    assert (1, 1) not in pareto_front(row, col) and (0, 0) in pareto_front(row, col)


def test_mixed_nash_matching_pennies_and_rock_paper_scissors():
    from src.analysis.game_theory import best_response_cycle, mixed_nash

    pennies = np.array([[1.0, -1.0], [-1.0, 1.0]])
    eq = mixed_nash(pennies, -pennies)
    assert len(eq) == 1 and np.allclose(eq[0]["row_mix"], 0.5) and np.allclose(eq[0]["col_mix"], 0.5)
    rps = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])
    eq = mixed_nash(rps, -rps)
    assert len(eq) == 1 and np.allclose(eq[0]["row_mix"], 1 / 3)
    assert len(best_response_cycle(rps, -rps)) == 6  # R -> P -> S cycle for both players
