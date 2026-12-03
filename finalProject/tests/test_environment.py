import numpy as np

from src.agents.heuristics import ConstantEditor, RandomWriter, RuleEvaluator
from src.config import CLEAN, COHERENCE, FACTUALITY, FLUENCY
from src.environment.editorial_env import EVAL_FEATURES
from src.environment.rollout import run_episode, summarize


def test_reset_builds_full_candidate_sets_with_one_case_sentence(env):
    env.reset()
    d = env.drafts[0]
    assert d.candidates.shape == (env.L, env.K)
    for t in range(env.L):
        assert (d.kinds[t] == CLEAN).sum() >= 1
        assert set(d.kinds[t]) <= {CLEAN, FLUENCY, COHERENCE, FACTUALITY}


def test_hidden_labels_follow_the_source(env):
    env.reset()
    d = env.drafts[0]
    for t in range(env.L):
        for idx, kind in zip(d.candidates[t], d.kinds[t], strict=True):
            src = env.bank.source[idx]
            if kind == FLUENCY:
                assert src in ("lm", "typo")
            elif kind == FACTUALITY:
                assert src == "dose"
            elif kind == COHERENCE:
                assert src == "real" and env.bank.specialty[idx] != d.specialty
            else:
                assert src == "real" and env.bank.specialty[idx] == d.specialty


def test_observation_dimensions(env):
    env.reset()
    assert env.writer_obs(0, 0).shape == (env.writer_obs_dim,)
    env.place(0, 0, 0)
    for name in env.editor_names:
        assert env.editor_obs(name, [(0, 0)]).shape == (1, env.editor_obs_dim(name))
    for t in range(1, env.L):
        env.place(0, t, 0)
    assert env.evaluator_obs(0).shape == (len(EVAL_FEATURES),)


def test_editor_reward_sign(env):
    env.reset()
    for t in range(env.L):
        env.place(0, t, 0)
    items = env.review_items()
    kinds = env.item_kinds(items)
    r_flag = env.editor_rewards("factuality", items, np.ones(len(items), bool))
    r_pass = env.editor_rewards("factuality", items, np.zeros(len(items), bool))
    assert np.all(r_flag[kinds == FACTUALITY] > r_pass[kinds == FACTUALITY])
    assert np.all(r_flag[kinds != FACTUALITY] < r_pass[kinds != FACTUALITY])


def test_strict_editors_force_revisions_and_writer_penalties(env):
    strict = {e: ConstantEditor(e, True) for e in env.editor_names}
    st = run_episode(env, [RandomWriter(env)], strict, RuleEvaluator())
    d = st.drafts[0]
    assert d["rounds"] == env.R and not d["accepted"]  # every round fully flagged -> rejected
    assert d["writer_return"] < 0


def test_lenient_editors_accept_in_first_round(env):
    lenient = {e: ConstantEditor(e, False) for e in env.editor_names}
    eps = [run_episode(env, [RandomWriter(env)], lenient, RuleEvaluator()) for _ in range(20)]
    m = summarize(eps)
    assert m["accept_rate"] == 1.0 and m["mean_rounds"] == 1.0
    assert abs(m["clean_accept_rate"] + m["defect_leak_rate"] - 1.0) < 1e-9


def test_multi_writer_episode(bank):
    from src.config import EnvConfig
    from src.environment.editorial_env import EditorialEnv

    env = EditorialEnv(bank, EnvConfig(n_writers=3), np.random.default_rng(1))
    lenient = {e: ConstantEditor(e, False) for e in env.editor_names}
    st = run_episode(env, [RandomWriter(env) for _ in range(3)], lenient, RuleEvaluator())
    assert len(st.drafts) == 3
