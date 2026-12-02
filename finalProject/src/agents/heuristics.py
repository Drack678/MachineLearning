"""W1 baselines: hand-written and classical-ML agents that do not use RL.

They expose the same interface as the learning agents, so any mix of learned and heuristic
agents can be plugged into the same rollout (used for baselines, game-theory matchups and
the ``no_rl`` ablation). Thresholds / classifiers are fitted on the TRAIN bank only.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.config import CLEAN, EDITOR_CRITERIA, FLUENCY
from src.environment.editorial_env import EVAL_FEATURES, EditorialEnv


class _WriterBase:
    learning = False

    def __init__(self, env: EditorialEnv) -> None:
        self.K, self.F = env.K, env.cand_dim
        self.names = {n: i for i, n in enumerate(env.writer_feature_names())}

    def cands(self, obs: np.ndarray) -> np.ndarray:
        return obs[: self.K * self.F].reshape(self.K, self.F)

    def flagged(self, c: np.ndarray) -> np.ndarray:
        cols = [self.names[f"flagged_by_{e}"] for e in EDITOR_CRITERIA]
        return c[:, cols].sum(1)

    def observe(self, *args) -> None:  # heuristics do not learn
        return None

    def update(self) -> None:
        return None


class RandomWriter(_WriterBase):
    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        return int(np.random.randint(self.K))


class GreedyInfoWriter(_WriterBase):
    """Maximizes informativeness and ignores quality: the 'spammer' / adversarial writer."""

    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        c = self.cands(obs)
        return int(np.argmax(c[:, self.names["info"]]))


class FluentWriter(_WriterBase):
    """Picks the sentence the language model finds most natural (lowest NLL)."""

    def __init__(self, env: EditorialEnv) -> None:
        super().__init__(env)
        self.fluency_col = self.names[env.flu_names[0]]  # W2 LM NLL (deep) or n-gram NLL

    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        c = self.cands(obs)
        return int(np.argmin(c[:, self.fluency_col] + 10.0 * self.flagged(c)))


class RuleSafeWriter(_WriterBase):
    """Template-like rule writer: fluent, on-topic, plausible dose; then most informative.

    Thresholds are percentiles fitted on train candidates (see :func:`fit_rule_writer`).
    """

    def __init__(self, env: EditorialEnv, thresholds: dict[str, float]) -> None:
        super().__init__(env)
        self.th = thresholds

    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        c = self.cands(obs)
        n = self.names
        bad = ((c[:, n["oov_rate"]] > self.th["oov_rate"]).astype(float)
               + (c[:, n["spec_sim"]] < self.th["spec_sim"])
               + (c[:, n["dose_max_absz"]] > self.th["dose_max_absz"])
               + (c[:, n["dose_unit_unseen"]] > self.th["dose_unit_unseen"])
               + self.flagged(c))
        return int(np.argmax(-10.0 * bad + c[:, n["info"]]))


class ClassicalMLWriter(_WriterBase):
    """Logistic regression P(clean | candidate features) trained on the hidden audit labels.

    Privileged baseline: it sees ground truth the RL writer never receives (the RL writer only
    learns through editor flags), so it is an upper reference rather than a fair competitor.
    """

    def __init__(self, env: EditorialEnv, clf: LogisticRegression, cols: np.ndarray) -> None:
        super().__init__(env)
        self.clf, self.cols = clf, cols

    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        c = self.cands(obs)
        p = self.clf.predict_proba(c[:, self.cols])[:, 1]
        return int(np.argmax(p - self.flagged(c)))


# ---------------------------------------------------------------------------
# Editors
# ---------------------------------------------------------------------------
class _EditorBase:
    learning = False

    def __init__(self, criterion: str) -> None:
        self.criterion = criterion

    def store(self, *args) -> None:
        return None

    def update(self) -> None:
        return None


class ThresholdEditor(_EditorBase):
    """W1 statistical baseline: the single best feature of the editor's view and a threshold,
    both chosen to maximize F1 on TRAIN reviews."""

    def __init__(self, criterion: str, col: int, sign: float, threshold: float) -> None:
        super().__init__(criterion)
        self.col, self.sign, self.threshold = col, sign, threshold

    def act(self, obs: np.ndarray, explore: bool = False) -> tuple[np.ndarray, np.ndarray]:
        flags = self.sign * obs[:, self.col] > self.threshold
        return flags, flags.astype(np.float32)


class ConstantEditor(_EditorBase):
    """Lenient (never flags) or strict (always flags) editor, for the game-theory matrix."""

    def __init__(self, criterion: str, flag: bool) -> None:
        super().__init__(criterion)
        self.flag = flag

    def act(self, obs: np.ndarray, explore: bool = False) -> tuple[np.ndarray, np.ndarray]:
        flags = np.full(len(obs), self.flag)
        return flags, flags.astype(np.float32)


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------
class RuleEvaluator:
    """Accept a draft without flags; otherwise revise; in the last round reject if >25% flagged."""

    learning = False
    _any = EVAL_FEATURES.index("flag_frac_any")
    _last = EVAL_FEATURES.index("is_last_round")

    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        if obs[self._any] == 0:
            return 0
        if obs[self._last] > 0.5:
            return 0 if obs[self._any] <= 0.25 else 1
        return 1

    def observe(self, *args) -> None:
        return None

    def update(self) -> None:
        return None


class AcceptAllEvaluator(RuleEvaluator):
    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        return 0


# ---------------------------------------------------------------------------
# Fitting on the TRAIN bank
# ---------------------------------------------------------------------------
def collect_training_samples(env: EditorialEnv, n_episodes: int) -> dict[str, np.ndarray]:
    """Random-writer drafts on TRAIN: candidate features/labels and editor observations/labels."""
    writer = RandomWriter(env)
    cand_x, cand_y = [], []
    ed_x: dict[str, list] = {e: [] for e in EDITOR_CRITERIA}
    ed_y: dict[str, list] = {e: [] for e in EDITOR_CRITERIA}
    for _ in range(n_episodes):
        env.reset(n_writers=1)
        for t in range(env.L):
            obs = env.writer_obs(0, t)
            cand_x.append(writer.cands(obs))
            cand_y.append(env.candidate_kinds(0, t))
            env.place(0, t, writer.act(obs))
        items = env.review_items()
        kinds = env.item_kinds(items)
        for i, e in enumerate(EDITOR_CRITERIA):
            ed_x[e].append(env.editor_obs(e, items))
            ed_y[e].append(kinds == FLUENCY + i)
    out = {"cand_x": np.concatenate(cand_x), "cand_y": np.concatenate(cand_y)}
    for e in EDITOR_CRITERIA:
        out[f"{e}_x"] = np.concatenate(ed_x[e])
        out[f"{e}_y"] = np.concatenate(ed_y[e])
    return out


def fit_baselines(env: EditorialEnv, n_episodes: int = 1500, seed: int = 0) -> dict:
    """Fit every W1 baseline on TRAIN samples and return them ready to use."""
    data = collect_training_samples(env, n_episodes)
    names = {n: i for i, n in enumerate(env.writer_feature_names())}
    x, y = data["cand_x"], data["cand_y"]
    clean = y == CLEAN

    # Rule writer thresholds: percentiles of CLEAN candidates (keep 90-95% of good sentences).
    th = {
        "oov_rate": float(np.percentile(x[clean, names["oov_rate"]], 95)),
        "spec_sim": float(np.percentile(x[clean, names["spec_sim"]], 5)),
        "dose_max_absz": float(np.percentile(x[clean, names["dose_max_absz"]], 97)),
        "dose_unit_unseen": float(np.percentile(x[clean, names["dose_unit_unseen"]], 99)),
    }
    cols = np.array([i for n, i in names.items() if not n.startswith("flagged_by")])
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed).fit(x[:, cols], clean)

    editors = {e: best_single_feature_rule(data[f"{e}_x"], data[f"{e}_y"]) for e in EDITOR_CRITERIA}

    return {
        "writers": {
            "random": RandomWriter(env),
            "greedy_info": GreedyInfoWriter(env),
            "fluent_lm": FluentWriter(env),
            "rule_safe": RuleSafeWriter(env, th),
            "logreg_privileged": ClassicalMLWriter(env, clf, cols),
        },
        "editor_thresholds": editors,
        "rule_thresholds": th,
    }


def best_single_feature_rule(x: np.ndarray, y: np.ndarray, n_grid: int = 60) -> dict:
    """Search every column, both directions and a quantile grid for the best-F1 threshold."""
    best = {"col": 0, "sign": 1.0, "threshold": float("inf"), "train_f1": 0.0}
    qs = np.linspace(0.02, 0.98, n_grid)
    for col in range(x.shape[1]):
        for sign in (1.0, -1.0):
            s = sign * x[:, col]
            for g in np.unique(np.quantile(s, qs)):
                f1 = f1_score(y, s > g, zero_division=0)
                if f1 > best["train_f1"]:
                    best = {"col": col, "sign": sign, "threshold": float(g), "train_f1": float(f1)}
    return best


def make_threshold_editors(env: EditorialEnv, rules: dict) -> dict[str, ThresholdEditor]:
    return {e: ThresholdEditor(e, rules[e]["col"], rules[e]["sign"], rules[e]["threshold"])
            for e in env.editor_names}


def make_constant_editors(env: EditorialEnv, flag: bool) -> dict[str, ConstantEditor]:
    return {e: ConstantEditor(e, flag) for e in env.editor_names}
