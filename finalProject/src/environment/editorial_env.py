"""The editorial room: a multi-agent environment for iterative clinical report writing.

One episode = every writer drafts one short clinical report (``report_len`` sentences) for
its own case (a held-out MTSamples document). Each round:

1. **Writer** fills every slot that needs work by choosing one of ``n_candidates``
   sentences (real sentences of the case and of the same specialty, plus hidden defects:
   LM-generated / misspelled text, sentences from another specialty, wrong doses).
2. **Editors** (fluency, coherence, factuality) review every newly written sentence and
   flag or pass it.
3. **Evaluator** reads the editors' reports and accepts the draft or sends it back for
   revision (in the last round: accepts or rejects it).

Rewards
-------
* writer   : informativeness(sentence) - flag_penalty * #flags - revision cost
             + accept bonus (or - bonus if the draft is rejected). It never sees the
             ground truth: it only learns what the editors punish.
* editor e : +tp / fp / fn / tn on *its own* criterion (ground truth = audit labels).
* evaluator: +1 for a clean accepted draft, a defect-weighted penalty for an accepted
             defective one, small cost per revision, reject outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.config import (
    CLEAN,
    COHERENCE,
    EDITOR_CRITERIA,
    FACTUALITY,
    FLUENCY,
    SEEN_SPECIALTIES,
    EnvConfig,
)
from src.environment.bank import CLASSICAL_FLUENCY, DEEP_FLUENCY, HAND_FEATURES, CandidateBank

PROFILES = {
    "standard": {"fluency": ("lm", "typo"), "factuality": ("dose",)},
    "subtle": {"fluency": ("lm", "typo_subtle"), "factuality": ("dose_subtle",)},
}
_H = {name: i for i, name in enumerate(HAND_FEATURES)}
EVAL_FEATURES: tuple[str, ...] = (
    "flag_frac_fluency", "flag_frac_coherence", "flag_frac_factuality", "flag_frac_any",
    "maxp_fluency", "maxp_coherence", "maxp_factuality",
    "round_frac", "is_last_round", "changed_frac",
    "mean_info", "mean_sim_case", "mean_fluency_score", "min_sim_case",
)


@dataclass
class Draft:
    case_doc: int
    specialty: str
    candidates: np.ndarray            # [L, K] bank indices
    kinds: np.ndarray                 # [L, K] hidden defect type
    centroids: list[np.ndarray]       # case representation per similarity space (unit vectors)
    spec_centroid: np.ndarray         # case specialty-probability profile (unit vector)
    chosen: np.ndarray                # [L] candidate position (-1 = empty)
    flags: np.ndarray                 # [L, E] current flags on the chosen sentence
    flag_probs: np.ndarray            # [L, E]
    flag_history: np.ndarray          # [L, K, E] candidate was flagged before
    changed: np.ndarray               # [L] slot rewritten this round
    open: bool = True
    accepted: bool = False
    rejected: bool = False
    rounds: int = 0
    writer_return: float = 0.0
    picks: list = field(default_factory=list)


class EditorialEnv:
    def __init__(
        self,
        bank: CandidateBank,
        cfg: EnvConfig,
        rng: np.random.Generator,
        use_deep: bool = True,
        profile: str = "standard",
        case_specialties: tuple[str, ...] | None = None,
        info_bias: float = 2.0,
    ) -> None:
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r}")
        self.bank, self.cfg, self.rng = bank, cfg, rng
        self.profile = PROFILES[profile]
        self.info_bias = info_bias
        self.L, self.K, self.R = cfg.report_len, cfg.n_candidates, cfg.max_rounds
        self.editor_names = tuple(cfg.editors)
        self.E = len(EDITOR_CRITERIA)  # flags always use the 3-slot layout (absent = 0)
        # Perception. Full system: W4 latent + W2 fluency profile on top of the W1 classical
        # features. no_deep ablation: W1 classical features only.
        self.use_deep = use_deep
        self.rep = bank.std_blocks["rep_deep" if use_deep else "rep_classical"]
        self.spaces = ("deep", "classical") if use_deep else ("classical",)
        self.units = [bank.unit_rep[f"rep_{s}"] for s in self.spaces]
        if use_deep:
            self.flu = np.concatenate([bank.std_blocks["flu_deep"], bank.std_blocks["flu_classical"]], 1)
            self.flu_names = DEEP_FLUENCY + CLASSICAL_FLUENCY
        else:
            self.flu = bank.std_blocks["flu_classical"]
            self.flu_names = CLASSICAL_FLUENCY
        self.spec_prob = bank.std_blocks["spec_prob"]
        self.spec_unit = bank.unit_rep["spec_prob"]
        self.hand = bank.std_blocks["hand"]
        self.cases = bank.eligible_cases(self.L, case_specialties)
        if len(self.cases) == 0:
            raise ValueError(f"no eligible case documents in bank {bank.split}")
        self.real_specs = tuple(s for s in bank.specialties if len(bank.pool(s, "real")))
        self._weights: dict[tuple[str, str], np.ndarray] = {}
        self.drafts: list[Draft] = []
        self.round = 0

    # ------------------------------------------------------------------ dims
    @property
    def sim_names(self) -> list[str]:
        names = [f"sim_{kind}_{s}" for s in self.spaces for kind in ("case", "prev")]
        return names + ["spec_sim"]

    @property
    def cand_dim(self) -> int:
        return self.rep.shape[1] + self.flu.shape[1] + self.hand.shape[1] + len(self.sim_names) + self.E

    @property
    def ctx_dim(self) -> int:
        return len(SEEN_SPECIALTIES) + 1 + 3

    @property
    def writer_obs_dim(self) -> int:
        return self.K * self.cand_dim + self.ctx_dim

    def writer_feature_names(self) -> list[str]:
        return ([f"rep_{i}" for i in range(self.rep.shape[1])]
                + list(self.flu_names)
                + list(HAND_FEATURES) + self.sim_names
                + [f"flagged_by_{c}" for c in EDITOR_CRITERIA])

    def editor_obs_dim(self, name: str) -> int:
        sims = np.zeros((1, len(self.sim_names)), dtype=np.float32)
        return self._editor_features(name, np.zeros(1, dtype=int), sims, ["Surgery"]).shape[1]

    # ------------------------------------------------------------------ episode
    def reset(self, n_writers: int | None = None) -> None:
        self.round = 1
        n = n_writers or self.cfg.n_writers
        self.drafts = [self._new_draft() for _ in range(n)]

    def _new_draft(self) -> Draft:
        doc = int(self.rng.choice(self.cases))
        sents = self.bank.by_doc[doc]
        spec = self.bank.specialty[sents[0]]
        pos = np.unique(np.linspace(0, len(sents) - 1, self.L).round().astype(int))
        while len(pos) < self.L:  # pragma: no cover - eligible_cases guarantees enough sentences
            pos = np.unique(np.append(pos, self.rng.integers(len(sents))))
        used = set(sents[pos].tolist())
        rest = np.array([i for i in sents if i not in used])
        centroids = [self._unit_mean(u[rest]) for u in self.units]
        spec_centroid = self._unit_mean(self.spec_unit[rest])
        cands = np.zeros((self.L, self.K), dtype=int)
        kinds = np.zeros((self.L, self.K), dtype=int)
        for t in range(self.L):
            cands[t], kinds[t] = self._candidate_set(int(sents[pos[t]]), spec, doc)
        return Draft(
            case_doc=doc, specialty=spec, candidates=cands, kinds=kinds, centroids=centroids,
            spec_centroid=spec_centroid,
            chosen=np.full(self.L, -1), flags=np.zeros((self.L, self.E)),
            flag_probs=np.zeros((self.L, self.E)), flag_history=np.zeros((self.L, self.K, self.E)),
            changed=np.zeros(self.L, dtype=bool),
        )

    @staticmethod
    def _unit_mean(x: np.ndarray) -> np.ndarray:
        m = x.mean(0)
        return m / (np.linalg.norm(m) + 1e-8)

    def _sample(self, spec: str, source: str, biased: bool, exclude_doc: int | None = None) -> int | None:
        pool = self.bank.pool(spec, source)
        if exclude_doc is not None and len(pool):
            pool = pool[self.bank.doc[pool] != exclude_doc]
        if len(pool) == 0:
            return None
        if not biased:
            return int(self.rng.choice(pool))
        key = (spec, source)
        if key not in self._weights or exclude_doc is not None:
            w = np.exp(self.info_bias * self.bank.info[pool])
            w = w / w.sum()
            if exclude_doc is None:
                self._weights[key] = w
        else:
            w = self._weights[key]
        return int(self.rng.choice(pool, p=w))

    def _candidate_set(self, case_sentence: int, spec: str, doc: int) -> tuple[np.ndarray, np.ndarray]:
        items: list[tuple[int, int]] = [(case_sentence, CLEAN)]
        p_flu, p_coh, p_fact = self.cfg.defect_prob
        if self.rng.random() < p_flu:
            srcs = self.profile["fluency"]
            idx = self._sample(spec, srcs[int(self.rng.integers(len(srcs)))], biased=True)
            if idx is not None:
                items.append((idx, FLUENCY))
        if self.rng.random() < p_coh:
            others = [s for s in self.real_specs if s != spec]
            idx = self._sample(others[int(self.rng.integers(len(others)))], "real", biased=True)
            if idx is not None:
                items.append((idx, COHERENCE))
        if self.rng.random() < p_fact:
            idx = self._sample(spec, self.profile["factuality"][0], biased=True)
            if idx is not None:
                items.append((idx, FACTUALITY))
        while len(items) < self.K:
            idx = self._sample(spec, "real", biased=False, exclude_doc=doc)
            if idx is None:  # tiny banks: fall back to other clean sentences of the case itself
                idx = int(self.rng.choice(self.bank.by_doc[doc]))
            items.append((idx, CLEAN))
        order = self.rng.permutation(len(items))
        cands = np.array([items[i][0] for i in order])
        kinds = np.array([items[i][1] for i in order])
        return cands, kinds

    # ------------------------------------------------------------------ writer
    def slots_to_write(self, w: int) -> list[int]:
        d = self.drafts[w]
        if not d.open:
            return []
        if self.round == 1:
            return list(range(self.L))
        return [t for t in range(self.L) if d.flags[t].any()]

    def _sims(self, d: Draft, slot: int, idx: np.ndarray) -> np.ndarray:
        """[N, n_sims]: similarity to the case and to the previous sentence in every
        representation space, plus similarity of specialty profiles (works for unseen
        specialties too, because it compares to the case rather than to a fixed label)."""
        prev = d.candidates[slot - 1, d.chosen[slot - 1]] if slot > 0 and d.chosen[slot - 1] >= 0 else None
        cols = []
        for u, c in zip(self.units, d.centroids, strict=True):
            cols.append(u[idx] @ c)
            cols.append(u[idx] @ u[prev] if prev is not None else np.zeros(len(idx)))
        cols.append(self.spec_unit[idx] @ d.spec_centroid)
        return np.stack(cols, 1).astype(np.float32)

    def writer_obs(self, w: int, slot: int) -> np.ndarray:
        d = self.drafts[w]
        idx = d.candidates[slot]
        cand = np.concatenate([
            self.rep[idx], self.flu[idx], self.hand[idx], self._sims(d, slot, idx), d.flag_history[slot],
        ], axis=1)
        return np.concatenate([cand.ravel(), self._context(d, slot)]).astype(np.float32)

    def _context(self, d: Draft, slot: int) -> np.ndarray:
        spec = np.zeros(len(SEEN_SPECIALTIES) + 1, dtype=np.float32)
        spec[SEEN_SPECIALTIES.index(d.specialty) if d.specialty in SEEN_SPECIALTIES else -1] = 1.0
        extra = [slot / max(1, self.L - 1), (self.round - 1) / max(1, self.R - 1), float(self.round > 1)]
        return np.concatenate([spec, np.asarray(extra, dtype=np.float32)])

    def place(self, w: int, slot: int, action: int) -> None:
        d = self.drafts[w]
        d.chosen[slot] = int(action)
        d.changed[slot] = True
        d.flags[slot] = 0.0
        d.flag_probs[slot] = 0.0
        d.picks.append((self.round, slot, int(action), int(d.kinds[slot, action])))

    def candidate_kinds(self, w: int, slot: int) -> np.ndarray:
        """Ground-truth kinds of a slot's candidates (used only by supervised baselines)."""
        return self.drafts[w].kinds[slot].copy()

    # ------------------------------------------------------------------ editors
    def review_items(self) -> list[tuple[int, int]]:
        return [(w, t) for w, d in enumerate(self.drafts) if d.open for t in range(self.L) if d.changed[t]]

    def _editor_features(self, name: str, idx: np.ndarray, sims: np.ndarray, specs: list[str]) -> np.ndarray:
        """Each editor has its own *view* of a sentence (different perception channels)."""
        h = self.hand[idx]
        if name == "fluency":
            cols = [_H["len_norm"], _H["digit_ratio"], _H["upper_ratio"], _H["punct_ratio"]]
            return np.concatenate([self.flu[idx], h[:, cols]], 1)
        if name == "coherence":
            onehot = np.zeros((len(idx), len(SEEN_SPECIALTIES) + 1), dtype=np.float32)
            for i, s in enumerate(specs):
                onehot[i, SEEN_SPECIALTIES.index(s) if s in SEEN_SPECIALTIES else -1] = 1.0
            return np.concatenate([self.rep[idx], sims, self.spec_prob[idx], onehot], 1)
        if name == "factuality":
            cols = [_H[k] for k in ("has_dose", "n_dose", "dose_max_absz", "dose_unit_unseen",
                                    "dose_support", "digit_ratio")]
            return np.concatenate([h[:, cols], self.flu[idx][:, :1]], 1)
        raise ValueError(f"unknown editor {name!r}")

    def editor_obs(self, name: str, items: list[tuple[int, int]]) -> np.ndarray:
        idx, sims, specs = [], [], []
        for w, t in items:
            d = self.drafts[w]
            i = d.candidates[t, d.chosen[t]]
            idx.append(i)
            sims.append(self._sims(d, t, np.array([i]))[0])
            specs.append(d.specialty)
        return self._editor_features(name, np.array(idx, dtype=int), np.array(sims), specs).astype(np.float32)

    def item_kinds(self, items: list[tuple[int, int]]) -> np.ndarray:
        return np.array([self.drafts[w].kinds[t, self.drafts[w].chosen[t]] for w, t in items], dtype=int)

    def editor_rewards(self, name: str, items: list[tuple[int, int]], flags: np.ndarray) -> np.ndarray:
        target = EDITOR_CRITERIA.index(name) + 1  # FLUENCY / COHERENCE / FACTUALITY
        is_defect = self.item_kinds(items) == target
        c = self.cfg
        fn = c.editor_fn[target - 1]
        return np.where(flags, np.where(is_defect, c.editor_tp, c.editor_fp),
                        np.where(is_defect, fn, c.editor_tn)).astype(np.float32)

    def set_flags(self, name: str, items: list[tuple[int, int]], flags: np.ndarray, probs: np.ndarray) -> None:
        e = EDITOR_CRITERIA.index(name)
        for (w, t), f, p in zip(items, flags, probs, strict=True):
            d = self.drafts[w]
            d.flags[t, e] = float(f)
            d.flag_probs[t, e] = float(p)
            if f:
                d.flag_history[t, d.chosen[t], e] = 1.0

    def writer_pick_reward(self, w: int, slot: int, action: int) -> float:
        d = self.drafts[w]
        info = float(self.bank.info[d.candidates[slot, action]])
        r = info - self.cfg.flag_penalty * float(d.flags[slot].sum())
        if self.round > 1:
            r -= self.cfg.revision_cost
        return r

    # ------------------------------------------------------------------ evaluator
    def evaluator_obs(self, w: int) -> np.ndarray:
        d = self.drafts[w]
        idx = d.candidates[np.arange(self.L), d.chosen]
        sims = self.spec_unit[idx] @ d.spec_centroid
        flag_frac = d.flags.mean(0)
        feats = [
            *flag_frac, float(d.flags.any(1).mean()), *d.flag_probs.max(0),
            (self.round - 1) / max(1, self.R - 1), float(self.round == self.R), float(d.changed.mean()),
            float(self.bank.info[idx].mean()), float(sims.mean()), float(self.flu[idx, 0].mean()),
            float(sims.min()),
        ]
        return np.asarray(feats, dtype=np.float32)

    def defects(self, w: int) -> np.ndarray:
        """Number of sentences of each defect type in the current draft: [fluency, coherence, factuality]."""
        d = self.drafts[w]
        k = d.kinds[np.arange(self.L), d.chosen]
        return np.array([(k == FLUENCY).sum(), (k == COHERENCE).sum(), (k == FACTUALITY).sum()])

    def evaluator_step(self, w: int, action: int) -> tuple[float, bool]:
        """action 0 = accept; 1 = revise (or reject in the last round). Returns (reward, done)."""
        d = self.drafts[w]
        c = self.cfg
        d.rounds = self.round
        n_def = self.defects(w)
        clean = n_def.sum() == 0
        if action == 0:
            d.open, d.accepted = False, True
            if clean:
                return c.eval_clean_accept, True
            return -float(np.dot(c.eval_defect_penalty, n_def)), True
        if self.round >= self.R:
            d.open, d.rejected = False, True
            return (c.eval_reject_clean if clean else c.eval_reject_defective), True
        return -c.eval_revise_cost, False

    def next_round(self) -> None:
        self.round += 1
        for d in self.drafts:
            d.changed[:] = False

    @property
    def any_open(self) -> bool:
        return any(d.open for d in self.drafts)
