"""Agent-environment interaction: one episode of the write -> review -> judge loop.

Works with any mix of learning and heuristic agents. When ``learn`` is True, transitions are
stored in the agents' buffers (writers / evaluator: replay; editors: on-policy batch).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from src.config import EDITOR_CRITERIA, KIND_NAMES
from src.environment.editorial_env import EditorialEnv

N_KINDS = len(KIND_NAMES)


@dataclass
class EpisodeStats:
    drafts: list[dict] = field(default_factory=list)
    pick_kinds_round1: np.ndarray = field(default_factory=lambda: np.zeros(N_KINDS))
    pick_kinds_all: np.ndarray = field(default_factory=lambda: np.zeros(N_KINDS))
    # editor -> [reviewed per kind, flagged per kind]
    reviewed: dict[str, np.ndarray] = field(default_factory=dict)
    flagged: dict[str, np.ndarray] = field(default_factory=dict)
    editor_reward: dict[str, float] = field(default_factory=dict)
    evaluator_return: float = 0.0
    revisions: int = 0


def run_episode(env: EditorialEnv, writers: Sequence, editors: dict, evaluator, *,
                epsilon: float = 0.0, explore_editors: bool = False, learn: bool = False,
                trace: list | None = None) -> EpisodeStats:
    """Play one episode. If ``trace`` is a list, a readable record of every round is appended."""
    env.reset(n_writers=len(writers))
    st = EpisodeStats()
    for name in editors:
        st.reviewed[name] = np.zeros(N_KINDS)
        st.flagged[name] = np.zeros(N_KINDS)
        st.editor_reward[name] = 0.0
    pending_eval: dict[int, tuple] = {}

    while env.any_open:
        # 1) writing / revising
        picks: dict[int, list[tuple[np.ndarray, int, int]]] = {}
        for w, writer in enumerate(writers):
            picks[w] = []
            for slot in env.slots_to_write(w):
                obs = env.writer_obs(w, slot)
                a = writer.act(obs, epsilon)
                env.place(w, slot, a)
                picks[w].append((obs, a, slot))
                kind = env.drafts[w].kinds[slot, a]
                st.pick_kinds_all[kind] += 1
                if env.round == 1:
                    st.pick_kinds_round1[kind] += 1

        # 2) review of every new sentence by every editor
        items = env.review_items()
        if items:
            kinds = env.item_kinds(items)
            for name, editor in editors.items():
                obs_e = env.editor_obs(name, items)
                flags, probs = editor.act(obs_e, explore_editors)
                rewards = env.editor_rewards(name, items, flags)
                if learn:
                    editor.store(obs_e, flags, rewards)
                env.set_flags(name, items, flags, probs)
                np.add.at(st.reviewed[name], kinds, 1)
                np.add.at(st.flagged[name], kinds, flags.astype(float))
                st.editor_reward[name] += float(rewards.sum())

        # 3) the evaluator judges every open draft
        bonus: dict[int, float] = {}
        for w, d in enumerate(env.drafts):
            if not d.open:
                continue
            obs_v = env.evaluator_obs(w)
            if w in pending_eval and learn:
                p_obs, p_a, p_r = pending_eval.pop(w)
                evaluator.observe(p_obs, p_a, p_r, obs_v, False)
            a = evaluator.act(obs_v, epsilon)
            if trace is not None:
                trace.append(_trace_round(env, w, a))
            r, done = env.evaluator_step(w, a)
            st.evaluator_return += r
            if done:
                if learn:
                    evaluator.observe(obs_v, a, r, np.zeros_like(obs_v), True)
                bonus[w] = env.cfg.accept_bonus if d.accepted else -env.cfg.accept_bonus
            else:
                pending_eval[w] = (obs_v, a, r)
                st.revisions += 1

        # 4) writer rewards for this round's picks (chain of slot decisions, terminal at round end)
        for w, chain in picks.items():
            d = env.drafts[w]
            share = bonus.get(w, 0.0) / max(1, len(chain))
            for i, (obs, a, slot) in enumerate(chain):
                r = env.writer_pick_reward(w, slot, a) + share
                d.writer_return += r
                last = i == len(chain) - 1
                nxt = np.zeros_like(obs) if last else chain[i + 1][0]
                if learn:
                    writers[w].observe(obs, a, r, nxt, last)
            if not chain and w in bonus:
                d.writer_return += bonus[w]
        env.next_round()

    for w, d in enumerate(env.drafts):
        n_def = env.defects(w)
        idx = d.candidates[np.arange(env.L), d.chosen]
        st.drafts.append({
            "writer": w, "specialty": d.specialty, "clean": bool(n_def.sum() == 0),
            "accepted": d.accepted, "rejected": d.rejected, "rounds": d.rounds,
            "def_fluency": int(n_def[0]), "def_coherence": int(n_def[1]), "def_factuality": int(n_def[2]),
            "info": float(env.bank.info[idx].mean()), "writer_return": d.writer_return,
        })
    return st


def _trace_round(env: EditorialEnv, w: int, action: int) -> dict:
    d = env.drafts[w]
    last = env.round >= env.R
    return {
        "writer": w, "round": env.round, "specialty": d.specialty,
        "decision": "accept" if action == 0 else ("reject" if last else "revise"),
        "sentences": [{
            "slot": t, "rewritten": bool(d.changed[t]),
            "text": env.bank.entries.at[int(d.candidates[t, d.chosen[t]]), "text"],
            "hidden_kind": KIND_NAMES[int(d.kinds[t, d.chosen[t]])],
            "flags": [c for c, f in zip(EDITOR_CRITERIA, d.flags[t], strict=True) if f],
        } for t in range(env.L)],
    }


def summarize(episodes: list[EpisodeStats], editor_names: Sequence[str] = EDITOR_CRITERIA) -> dict[str, float]:
    """Aggregate episodes into flat metrics (system, writer, editors, evaluator)."""
    drafts = [d for ep in episodes for d in ep.drafts]
    n = max(1, len(drafts))
    acc = np.array([d["accepted"] for d in drafts])
    clean = np.array([d["clean"] for d in drafts])
    fact = np.array([d["def_factuality"] > 0 for d in drafts])
    m: dict[str, float] = {
        "drafts": len(drafts),
        "clean_rate": clean.mean(),
        "accept_rate": acc.mean(),
        "clean_accept_rate": (acc & clean).mean(),          # publishable, correct reports
        "defect_leak_rate": (acc & ~clean).mean(),          # defective reports that got published
        "factual_leak_rate": (acc & fact).mean(),           # patient-safety critical leaks
        "false_reject_rate": (np.array([d["rejected"] for d in drafts]) & clean).mean(),
        "mean_rounds": np.mean([d["rounds"] for d in drafts]),
        "mean_info": np.mean([d["info"] for d in drafts]),
        "writer_return": np.mean([d["writer_return"] for d in drafts]),
        "evaluator_return": sum(ep.evaluator_return for ep in episodes) / n,
    }
    for k in ("fluency", "coherence", "factuality"):
        m[f"defects_per_report_{k}"] = sum(d[f"def_{k}"] for d in drafts) / n
    m["system_score"] = m["clean_accept_rate"] - m["defect_leak_rate"] - m["factual_leak_rate"]

    r1 = sum(ep.pick_kinds_round1 for ep in episodes)
    allp = sum(ep.pick_kinds_all for ep in episodes)
    for i, kn in enumerate(KIND_NAMES):
        m[f"writer_pick_{kn}_r1"] = r1[i] / max(1, r1.sum())
        m[f"writer_pick_{kn}_all"] = allp[i] / max(1, allp.sum())

    for name in editor_names:
        if not episodes or name not in episodes[0].reviewed:
            continue
        rev = sum(ep.reviewed[name] for ep in episodes)
        flg = sum(ep.flagged[name] for ep in episodes)
        target = EDITOR_CRITERIA.index(name) + 1
        tp = flg[target]
        fp = flg.sum() - tp
        fn = rev[target] - tp
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        m[f"{name}_precision"] = prec
        m[f"{name}_recall"] = rec
        m[f"{name}_f1"] = 2 * prec * rec / max(1e-9, prec + rec)
        m[f"{name}_flag_rate"] = flg.sum() / max(1, rev.sum())
        m[f"{name}_reward"] = sum(ep.editor_reward[name] for ep in episodes) / max(1, rev.sum())
        for i, kn in enumerate(KIND_NAMES):  # specialization matrix row
            m[f"{name}_flags_on_{kn}"] = flg[i] / max(1, rev[i])
    return {k: float(v) for k, v in m.items()}
