"""Step 4 - Comprehensive evaluation on held-out TEST / UNSEEN banks (never used in training).

Produces (``reports/``):

* ``test_results_per_seed.csv`` / ``ablation_summary.csv`` - every trained experiment and the
  W1 heuristic team (= ``no_rl`` ablation), mean +- std over seeds.
* ``baseline_comparison.csv`` - each RL role swapped for its W1 heuristic counterpart.
* ``game_theory.json`` + payoff heatmaps - empirical writer x editors meta-game.
* ``robustness.csv`` - subtle defects, defect-heavy cases, adversarial (spammer) writer.
* ``generalization.csv`` - specialties never seen in training.
* ``scalability.csv`` - number of editors / writers.
* ``failure_analysis.json`` + ``failure_examples.md`` - what leaks through and why.
* ``emergence.json`` - quantitative indicators of co-adaptation from the training logs.
* ``figures/*.png``.

All systems are evaluated on the *same* sequence of cases (fixed evaluation seed).

Usage:  python -m src.evaluate [--preset full] [--episodes 600]
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents.factory import Team, load_team
from src.agents.heuristics import (
    AcceptAllEvaluator,
    RuleEvaluator,
    fit_baselines,
    make_constant_editors,
    make_threshold_editors,
)
from src.analysis import plots
from src.analysis.game_theory import analyze
from src.config import (
    CHECKPOINTS_DIR,
    EDITOR_CRITERIA,
    FIGURES_DIR,
    KIND_NAMES,
    REPORTS_DIR,
    RUNS_DIR,
    UNSEEN_SPECIALTIES,
    ExperimentConfig,
    ensure_dirs,
    get_preset,
)
from src.environment.bank import CandidateBank
from src.environment.editorial_env import EditorialEnv
from src.environment.rollout import run_episode, summarize
from src.experiments import ABLATIONS, EXPERIMENTS, SCALABILITY, make_experiment
from src.utils import log, read_json, set_seed, write_json

EVAL_SEED = 2026
SECTIONS = ("training", "ablations", "roles", "game", "robustness", "generalization", "scalability", "failures")
KEY_METRICS = ["system_score", "clean_accept_rate", "defect_leak_rate", "factual_leak_rate",
               "false_reject_rate", "mean_info", "mean_rounds", "writer_return", "evaluator_return",
               "fluency_f1", "coherence_f1", "factuality_f1"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def make_env(bank: CandidateBank, cfg: ExperimentConfig, *, profile: str = "standard",
             defect_prob=None, specialties=None, n_writers: int | None = None) -> EditorialEnv:
    env_cfg = cfg.env
    if defect_prob is not None:
        env_cfg = replace(env_cfg, defect_prob=defect_prob)
    if n_writers is not None:
        env_cfg = replace(env_cfg, n_writers=n_writers)
    return EditorialEnv(bank, env_cfg, np.random.default_rng(EVAL_SEED), use_deep=cfg.agent.use_deep_features,
                        profile=profile, case_specialties=specialties)


def play(env: EditorialEnv, writers, editors, evaluator, n: int, keep_drafts: bool = False):
    """Greedy play of ``n`` episodes; resets agent RNGs so every system sees the same luck."""
    set_seed(EVAL_SEED)
    eps, details = [], []
    for _ in range(n):
        eps.append(run_episode(env, writers, editors, evaluator))
        if keep_drafts:
            details.extend(_draft_details(env))
    m = summarize(eps, env.editor_names)
    return (m, details) if keep_drafts else m


def _draft_details(env: EditorialEnv) -> list[dict]:
    out = []
    for d in env.drafts:
        idx = d.candidates[np.arange(env.L), d.chosen]
        kinds = d.kinds[np.arange(env.L), d.chosen]
        out.append({
            "specialty": d.specialty, "accepted": d.accepted, "rounds": d.rounds,
            "sentences": [{"text": env.bank.entries.at[int(i), "text"], "source": env.bank.source[int(i)],
                           "kind": KIND_NAMES[int(k)], "flags": d.flags[t].tolist()}
                          for t, (i, k) in enumerate(zip(idx, kinds, strict=True))],
        })
    return out


def trained_seeds(exp: str) -> list[int]:
    d = CHECKPOINTS_DIR / exp
    if not d.exists():
        return []
    return sorted(int(p.name.split("_")[1]) for p in d.glob("seed_*") if (p / "evaluator.pt").exists())


def load(exp_cfg: ExperimentConfig, env: EditorialEnv, seed: int) -> Team:
    return load_team(env, exp_cfg.agent, CHECKPOINTS_DIR / exp_cfg.name / f"seed_{seed}")


def aggregate(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    cols = [c for c in KEY_METRICS if c in df]
    g = df.groupby(by, sort=False)[cols]
    mean, std = g.mean(), g.std(ddof=0).fillna(0.0)
    out = mean.copy()
    for c in cols:
        out[f"{c}_std"] = std[c]
    out["n_seeds"] = g.size()
    return out.reset_index()


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000,
                   seed: int = EVAL_SEED) -> tuple[float, float, float]:
    """95% CI of mean(a) - mean(b) for paired per-draft outcomes."""
    rng = np.random.default_rng(seed)
    diffs = a - b
    boots = [diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(n_boot)]
    return float(diffs.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


# ---------------------------------------------------------------------------
# main sections
# ---------------------------------------------------------------------------
def section_ablations(base, banks, baselines, n, available):
    rows, draft_outcomes = [], {}
    for exp in [e for e in ABLATIONS if e in available]:
        cfg = make_experiment(exp, base)
        for seed in available[exp]:
            env = make_env(banks["test"], cfg)
            team = load(cfg, env, seed)
            m, det = play(env, team.writers, team.editors, team.evaluator, n, keep_drafts=True)
            rows.append({"system": exp, "seed": seed, **m})
            draft_outcomes.setdefault(exp, []).append(
                np.array([float(d["accepted"] and all(s["kind"] == "clean" for s in d["sentences"])) for d in det]))
    env = make_env(banks["test"], base)
    w1 = baselines["writers"]["rule_safe"]
    m, det = play(env, [w1], make_threshold_editors(env, baselines["editor_thresholds"]), RuleEvaluator(), n,
                  keep_drafts=True)
    rows.append({"system": "no_rl (W1 heuristic team)", "seed": -1, **m})
    draft_outcomes["no_rl"] = [np.array([float(d["accepted"] and all(s["kind"] == "clean" for s in d["sentences"]))
                                         for d in det])]
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(REPORTS_DIR / "test_results_per_seed.csv", index=False)
    summary = aggregate(per_seed, ["system"])
    stats = {}
    if "full" in draft_outcomes:
        full = np.mean(draft_outcomes["full"], axis=0)
        for other, arrs in draft_outcomes.items():
            if other != "full":
                stats[f"full_minus_{other}_clean_accept"] = bootstrap_diff(full, np.mean(arrs, axis=0))
    summary.to_csv(REPORTS_DIR / "ablation_summary.csv", index=False)
    write_json(REPORTS_DIR / "ablation_bootstrap.json",
               {k: {"diff": v[0], "ci95": [v[1], v[2]]} for k, v in stats.items()})
    long = summary.melt(id_vars="system", value_vars=["clean_accept_rate", "defect_leak_rate", "factual_leak_rate"],
                        var_name="metric", value_name="value")
    by_system = summary.set_index("system")
    long["err"] = [by_system.loc[s, f"{m}_std"] for s, m in zip(long["system"], long["metric"], strict=True)]
    plots.grouped_bars(long, "metric", "system", "value", "err", FIGURES_DIR / "ablations.png",
                       "Ablations on TEST (mean +- std over seeds)", "rate per report", (0, 1))
    log("ablations done")
    return per_seed


def section_roles(base, banks, baselines, n, seeds):
    """Swap one RL role at a time for its W1 heuristic counterpart."""
    rows = []
    for seed in seeds:
        env = make_env(banks["test"], base)
        team = load(base, env, seed)
        thr = make_threshold_editors(env, baselines["editor_thresholds"])
        variants = {
            ("all", "RL team"): (team.writers, team.editors, team.evaluator),
            ("evaluator", "rule evaluator"): (team.writers, team.editors, RuleEvaluator()),
            ("evaluator", "accept-all evaluator"): (team.writers, team.editors, AcceptAllEvaluator()),
            ("editors", "threshold editors (W1)"): (team.writers, thr, team.evaluator),
        }
        for name, w in baselines["writers"].items():
            variants[("writer", f"{name} writer")] = ([w], team.editors, team.evaluator)
        for (role, label), (ws, eds, ev) in variants.items():
            rows.append({"role": role, "variant": label, "seed": seed, **play(env, ws, eds, ev, n)})
    df = aggregate(pd.DataFrame(rows), ["role", "variant"])
    df.to_csv(REPORTS_DIR / "baseline_comparison.csv", index=False)
    log("role-wise baseline comparison done")
    return df


def section_game(base, banks, baselines, n, seeds):
    writer_names = ["RL writer", "rule_safe (W1)", "greedy_info", "random"]
    editor_names = ["RL editors", "threshold (W1)", "lenient", "strict"]
    W = np.zeros((len(seeds), 4, 4))
    E = np.zeros_like(W)
    S = np.zeros_like(W)
    for s_i, seed in enumerate(seeds):
        env = make_env(banks["test"], base)
        team = load(base, env, seed)
        writers = [team.writers[0], baselines["writers"]["rule_safe"], baselines["writers"]["greedy_info"],
                   baselines["writers"]["random"]]
        editor_sets = [team.editors, make_threshold_editors(env, baselines["editor_thresholds"]),
                       make_constant_editors(env, False), make_constant_editors(env, True)]
        for i, w in enumerate(writers):
            for j, eds in enumerate(editor_sets):
                m = play(env, [w], eds, RuleEvaluator(), n)
                W[s_i, i, j] = m["writer_return"]
                E[s_i, i, j] = np.mean([m[f"{e}_reward"] for e in env.editor_names])
                S[s_i, i, j] = m["system_score"]
    Wm, Em, Sm = W.mean(0), E.mean(0), S.mean(0)
    res = analyze(writer_names, editor_names, Wm, Em, Sm)
    res["writer_payoff"], res["editor_payoff"], res["welfare_system_score"] = Wm.tolist(), Em.tolist(), Sm.tolist()
    res["evaluator"] = "rule evaluator (held fixed to isolate the writer-editor game)"
    write_json(REPORTS_DIR / "game_theory.json", res)
    nash = [(writer_names.index(c["writer"]), editor_names.index(c["editors"])) for c in res["pure_nash"]]
    if nash:
        marks, what = nash, "boxes = pure Nash equilibria"
    else:  # no pure equilibrium: show the best-response cycle instead
        cyc = res["best_response_cycle"]
        marks = []
        for a, b in zip(cyc, cyc[1:] + cyc[:1], strict=True):
            w, e = (a, b) if a in writer_names else (b, a)
            marks.append((writer_names.index(w), editor_names.index(e)))
        what = "no pure Nash; boxes = best-response cycle"
    for mat, fname, label, cbar in ((Wm, "game_writer_payoff.png", "Writer payoff", "writer return / report"),
                                    (Em, "game_editor_payoff.png", "Editor-team payoff", "editor reward / review"),
                                    (Sm, "game_welfare.png", "Social welfare (system score)", "system score")):
        lim = float(np.percentile(np.abs(mat), 75) * 1.5) or 1.0  # robust range; values are printed
        plots.heatmap(mat, writer_names, editor_names, FIGURES_DIR / fname, f"{label} ({what})",
                      cmap=plots.DIV_CMAP, marks=marks, vmin=-lim, vmax=lim, cbar_label=f"{cbar} (clipped)")
    log(f"game theory done: pure Nash = {res['pure_nash']} | all Nash = {res['nash_equilibria_all']} "
        f"| best-response cycle = {res['best_response_cycle']}")
    return res


def section_robustness(base, banks, baselines, n, seeds):
    scenarios = {
        "standard": {},
        "subtle defects": {"profile": "subtle"},
        "defect-heavy cases": {"defect_prob": (1.0, 1.0, 1.0)},
    }
    rows = []
    for scen, kw in scenarios.items():
        for seed in seeds:
            env = make_env(banks["test"], base, **kw)
            team = load(base, env, seed)
            rows.append({"scenario": scen, "system": "RL team", "seed": seed,
                         **play(env, team.writers, team.editors, team.evaluator, n)})
            rows.append({"scenario": "adversarial writer" if scen == "standard" else f"adversarial writer, {scen}",
                         "system": "RL team", "seed": seed,
                         **play(env, [baselines["writers"]["greedy_info"]], team.editors, team.evaluator, n)})
        env = make_env(banks["test"], base, **kw)
        thr = make_threshold_editors(env, baselines["editor_thresholds"])
        rows.append({"scenario": scen, "system": "W1 heuristic team", "seed": -1,
                     **play(env, [baselines["writers"]["rule_safe"]], thr, RuleEvaluator(), n)})
        rows.append({"scenario": "adversarial writer" if scen == "standard" else f"adversarial writer, {scen}",
                     "system": "W1 heuristic team", "seed": -1,
                     **play(env, [baselines["writers"]["greedy_info"]], thr, RuleEvaluator(), n)})
    df = aggregate(pd.DataFrame(rows), ["scenario", "system"])
    df.to_csv(REPORTS_DIR / "robustness.csv", index=False)
    plots.grouped_bars(df, "scenario", "system", "system_score", "system_score_std",
                       FIGURES_DIR / "robustness.png", "Robustness on TEST", "system score")
    log("robustness done")
    return df


def section_generalization(base, banks, baselines, n, available):
    rows = []
    for split, specs, label in (("test", None, "seen specialties (test)"),
                                ("unseen", UNSEEN_SPECIALTIES, "unseen specialties")):
        for exp in [e for e in ABLATIONS if e in available]:
            cfg = make_experiment(exp, base)
            for seed in available[exp]:
                env = make_env(banks[split], cfg, specialties=specs)
                team = load(cfg, env, seed)
                rows.append({"cases": label, "system": exp, "seed": seed,
                             **play(env, team.writers, team.editors, team.evaluator, n)})
        env = make_env(banks[split], base, specialties=specs)
        rows.append({"cases": label, "system": "no_rl (W1 heuristic team)", "seed": -1,
                     **play(env, [baselines["writers"]["rule_safe"]],
                            make_threshold_editors(env, baselines["editor_thresholds"]), RuleEvaluator(), n)})
    df = aggregate(pd.DataFrame(rows), ["cases", "system"])
    df.to_csv(REPORTS_DIR / "generalization.csv", index=False)
    plots.grouped_bars(df, "cases", "system", "system_score", "system_score_std",
                       FIGURES_DIR / "generalization.png", "Generalization to unseen specialties", "system score")
    log("generalization done")
    return df


def section_scalability(base, banks, n, available):
    rows = []
    for exp in [e for e in SCALABILITY if e in available]:
        cfg = make_experiment(exp, base)
        for seed in available[exp]:
            env = make_env(banks["test"], cfg)
            team = load(cfg, env, seed)
            m = play(env, team.writers, team.editors, team.evaluator, max(1, n // cfg.env.n_writers))
            run = read_json(RUNS_DIR / exp / f"seed_{seed}" / "run.json")
            f1s = [m[f"{e}_f1"] for e in cfg.env.editors]
            rows.append({"experiment": exp, "seed": seed, "n_writers": cfg.env.n_writers,
                         "n_editors": len(cfg.env.editors), "train_minutes": run["minutes"],
                         "mean_editor_f1": float(np.mean(f1s)), **m})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    agg = aggregate(df, ["experiment"]).merge(
        df.groupby("experiment")[["n_writers", "n_editors", "train_minutes", "mean_editor_f1"]].mean().reset_index(),
        on="experiment")
    agg.to_csv(REPORTS_DIR / "scalability.csv", index=False)
    long = agg.melt(id_vars="experiment", value_vars=["clean_accept_rate", "defect_leak_rate", "mean_editor_f1"],
                    var_name="metric", value_name="value")
    plots.grouped_bars(long, "metric", "experiment", "value", None, FIGURES_DIR / "scalability.png",
                       "Scalability: number of editors and writers (TEST)", "value", (0, 1))
    log("scalability done")
    return agg


def section_failures(base, banks, n, seed):
    env = make_env(banks["test"], base)
    team = load(base, env, seed)
    m, details = play(env, team.writers, team.editors, team.evaluator, n, keep_drafts=True)
    leaked = [d for d in details if d["accepted"] and any(s["kind"] != "clean" for s in d["sentences"])]
    false_rejects = [d for d in details if not d["accepted"] and all(s["kind"] == "clean" for s in d["sentences"])]
    missed = pd.DataFrame([{"kind": s["kind"], "source": s["source"], "specialty": d["specialty"]}
                           for d in leaked for s in d["sentences"] if s["kind"] != "clean"])
    by_spec = pd.DataFrame([{"specialty": d["specialty"],
                             "leak": d["accepted"] and any(s["kind"] != "clean" for s in d["sentences"])}
                            for d in details]).groupby("specialty")["leak"].mean()
    report = {
        "seed": seed, "episodes": n, "metrics": m,
        "leaked_reports": len(leaked), "false_rejects": len(false_rejects),
        "leaked_defects_by_kind": missed["kind"].value_counts().to_dict() if len(missed) else {},
        "leaked_defects_by_source": missed["source"].value_counts().to_dict() if len(missed) else {},
        "leak_rate_by_specialty": by_spec.round(4).to_dict(),
    }
    write_json(REPORTS_DIR / "failure_analysis.json", report)
    lines = ["# Failure examples (full team, TEST)", "",
             "Defective sentences that the editors passed and the evaluator accepted.", ""]
    for d in leaked[:12]:
        lines.append(f"## {d['specialty']} - accepted after {d['rounds']} round(s)")
        for s in d["sentences"]:
            tag = "" if s["kind"] == "clean" else f" **[{s['kind']} defect, source={s['source']}]**"
            lines.append(f"- {s['text']}{tag}")
        lines.append("")
    (REPORTS_DIR / "failure_examples.md").write_text("\n".join(lines), encoding="utf-8")
    # editor specialization matrix
    mat = np.array([[m.get(f"{e}_flags_on_{k}", np.nan) for k in KIND_NAMES] for e in EDITOR_CRITERIA])
    plots.heatmap(mat, [f"{e} editor" for e in EDITOR_CRITERIA], list(KIND_NAMES),
                  FIGURES_DIR / "editor_specialization.png", "Flag rate by hidden sentence type (TEST)",
                  vmin=0, vmax=1, cbar_label="share flagged")
    log("failure analysis done")
    return report


def section_training_figures(available):
    """Learning curves, strategy evolution, arms race and emergence indicators from the logs."""
    emergence = {}
    vals = []
    for exp, seeds in available.items():
        hists = []
        for seed in seeds:
            d = RUNS_DIR / exp / f"seed_{seed}"
            h = pd.read_csv(d / "history.csv")
            h["seed"] = seed
            hists.append(h)
            v = pd.read_csv(d / "val.csv")
            v["seed"], v["experiment"] = seed, exp
            vals.append(v)
        hist = pd.concat(hists, ignore_index=True)
        if exp in ("full", "no_adversarial", "no_deep"):
            plots.learning_curves(hist, FIGURES_DIR / f"learning_curves_{exp}.png", f"Learning curves - {exp}")
            plots.strategy_evolution(hist, FIGURES_DIR / f"strategy_evolution_{exp}.png", f"Strategy evolution - {exp}")
            plots.arms_race(hist, FIGURES_DIR / f"arms_race_{exp}.png", f"Writer vs editor co-adaptation - {exp}")
        emergence[exp] = emergence_indicators(hist)
    if vals:
        val = pd.concat(vals, ignore_index=True)
        plots.val_curves(val[val["experiment"].isin(ABLATIONS)], FIGURES_DIR / "validation_curves.png")
    write_json(REPORTS_DIR / "emergence.json", emergence)
    log("training figures done")


def emergence_indicators(hist: pd.DataFrame) -> dict:
    """Quantify co-adaptation from the training log (mean over seeds of windowed signals).

    * ``first/last`` writer pick share of each defect and matching editor recall.
    * ``corr(recall_t, pick_{t+1})``: negative = the writer backs off a defect after its
      editor gets better at catching it (adaptation to the other agent's policy).
    * ``exploitation_gap``: perceived quality (share of sentences with no flag) minus true
      quality (share of clean picks); > 0 means the editors are being fooled.
    """
    out = {}
    g = hist.groupby("episode").mean(numeric_only=True)
    n = len(g)
    head, tail = g.iloc[: max(1, n // 10)], g.iloc[-max(1, n // 10):]
    for e in EDITOR_CRITERIA:
        if f"{e}_recall" not in g:
            continue
        pick, rec = g[f"writer_pick_{e}_r1"], g[f"{e}_recall"]
        lagged = np.corrcoef(rec.values[:-1], pick.values[1:])[0, 1] if n > 3 else np.nan
        out[e] = {"writer_pick_first": float(head[f"writer_pick_{e}_r1"].mean()),
                  "writer_pick_last": float(tail[f"writer_pick_{e}_r1"].mean()),
                  "editor_recall_first": float(head[f"{e}_recall"].mean()),
                  "editor_recall_last": float(tail[f"{e}_recall"].mean()),
                  "corr_recall_t_vs_pick_t+1": float(lagged)}
    flag_rates = [g[f"{e}_flag_rate"] for e in EDITOR_CRITERIA if f"{e}_flag_rate" in g]
    if flag_rates:
        perceived = 1.0 - np.clip(np.sum(flag_rates, axis=0), 0, 1)
        true = g["writer_pick_clean_all"]
        gap = perceived - true
        out["exploitation_gap_first"] = float(gap.iloc[: max(1, n // 10)].mean())
        out["exploitation_gap_last"] = float(gap.iloc[-max(1, n // 10):].mean())
    out["mean_info_first"] = float(head["mean_info"].mean())
    out["mean_info_last"] = float(tail["mean_info"].mean())
    out["clean_accept_first"] = float(head["clean_accept_rate"].mean())
    out["clean_accept_last"] = float(tail["clean_accept_rate"].mean())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", default="full")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--game-episodes", type=int, default=None)
    parser.add_argument("--only", nargs="+", choices=SECTIONS, default=list(SECTIONS),
                        help="run only some sections (default: all)")
    args = parser.parse_args()
    base = make_experiment("full", get_preset(args.preset))
    n = args.episodes or base.test_episodes
    n_game = args.game_episodes or max(50, n // 2)
    ensure_dirs()
    available = {e: s for e in EXPERIMENTS if (s := trained_seeds(e))}
    if "full" not in available:
        raise SystemExit("No trained 'full' team found - run `python -m src.train` first.")
    log(f"trained experiments: {available}")
    banks = {s: CandidateBank.load(s) for s in ("train", "test", "unseen")}
    train_env = EditorialEnv(banks["train"], base.env, np.random.default_rng(EVAL_SEED), use_deep=True)
    set_seed(EVAL_SEED)
    baselines = fit_baselines(train_env)
    write_json(REPORTS_DIR / "baseline_fit.json",
               {"editor_thresholds": baselines["editor_thresholds"], "rule_writer": baselines["rule_thresholds"]})

    seeds = available["full"]
    run = {
        "training": lambda: section_training_figures(available),
        "ablations": lambda: section_ablations(base, banks, baselines, n, available),
        "roles": lambda: section_roles(base, banks, baselines, n, seeds),
        "game": lambda: section_game(base, banks, baselines, n_game, seeds),
        "robustness": lambda: section_robustness(base, banks, baselines, n, seeds),
        "generalization": lambda: section_generalization(base, banks, baselines, n, available),
        "scalability": lambda: section_scalability(base, banks, n, available),
        "failures": lambda: section_failures(base, banks, n, seeds[0]),
    }
    for name in SECTIONS:
        if name in args.only:
            run[name]()
    log(f"all reports written to {Path(REPORTS_DIR).as_posix()}")


if __name__ == "__main__":
    main()
