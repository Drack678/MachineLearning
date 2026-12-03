"""Static report figures (matplotlib, 200 dpi PNG).

Style: one categorical palette assigned in fixed order (validated reference palette), thin
2px lines, recessive grid, a legend whenever there is more than one series, one y-axis
per panel (no dual axes) and small multiples instead of crowded panels.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import EDITOR_CRITERIA, KIND_NAMES  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_CMAP = "Blues"
DIV_CMAP = "RdBu"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "lines.linewidth": 2.0, "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


SMOOTH = 3  # rolling mean over log windows (50 episodes each) for training curves


def _band(ax, df: pd.DataFrame, x: str, y: str, color: str, label: str, smooth: int = SMOOTH) -> None:
    """Mean across seeds with a min-max band, smoothed with a rolling mean of ``smooth`` points.

    Late in training some rates are computed on very few events (e.g. editor recall once the
    writer has almost stopped producing that defect), so unsmoothed curves are mostly noise.
    """
    g = df.groupby(x)[y]
    mean, lo, hi = (s.rolling(smooth, min_periods=1).mean() for s in (g.mean(), g.min(), g.max()))
    ax.plot(mean.index, mean.values, color=color, label=label)
    if df["seed"].nunique() > 1:
        ax.fill_between(mean.index, lo.values, hi.values, color=color, alpha=0.15, linewidth=0)


def learning_curves(hist: pd.DataFrame, path: Path, title: str) -> Path:
    """Per-agent learning curves (train windows, mean of seeds and min-max band)."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    ax = axes[0, 0]
    _band(ax, hist, "episode", "writer_return", SERIES[0], "writer return / report")
    ax.set_title("Writer (Double+Dueling DQN)")
    ax.set_ylabel("return per report")
    ax = axes[0, 1]
    for i, e in enumerate(EDITOR_CRITERIA):
        if f"{e}_f1" in hist:
            _band(ax, hist, "episode", f"{e}_f1", SERIES[i + 1], f"{e} editor")
    ax.set_title("Editors (REINFORCE + baseline) - F1 on own criterion")
    ax.set_ylim(0, 1)
    ax.legend(loc="best")
    ax = axes[1, 0]
    _band(ax, hist, "episode", "evaluator_return", SERIES[0], "evaluator")
    ax.set_title("Evaluator (Double+Dueling DQN)")
    ax.set_ylabel("return per report")
    ax = axes[1, 1]
    for i, (col, lab) in enumerate([("clean_accept_rate", "clean & accepted"),
                                    ("defect_leak_rate", "defective & accepted"),
                                    ("factual_leak_rate", "dose error & accepted")]):
        _band(ax, hist, "episode", col, SERIES[i], lab)
    ax.set_title("System outcome (training, with exploration)")
    ax.set_ylim(0, 1)
    ax.legend(loc="best")
    for a in axes.ravel():
        a.set_xlabel("episode")
    fig.suptitle(f"{title}  (mean of seeds, band = min-max, rolling mean of {SMOOTH} windows)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def strategy_evolution(hist: pd.DataFrame, path: Path, title: str) -> Path:
    """What the writer picks (first draft), how editors flag, and how the evaluator decides."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    ax = axes[0]
    for i, k in enumerate(KIND_NAMES):
        _band(ax, hist, "episode", f"writer_pick_{k}_r1", SERIES[i], k)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_title("Writer: share of first-draft picks by hidden type")
    ax.set_ylim(0, 1)
    ax.legend()
    ax = axes[1]
    for i, e in enumerate(EDITOR_CRITERIA):
        if f"{e}_flag_rate" in hist:
            _band(ax, hist, "episode", f"{e}_flag_rate", SERIES[i + 1], e)
    ax.set_title("Editors: share of reviewed sentences flagged")
    ax.set_ylim(0, 1)
    ax.legend()
    ax = axes[2]
    _band(ax, hist, "episode", "accept_rate", SERIES[0], "accept rate")
    ax.set_title("Evaluator: share of reports accepted")
    ax.set_ylim(0, 1)
    ax = axes[3]
    _band(ax, hist, "episode", "mean_rounds", SERIES[0], "rounds / report")
    ax.set_title("Evaluator: revision rounds per report")
    ax.set_ylim(1, 3)
    for a in axes:
        a.set_xlabel("episode")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def arms_race(hist: pd.DataFrame, path: Path, title: str) -> Path:
    """For each defect type: how often the writer includes it vs. the matching editor's recall."""
    present = [e for e in EDITOR_CRITERIA if f"{e}_recall" in hist]
    fig, axes = plt.subplots(1, len(present), figsize=(4.3 * len(present), 3.6), squeeze=False)
    for ax, e in zip(axes[0], present, strict=True):
        _band(ax, hist, "episode", f"writer_pick_{e}_r1", SERIES[0], "writer picks this defect")
        _band(ax, hist, "episode", f"{e}_recall", SERIES[1], f"{e} editor recall")
        ax.set_title(f"{e.capitalize()} defects")
        ax.set_ylim(0, 1)
        ax.set_xlabel("episode")
        ax.legend(loc="best")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def heatmap(matrix: np.ndarray, rows: list[str], cols: list[str], path: Path, title: str,
            fmt: str = "{:.2f}", cmap: str = SEQ_CMAP, marks: list[tuple[int, int]] | None = None,
            vmin: float | None = None, vmax: float | None = None, cbar_label: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(1.3 * len(cols) + 2.5, 0.6 * len(rows) + 1.6))
    im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=20, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    lo, hi = np.nanmin(matrix), np.nanmax(matrix)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = matrix[i, j]
            dark = (v - lo) / (hi - lo + 1e-12) > 0.6 if cmap == SEQ_CMAP else abs(v) > 0.6 * max(abs(lo), abs(hi))
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if dark else TEXT)
    for i, j in marks or []:
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=TEXT, lw=2))
    fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.8)
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)


def grouped_bars(df: pd.DataFrame, group: str, series: str, value: str, err: str | None,
                 path: Path, title: str, ylabel: str, ylim: tuple[float, float] | None = None) -> Path:
    groups = list(dict.fromkeys(df[group]))
    names = list(dict.fromkeys(df[series]))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(groups) + 2), 3.8))
    for k, name in enumerate(names):
        sub = df[df[series] == name].set_index(group).reindex(groups)
        x = np.arange(len(groups)) + (k - (len(names) - 1) / 2) * width
        ax.bar(x, sub[value], width * 0.92, color=SERIES[k % len(SERIES)], label=name,
               yerr=sub[err] if err else None, error_kw={"elinewidth": 1, "ecolor": MUTED, "capsize": 2})
    ax.set_xticks(np.arange(len(groups)), groups)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=min(4, len(names)), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)


def val_curves(val: pd.DataFrame, path: Path, metric: str = "system_score") -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for i, (exp, g) in enumerate(val.groupby("experiment", sort=False)):
        _band(ax, g, "episode", metric, SERIES[i % len(SERIES)], exp)
    ax.set_xlabel("episode")
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title("Validation (greedy policies) during training")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)
