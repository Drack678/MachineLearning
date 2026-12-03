"""Named experiment variants (ablations and scalability) derived from a preset.

==================  ==========================================================================
full                complete system: deep perception (W2+W4), RL agents (W3), adversarial
                    co-training of editors and writer (W5), clinical rewards (W6)
no_deep             no deep learning: classical W1 features (TF-IDF+SVD, char n-gram LM) and
                    linear function approximators
no_adversarial      no GAN-style co-training: editors are frozen after their warm-up
scale_editors_1     only the factuality editor
scale_editors_2     coherence + factuality editors
scale_writers_2     two independent writers share the editors and the evaluator
scale_writers_4     four writers
==================  ==========================================================================

The ``no_rl`` ablation needs no training: it is the W1 heuristic team, built in evaluate.py.
"""

from __future__ import annotations

from dataclasses import replace

from src.config import ExperimentConfig

EXPERIMENTS: tuple[str, ...] = (
    "full", "no_deep", "no_adversarial",
    "scale_editors_1", "scale_editors_2", "scale_writers_2", "scale_writers_4",
)
ABLATIONS: tuple[str, ...] = ("full", "no_deep", "no_adversarial")
SCALABILITY: tuple[str, ...] = ("full", "scale_editors_1", "scale_editors_2", "scale_writers_2", "scale_writers_4")


def make_experiment(name: str, base: ExperimentConfig) -> ExperimentConfig:
    if name == "full":
        return replace(base, name="full")
    if name == "no_deep":
        return replace(base, name=name, agent=replace(base.agent, use_deep_features=False, hidden_dim=0))
    if name == "no_adversarial":
        return replace(base, name=name, train=replace(base.train, adversarial_editors=False))
    if name == "scale_editors_1":
        return replace(base, name=name, env=replace(base.env, editors=("factuality",)))
    if name == "scale_editors_2":
        return replace(base, name=name, env=replace(base.env, editors=("coherence", "factuality")))
    if name.startswith("scale_writers_"):
        n = int(name.rsplit("_", 1)[1])
        return replace(base, name=name, env=replace(base.env, n_writers=n))
    raise ValueError(f"unknown experiment {name!r}; choose from {EXPERIMENTS}")
