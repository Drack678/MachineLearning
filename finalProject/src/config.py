"""Central configuration: paths, presets and every hyperparameter of the system.

All hyperparameters live in dataclasses so a run can be fully described (and saved
next to its results) as a single JSON document.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SRC_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SRC_DIR.parent
REPO_ROOT: Path = PROJECT_ROOT.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
PROCESSED_DIR: Path = DATA_DIR / "processed"
BANK_DIR: Path = DATA_DIR / "banks"
CHECKPOINTS_DIR: Path = PROJECT_ROOT / "checkpoints"
RUNS_DIR: Path = PROJECT_ROOT / "runs"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# Workshop 6 assets reused read-only (W1-W6 are frozen deliverables).
W6_DIR: Path = REPO_ROOT / "Workshop_6"
MTSAMPLES_CSV: Path = W6_DIR / "data" / "raw" / "mtsamples.csv"
MEDICAL_VOCAB_FILE: Path = W6_DIR / "data" / "medical_vocab.json"

SEED: int = 42

# ---------------------------------------------------------------------------
# Domain constants
# ---------------------------------------------------------------------------
# Specialties the agents train on (same Top-5 as Workshop 6, see W6 config.py).
SEEN_SPECIALTIES: tuple[str, ...] = (
    "Surgery",
    "Consult - History and Phy.",
    "Cardiovascular / Pulmonary",
    "Orthopedic",
    "Radiology",
)
# Specialties never seen during training: used only for the generalization test.
UNSEEN_SPECIALTIES: tuple[str, ...] = (
    "General Medicine",
    "Gastroenterology",
    "Neurology",
    "Obstetrics / Gynecology",
    "Urology",
)

# Candidate sentence kinds. Index 0 is a clean sentence, 1..3 are the three defects
# that the three editors are responsible for.
KIND_NAMES: tuple[str, ...] = ("clean", "fluency", "coherence", "factuality")
CLEAN, FLUENCY, COHERENCE, FACTUALITY = range(4)
EDITOR_CRITERIA: tuple[str, ...] = ("fluency", "coherence", "factuality")


# ---------------------------------------------------------------------------
# Hyperparameter groups
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DataConfig:
    min_sentence_chars: int = 25
    max_sentence_chars: int = 124  # +4 for BOS/EOS padding -> AE/LM length 128
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    max_docs_per_split: int | None = None  # subsample documents (quick smoke tests only)


@dataclass(frozen=True)
class LMConfig:
    """W2 CharTransformer trained as a clinical character language model."""

    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    max_len: int = 128
    batch_size: int = 32
    steps: int = 2000
    lr: float = 1e-3
    weight_decay: float = 0.01
    sample_temperature: float = 1.15
    prompt_chars: int = 14


@dataclass(frozen=True)
class AEConfig:
    """W4 SeqTextAutoencoder trained as a sentence encoder (deterministic AE)."""

    z_dim: int = 32
    emb_dim: int = 32
    d_model: int = 64
    seq_len: int = 128
    batch_size: int = 64
    steps: int = 2000
    lr: float = 2e-3


@dataclass(frozen=True)
class BankConfig:
    """Synthetic data generation (W5) and clinical corruptions (W6) for the candidate banks."""

    lm_generated_per_split: dict[str, int] = field(
        default_factory=lambda: {"train": 2000, "val": 500, "test": 500, "unseen": 500}
    )
    typo_rate: float = 0.08
    subtle_typo_rate: float = 0.03
    classical_svd_dim: int = 32


@dataclass(frozen=True)
class EnvConfig:
    """Editorial environment: report length, revision rounds and reward shaping."""

    report_len: int = 4
    n_candidates: int = 6
    max_rounds: int = 3
    n_writers: int = 1
    # probability that each defect type appears in a candidate set
    defect_prob: tuple[float, float, float] = (0.8, 0.8, 0.8)
    # Writer reward: informativeness - flag_penalty * flags (+ accept bonus)
    flag_penalty: float = 1.0
    revision_cost: float = 0.05
    accept_bonus: float = 1.0
    # Editor reward (per reviewed sentence, on its own criterion)
    editor_tp: float = 1.0
    editor_fp: float = -0.5
    editor_fn: tuple[float, float, float] = (-1.0, -1.0, -2.0)  # factual misses cost more (W6 safety)
    editor_tn: float = 0.1
    # Evaluator reward
    eval_clean_accept: float = 1.0
    eval_defect_penalty: tuple[float, float, float] = (0.5, 0.5, 1.5)
    eval_revise_cost: float = 0.05
    eval_reject_clean: float = -1.0
    eval_reject_defective: float = 0.3
    editors: tuple[str, ...] = EDITOR_CRITERIA


@dataclass(frozen=True)
class AgentConfig:
    hidden_dim: int = 96
    use_deep_features: bool = True
    # Writer (Double + Dueling DQN, W3)
    writer_lr: float = 5e-4
    writer_gamma: float = 0.6
    writer_tau: float = 0.01
    writer_batch: int = 64
    writer_buffer: int = 30_000
    # Evaluator (Double + Dueling DQN, W3)
    eval_lr: float = 5e-4
    eval_gamma: float = 0.8
    eval_tau: float = 0.01
    eval_batch: int = 64
    eval_buffer: int = 20_000
    # Editors (REINFORCE with baseline + entropy bonus)
    editor_lr: float = 1e-3
    editor_entropy: float = 0.01
    editor_batch: int = 64  # min. on-policy samples before an update
    editor_epochs: int = 2


@dataclass(frozen=True)
class TrainConfig:
    episodes: int = 4000
    warmup_editor_steps: int = 1500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_frac: float = 0.5
    writer_updates_per_episode: int = 2
    evaluator_updates_per_episode: int = 1
    learning_starts: int = 200
    editor_update_every: int = 2  # GAN-style alternating schedule (editors update every k episodes)
    adversarial_editors: bool = True  # False = editors frozen after warm-up (no-GAN ablation)
    learn_writer: bool = True
    learn_editors: bool = True
    learn_evaluator: bool = True
    log_every: int = 50
    val_every: int = 500
    val_episodes: int = 400
    seeds: tuple[int, ...] = (42, 43, 44)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "full"
    data: DataConfig = field(default_factory=DataConfig)
    lm: LMConfig = field(default_factory=LMConfig)
    ae: AEConfig = field(default_factory=AEConfig)
    bank: BankConfig = field(default_factory=BankConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    test_episodes: int = 600


def quick_preset() -> ExperimentConfig:
    """Tiny configuration for smoke tests (a few minutes on CPU end-to-end)."""
    base = ExperimentConfig(name="quick")
    return replace(
        base,
        data=replace(base.data, max_docs_per_split=80),
        lm=replace(base.lm, steps=60),
        ae=replace(base.ae, steps=60),
        bank=replace(
            base.bank,
            lm_generated_per_split={"train": 300, "val": 100, "test": 100, "unseen": 100},
        ),
        train=replace(
            base.train,
            episodes=300,
            warmup_editor_steps=50,
            learning_starts=50,
            val_every=150,
            val_episodes=40,
            seeds=(42,),
        ),
        test_episodes=80,
    )


PRESETS = {"full": ExperimentConfig, "quick": quick_preset}


def get_preset(name: str) -> ExperimentConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; choose from {sorted(PRESETS)}")
    return PRESETS[name]()


def to_dict(cfg: Any) -> dict[str, Any]:
    return asdict(cfg)


def from_dict(data: dict[str, Any]) -> ExperimentConfig:
    """Rebuild an ExperimentConfig from its JSON form (lists become tuples again)."""

    def build(cls: type, values: dict[str, Any]) -> Any:
        kwargs = {}
        defaults = cls()
        for f in fields(cls):
            if f.name not in values:
                continue
            v = values[f.name]
            default = getattr(defaults, f.name)
            if is_dataclass(default):
                kwargs[f.name] = build(type(default), v)
            elif isinstance(default, tuple):
                kwargs[f.name] = tuple(v)
            else:
                kwargs[f.name] = v
        return cls(**kwargs)

    return build(ExperimentConfig, data)


def save_config(cfg: ExperimentConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_dict(cfg), indent=2) + "\n", encoding="utf-8")


def ensure_dirs() -> None:
    for d in (PROCESSED_DIR, BANK_DIR, CHECKPOINTS_DIR, RUNS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
