"""Phase 6: Generate publication-grade architectural & clinical deployment schematics for the PDF report."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC_DIR = Path(__file__).resolve().parent
W6_ROOT = SRC_DIR.parent
REPO_ROOT = W6_ROOT.parent
for _p in (REPO_ROOT, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from config import FIGURES_DIR, ensure_dirs  # noqa: E402


def _draw_box(ax, x, y, w, h, title, body, facecolor="#ebf8ff", edgecolor="#2b6cb0"):
    rect = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.5,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1a202c")
    ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=7.2, color="#2d3748")


def _arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.6, color="#4a5568"))


def build_transfer_architecture_schematic() -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.0), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Workshop 6.1 — Clinical Text Domain Adaptation & Hybrid Champion Architecture (Team 8)", fontsize=11, fontweight="bold", pad=10)

    # Top branch: W2 CharTransformer Transfer
    _draw_box(ax, 0.02, 0.62, 0.20, 0.25, "Clinical Text Input", "MTSamples (De-ID)\nDigits, Units, Doses\nDeduplicated Clusters", "#edf2f7", "#4a5568")
    _draw_box(ax, 0.27, 0.62, 0.21, 0.25, "Vocab Surgery (76->89)", "Keep W1 idx 0..75\nInit 0,8,9,/,%,+ near mean\nMulti-chunk 80-char windows", "#fefcbf", "#b7791f")
    _draw_box(ax, 0.53, 0.62, 0.21, 0.25, "W2 CharTransformer", "4L / 4H / d=256 (3.2M)\nPretrained Shakespeare\nAttention Pooling (Tok+Chunk)", "#ebf8ff", "#2b6cb0")

    # Bottom branch: W1 Medical TF-IDF + W4 Anomaly
    _draw_box(ax, 0.27, 0.25, 0.21, 0.25, "W1 Medical Pipeline", "Word (1,2) + Char (3,5)\nPreserves mg/mL/doses\nOptuna Calibrated Linear", "#e6fffa", "#2c7a7b")
    _draw_box(ax, 0.27, 0.02, 0.21, 0.17, "W4 AE/VAE Gate", "80-ch OOD / Garbled\nText Screening Only", "#faf5ff", "#6b46c1")

    # Fusion + Calibration + XAI
    _draw_box(ax, 0.78, 0.42, 0.20, 0.34, "Calibrated Hybrid", "Temp Scaling (T_nn, T_tf)\nalpha*P_nn + (1-alpha)*P_tf\nTask A1 (Top-5) & A2 (Bin)\n+ Attention Rollout & IG", "#f0fff4", "#276749")

    # Negative transfer callout
    _draw_box(ax, 0.53, 0.05, 0.21, 0.25, "Rejected (Neg. Transfer)", "W3 DQN: Reward Hacking\nW5 GANs: Fabricated Doses\n(Documented Unsafe)", "#fff5f5", "#c53030")

    _arrow(ax, 0.22, 0.74, 0.27, 0.74)
    _arrow(ax, 0.48, 0.74, 0.53, 0.74)
    _arrow(ax, 0.74, 0.70, 0.78, 0.64)
    _arrow(ax, 0.12, 0.62, 0.27, 0.38)
    _arrow(ax, 0.48, 0.38, 0.78, 0.52)
    _arrow(ax, 0.12, 0.62, 0.27, 0.10)

    out = FIGURES_DIR / "00_transfer_architecture_schematic.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def build_clinical_monitoring_schematic() -> Path:
    fig, ax = plt.subplots(figsize=(11, 3.8), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Clinical Deployment, HIPAA Safeguards & Post-Market Drift Monitoring Architecture (FDA SaMD)", fontsize=10.5, fontweight="bold", pad=8)

    _draw_box(ax, 0.02, 0.28, 0.17, 0.46, "EHR / HL7 FHIR", "De-ID / PHI Scrub\nEncrypted TLS 1.3\nHIPAA BAA Boundary", "#edf2f7", "#4a5568")
    _draw_box(ax, 0.22, 0.28, 0.17, 0.46, "W4 OOD Gate", "Rejects Garbled /\nOut-of-Domain Notes\nLogs Data Quality", "#faf5ff", "#6b46c1")
    _draw_box(ax, 0.42, 0.28, 0.18, 0.46, "W6 Hybrid Engine", "Calibrated Routing &\nSurgical Triage\n+ IG / Attention XAI", "#ebf8ff", "#2b6cb0")
    _draw_box(ax, 0.63, 0.28, 0.16, 0.46, "Clinician-in-Loop", "Human Sign-off\nOverride Logging\nSafety Escalation", "#f0fff4", "#276749")
    _draw_box(ax, 0.82, 0.28, 0.16, 0.46, "Drift & Audit", "PSI / KS / <UNK> Drift\nSubgroup Fairness\nPCCP Retrain Gate", "#fffaf0", "#c05621")

    _arrow(ax, 0.19, 0.51, 0.22, 0.51)
    _arrow(ax, 0.39, 0.51, 0.42, 0.51)
    _arrow(ax, 0.60, 0.51, 0.63, 0.51)
    _arrow(ax, 0.79, 0.51, 0.82, 0.51)

    out = FIGURES_DIR / "06_clinical_deployment_monitoring.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    ensure_dirs()
    p1 = build_transfer_architecture_schematic()
    p2 = build_clinical_monitoring_schematic()
    print(f"[schematics] Saved {p1.name} and {p2.name}")


if __name__ == "__main__":
    main()
