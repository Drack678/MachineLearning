"""Contract tests for W6.1 medical transfer models (embedding surgery, shapes, gradients, IG)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

W6_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = W6_ROOT.parent
for _p in (REPO_ROOT, W6_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from config import W2_BEST_CHECKPOINT, W4_AE_CHECKPOINT  # noqa: E402
from medical_models import (  # noqa: E402
    MedicalCharLM,
    MedicalCharTransformerClassifier,
    load_w4_autoencoder_adapted,
)

from shared.checkpoints import load_checkpoint  # noqa: E402


def test_w2_embedding_surgery_preserves_w1_weights() -> None:
    sd_orig, _ = load_checkpoint(W2_BEST_CHECKPOINT, device="cpu")
    orig_emb = sd_orig["token_embedding.weight"]
    lm, _ = MedicalCharLM.from_w2_checkpoint(vocab_size=96)
    assert lm.backbone.token_embedding.weight.shape == (96, orig_emb.shape[1])
    assert torch.allclose(lm.backbone.token_embedding.weight[:76], orig_emb)
    assert lm.backbone.fc.weight is lm.backbone.token_embedding.weight


def test_medical_classifier_forward_and_ig_embeddings() -> None:
    clf = MedicalCharTransformerClassifier.from_w2_checkpoint(vocab_size=96, num_classes=5)
    x = torch.randint(0, 96, (2, 4, 80))
    logits = clf(x)
    assert logits.shape == (2, 5)
    assert torch.isfinite(logits).all()

    emb = clf.backbone.token_embedding(x).detach().requires_grad_(True)
    logits_emb = clf.forward_from_embeddings(emb)
    assert logits_emb.shape == (2, 5)
    logits_emb[:, 0].sum().backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()


def test_w4_autoencoder_surgery() -> None:
    ae, _ = load_w4_autoencoder_adapted(vocab_size=96, checkpoint_path=W4_AE_CHECKPOINT)
    x = torch.randint(0, 96, (2, 80))
    logits, mu, log_var = ae(x)
    assert logits.shape == (2, 80, 96)
    assert mu.shape == (2, 128)
    assert log_var is None
