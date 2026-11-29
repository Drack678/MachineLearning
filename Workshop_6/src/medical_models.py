"""Medical-domain neural wrappers around W2 CharTransformer and W4 SeqTextAutoencoder.

Never mutates shared/models.py or Workshop_1-5 invariants.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

SRC_DIR = Path(__file__).resolve().parent
W6_ROOT = SRC_DIR.parent
REPO_ROOT = W6_ROOT.parent
for _p in (REPO_ROOT, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from config import LM_WINDOW_SIZE, SEED, UNK_INDEX, W2_BEST_CHECKPOINT, W4_AE_CHECKPOINT  # noqa: E402

from shared.checkpoints import load_checkpoint  # noqa: E402
from shared.models import CharTransformer  # noqa: E402
from Workshop_4.src.autoencoder import SeqTextAutoencoder  # noqa: E402


def expand_embedding_matrix(
    old_weight: torch.Tensor,
    new_vocab_size: int,
    seed: int = SEED,
) -> torch.Tensor:
    """Copy W1 rows 0..V_old-1 verbatim and initialize new medical rows near mean + N(0, 0.02)."""
    old_v, dim = old_weight.shape
    if new_vocab_size == old_v:
        return old_weight.detach().clone()
    if new_vocab_size < old_v:
        return old_weight[:new_vocab_size].detach().clone()

    gen = torch.Generator(device="cpu").manual_seed(seed)
    mean_vec = old_weight.detach().cpu().mean(dim=0, keepdim=True)
    new_rows = mean_vec + 0.02 * torch.randn((new_vocab_size - old_v, dim), generator=gen)
    return torch.cat([old_weight.detach().cpu().clone(), new_rows], dim=0)


def encode_text_to_ids(text: str, stoi: dict[str, int], unk_idx: int = UNK_INDEX) -> np.ndarray:
    return np.fromiter((stoi.get(ch, unk_idx) for ch in text), dtype=np.int64, count=len(text))


def sample_doc_chunks(
    text: str,
    stoi: dict[str, int],
    n_chunks: int = 8,
    window_size: int = LM_WINDOW_SIZE,
    random_jitter: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Extract n_chunks windows of length window_size uniformly across a clinical document.

    Clinically safe: never mutates characters, digits, units, dosages, or negations.
    """
    ids = encode_text_to_ids(text, stoi)
    n = len(ids)
    out = np.zeros((n_chunks, window_size), dtype=np.int64)
    if n == 0:
        return out

    if n <= window_size:
        for i in range(n_chunks):
            out[i, :n] = ids
        return out

    max_start = n - window_size
    if n_chunks == 1:
        starts = np.array([0], dtype=np.int64)
    else:
        starts = np.linspace(0, max_start, num=n_chunks, dtype=np.int64)

    if random_jitter and rng is not None and max_start > 0:
        step = max(1, max_start // max(1, n_chunks * 2))
        jitter = rng.integers(-step, step + 1, size=n_chunks)
        starts = np.clip(starts + jitter, 0, max_start)

    for i, st in enumerate(starts):
        out[i] = ids[st : st + window_size]
    return out


class MedicalCharLM(nn.Module):
    """Character-level clinical LM transferring W2 CharTransformer with optional vocab surgery."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
        max_len: int = LM_WINDOW_SIZE,
        activation: str = "gelu",
        tie_weights: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = CharTransformer(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            max_len=max_len,
            activation=activation,
            tie_weights=tie_weights,
        )
        self.hparams = dict(self.backbone.hparams)

    @classmethod
    def from_w2_checkpoint(
        cls,
        vocab_size: int,
        checkpoint_path: Path = W2_BEST_CHECKPOINT,
        dropout: float | None = None,
        seed: int = SEED,
    ) -> tuple[MedicalCharLM, dict[str, Any]]:
        sd, meta = load_checkpoint(checkpoint_path, device="cpu")
        hp = dict(meta["model_hparams"])
        if dropout is not None:
            hp["dropout"] = dropout
        hp["vocab_size"] = vocab_size
        model = cls(**hp)

        new_sd = {}
        for k, v in sd.items():
            if k == "token_embedding.weight":
                new_sd[k] = expand_embedding_matrix(v, vocab_size, seed=seed)
            elif k == "fc.weight":
                new_sd[k] = expand_embedding_matrix(v, vocab_size, seed=seed)
            elif k == "fc.bias":
                if vocab_size > v.shape[0]:
                    pad = torch.zeros(vocab_size - v.shape[0], dtype=v.dtype)
                    new_sd[k] = torch.cat([v, pad], dim=0)
                else:
                    new_sd[k] = v[:vocab_size].clone()
            else:
                new_sd[k] = v.clone()

        model.backbone.load_state_dict(new_sd, strict=True)
        if hp.get("tie_weights", True):
            model.backbone.fc.weight = model.backbone.token_embedding.weight
        return model, meta

    def set_trainable_layers(self, unfreeze_blocks: int) -> None:
        """Freeze backbone blocks except the last `unfreeze_blocks`; keep embeddings & head trainable."""
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.token_embedding.weight.requires_grad = True
        self.backbone.fc.bias.requires_grad = True
        if not self.hparams.get("tie_weights", True):
            self.backbone.fc.weight.requires_grad = True
        if self.backbone.blocks.norm is not None:
            for p in self.backbone.blocks.norm.parameters():
                p.requires_grad = True

        total = len(self.backbone.blocks.layers)
        if unfreeze_blocks > 0:
            for layer in self.backbone.blocks.layers[max(0, total - unfreeze_blocks) :]:
                for p in layer.parameters():
                    p.requires_grad = True
            self.backbone.position_embedding.weight.requires_grad = True

    def forward(self, x: torch.Tensor, return_all_tokens: bool = False) -> torch.Tensor:
        return self.backbone(x, return_all_tokens=return_all_tokens)


class AttentionPool1D(nn.Module):
    """Learned scalar attention pooling over sequence or chunk dimension."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # h: [B, T, D] -> pooled [B, D], weights [B, T]
        w = torch.softmax(self.scorer(h).squeeze(-1), dim=-1)
        pooled = torch.sum(h * w.unsqueeze(-1), dim=1)
        return pooled, w


class MedicalCharTransformerClassifier(nn.Module):
    """Multi-chunk clinical document classifier built on W2 CharTransformer backbone."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.2,
        max_len: int = LM_WINDOW_SIZE,
        pooling: str = "attention",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.pooling = pooling
        self.hparams: dict[str, Any] = {
            "vocab_size": vocab_size,
            "num_classes": num_classes,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "dropout": dropout,
            "max_len": max_len,
            "pooling": pooling,
        }
        self.backbone = CharTransformer(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            max_len=max_len,
            activation="gelu",
            tie_weights=True,
        )
        # Drop unused LM fc head from gradient updates in classifier mode
        self.backbone.fc.bias.requires_grad = False

        if pooling == "attention":
            self.token_pool = AttentionPool1D(d_model)
            self.chunk_pool = AttentionPool1D(d_model)
            head_in = d_model
        else:
            self.token_pool = None
            self.chunk_pool = None
            head_in = 2 * d_model

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(dropout),
            nn.Linear(head_in, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    @classmethod
    def from_w2_checkpoint(
        cls,
        vocab_size: int,
        num_classes: int,
        checkpoint_path: Path = W2_BEST_CHECKPOINT,
        dropout: float = 0.2,
        pooling: str = "attention",
        seed: int = SEED,
    ) -> MedicalCharTransformerClassifier:
        sd, meta = load_checkpoint(checkpoint_path, device="cpu")
        hp = meta["model_hparams"]
        model = cls(
            vocab_size=vocab_size,
            num_classes=num_classes,
            d_model=int(hp["d_model"]),
            n_heads=int(hp["n_heads"]),
            n_layers=int(hp["n_layers"]),
            dropout=dropout,
            max_len=int(hp["max_len"]),
            pooling=pooling,
        )
        new_sd = {}
        for k, v in sd.items():
            if k in ("token_embedding.weight", "fc.weight"):
                new_sd[k] = expand_embedding_matrix(v, vocab_size, seed=seed)
            elif k == "fc.bias":
                if vocab_size > v.shape[0]:
                    new_sd[k] = torch.cat(
                        [v, torch.zeros(vocab_size - v.shape[0], dtype=v.dtype)], dim=0
                    )
                else:
                    new_sd[k] = v[:vocab_size].clone()
            else:
                new_sd[k] = v.clone()
        model.backbone.load_state_dict(new_sd, strict=True)
        model.backbone.fc.weight = model.backbone.token_embedding.weight
        model.backbone.fc.bias.requires_grad = False
        return model

    def set_unfreeze_layers(self, unfreeze_blocks: int, train_embeddings: bool = True) -> None:
        """Freeze Transformer blocks except the last `unfreeze_blocks`; head is always trainable."""
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.token_embedding.weight.requires_grad = train_embeddings
        if self.backbone.blocks.norm is not None:
            for p in self.backbone.blocks.norm.parameters():
                p.requires_grad = True
        total = len(self.backbone.blocks.layers)
        if unfreeze_blocks > 0:
            for layer in self.backbone.blocks.layers[max(0, total - unfreeze_blocks) :]:
                for p in layer.parameters():
                    p.requires_grad = True
            self.backbone.position_embedding.weight.requires_grad = True
        for p in self.head.parameters():
            p.requires_grad = True
        if self.token_pool is not None:
            for p in self.token_pool.parameters():
                p.requires_grad = True
        if self.chunk_pool is not None:
            for p in self.chunk_pool.parameters():
                p.requires_grad = True

    def encode_chunks(self, x_chunks: torch.Tensor) -> torch.Tensor:
        """Encode [B, C, L] -> [B, C, L, D] using the shared CharTransformer backbone."""
        b, c, seq_len = x_chunks.shape
        flat = x_chunks.reshape(b * c, seq_len)
        h = self.backbone._encode_sequence(flat)
        return h.view(b, c, seq_len, -1)

    def encode_from_embeddings(self, emb: torch.Tensor) -> torch.Tensor:
        """Encode continuous embeddings [B, C, L, D] (for Integrated Gradients)."""
        b, c, seq_len, d = emb.shape
        flat = emb.reshape(b * c, seq_len, d)
        positions = torch.arange(seq_len, device=emb.device)
        h = self.backbone.emb_dropout(flat + self.backbone.position_embedding(positions))
        mask = self.backbone.causal_mask[:seq_len, :seq_len]
        out = self.backbone.blocks(h, mask=mask, is_causal=True)
        return out.view(b, c, seq_len, d)

    def pool_and_classify(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        # h: [B, C, L, D]
        b, c, seq_len, d = h.shape
        if (
            self.pooling == "attention"
            and self.token_pool is not None
            and self.chunk_pool is not None
        ):
            tok_pooled, _ = self.token_pool(h.reshape(b * c, seq_len, d))
            doc_vec, chunk_w = self.chunk_pool(tok_pooled.view(b, c, d))
            return self.head(doc_vec), chunk_w

        chunk_mean = h.mean(dim=2)  # [B, C, D]
        chunk_max = h.amax(dim=2)  # [B, C, D]
        doc_vec = torch.cat([chunk_mean.mean(dim=1), chunk_max.amax(dim=1)], dim=-1)
        return self.head(doc_vec), None

    def forward(self, x_chunks: torch.Tensor) -> torch.Tensor:
        h = self.encode_chunks(x_chunks)
        logits, _ = self.pool_and_classify(h)
        return logits

    def forward_from_embeddings(self, emb: torch.Tensor) -> torch.Tensor:
        h = self.encode_from_embeddings(emb)
        logits, _ = self.pool_and_classify(h)
        return logits

    def param_groups(
        self, lr_backbone: float, lr_head: float, weight_decay: float
    ) -> list[dict[str, Any]]:
        head_ids = {id(p) for p in self.head.parameters()}
        if self.token_pool is not None:
            head_ids |= {id(p) for p in self.token_pool.parameters()}
        if self.chunk_pool is not None:
            head_ids |= {id(p) for p in self.chunk_pool.parameters()}

        bb_params = [p for p in self.parameters() if p.requires_grad and id(p) not in head_ids]
        hd_params = [p for p in self.parameters() if p.requires_grad and id(p) in head_ids]
        groups: list[dict[str, Any]] = []
        if bb_params:
            groups.append({"params": bb_params, "lr": lr_backbone, "weight_decay": weight_decay})
        if hd_params:
            groups.append({"params": hd_params, "lr": lr_head, "weight_decay": weight_decay})
        return groups


def load_w4_autoencoder_adapted(
    vocab_size: int,
    checkpoint_path: Path = W4_AE_CHECKPOINT,
    seed: int = SEED,
) -> tuple[SeqTextAutoencoder, dict[str, Any]]:
    """Load W4 AE/VAE checkpoint and apply untied 76 -> V_med embedding + out_head surgery."""
    sd, meta = load_checkpoint(checkpoint_path, device="cpu")
    hp = dict(meta["hparams"])
    hp["vocab_size"] = vocab_size
    model = SeqTextAutoencoder(**hp)

    new_sd = {}
    for k, v in sd.items():
        if k == "embedding.weight":
            new_sd[k] = expand_embedding_matrix(v, vocab_size, seed=seed)
        elif k == "out_head.weight":
            # Conv1d(d_model, vocab_size, kernel_size=1) -> shape [V, D, 1]
            v_2d = v.squeeze(-1)
            expanded = expand_embedding_matrix(v_2d, vocab_size, seed=seed + 1)
            new_sd[k] = expanded.unsqueeze(-1)
        elif k == "out_head.bias":
            if vocab_size > v.shape[0]:
                new_sd[k] = torch.cat(
                    [v, torch.zeros(vocab_size - v.shape[0], dtype=v.dtype)], dim=0
                )
            else:
                new_sd[k] = v[:vocab_size].clone()
        else:
            new_sd[k] = v.clone()

    model.load_state_dict(new_sd, strict=True)
    return model, meta
