"""Deep perception models reused from the workshops.

* W2 - ``shared.models.CharTransformer`` trained as a clinical character LM. It gives every
  sentence a fluency profile (per-character NLL) and *generates* synthetic sentences (W5
  synthetic data).
* W4 - ``Workshop_4/src/autoencoder.py::SeqTextAutoencoder`` trained as a sentence
  autoencoder. Its latent code is the compact state representation shared by all agents and
  its reconstruction error is an anomaly signal.

Both use the Workshop 6 medical character vocabulary (89 symbols, index 0 = <UNK>).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from shared.checkpoints import load_checkpoint, save_checkpoint  # noqa: E402  (path set in utils)
from shared.device import clip_grad_norm_safe, cpu_state_dict  # noqa: E402
from shared.models import CharTransformer, build_warmup_cosine_scheduler  # noqa: E402
from torch import nn
from torch.nn import functional as F

from src.config import MEDICAL_VOCAB_FILE, AEConfig, LMConfig
from src.utils import load_workshop_module, log, read_json


# ---------------------------------------------------------------------------
# Vocabulary (W6)
# ---------------------------------------------------------------------------
class CharVocab:
    def __init__(self, path: Path = MEDICAL_VOCAB_FILE) -> None:
        data = read_json(path)
        self.itos: list[str] = list(data["itos"])
        self.stoi: dict[str, int] = {c: i for i, c in enumerate(self.itos)}
        self.unk = int(data.get("unk_index", 0))
        self.space = self.stoi[" "]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(c, self.unk) for c in text]

    def decode(self, ids) -> str:
        return "".join(self.itos[i] if i != self.unk else "?" for i in ids)

    def batch(self, texts: list[str], length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Right-pad with spaces. Returns ids [B, length] and a mask of real characters."""
        ids = torch.full((len(texts), length), self.space, dtype=torch.long)
        mask = torch.zeros((len(texts), length), dtype=torch.bool)
        for i, t in enumerate(texts):
            enc = self.encode(t)[:length]
            ids[i, : len(enc)] = torch.tensor(enc, dtype=torch.long)
            mask[i, : len(enc)] = True
        return ids, mask


LM_STATS: tuple[str, ...] = ("lm_nll_mean", "lm_nll_max", "lm_nll_std", "lm_nll_q90", "lm_surprising")


# ---------------------------------------------------------------------------
# W2: character language model
# ---------------------------------------------------------------------------
def build_lm(vocab_size: int, cfg: LMConfig) -> CharTransformer:
    return CharTransformer(
        vocab_size=vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        max_len=cfg.max_len,
    )


def train_lm(
    stream: np.ndarray, vocab: CharVocab, cfg: LMConfig, device: torch.device,
    rng: np.random.Generator, val_stream: np.ndarray | None = None,
) -> tuple[CharTransformer, list[dict[str, float]]]:
    """Next-character training on random windows of the train text stream (teacher forcing)."""
    model = build_lm(len(vocab), cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = build_warmup_cosine_scheduler(opt, cfg.steps)
    L = cfg.max_len
    history = []
    for step in range(1, cfg.steps + 1):
        starts = rng.integers(0, len(stream) - L - 1, size=cfg.batch_size)
        batch = torch.from_numpy(np.stack([stream[s : s + L + 1] for s in starts])).long().to(device)
        model.train()
        logits = model(batch[:, :-1], return_all_tokens=True)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm_safe(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % max(1, cfg.steps // 20) == 0 or step == cfg.steps:
            rec = {"step": step, "train_bpc": loss.item() / math.log(2)}
            if val_stream is not None:
                rec["val_bpc"] = lm_stream_bpc(model, val_stream, L, device, rng)
            history.append(rec)
            log(f"[LM] step {step}/{cfg.steps} " + " ".join(f"{k}={v:.3f}" for k, v in rec.items() if k != "step"))
    return model.eval(), history


@torch.no_grad()
def lm_stream_bpc(model: CharTransformer, stream: np.ndarray, L: int, device: torch.device,
                  rng: np.random.Generator, n_windows: int = 128) -> float:
    model.eval()
    starts = rng.integers(0, len(stream) - L - 1, size=n_windows)
    batch = torch.from_numpy(np.stack([stream[s : s + L + 1] for s in starts])).long().to(device)
    logits = model(batch[:, :-1], return_all_tokens=True)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1))
    return loss.item() / math.log(2)


@torch.no_grad()
def lm_sentence_stats(model: CharTransformer, vocab: CharVocab, texts: list[str],
                      device: torch.device, batch_size: int = 256) -> np.ndarray:
    """Per-sentence fluency profile in nats per character:
    [mean NLL, max NLL, std NLL, 90th percentile NLL, share of characters with NLL > 3].

    Mean NLL is diluted by long sentences; the percentile and the share of "surprising"
    characters capture local errors (a typo, an invented word). The sentence is prefixed
    with a space so the first character is also scored.
    """
    model.eval()
    L = model.max_len
    out = np.zeros((len(texts), len(LM_STATS)), dtype=np.float32)
    for i in range(0, len(texts), batch_size):
        chunk = [" " + t for t in texts[i : i + batch_size]]
        ids, mask = vocab.batch(chunk, L)
        ids, mask = ids.to(device), mask.to(device)
        logits = model(ids[:, :-1], return_all_tokens=True)
        nll = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
        m = mask[:, 1:].float()
        n = m.sum(1).clamp_min(1.0)
        mean = (nll * m).sum(1) / n
        mx = (nll * m).max(1).values
        std = (((nll - mean[:, None]) ** 2) * m).sum(1).div(n).sqrt()
        q90 = torch.stack([row[mask_row].quantile(0.9) if mask_row.any() else row.new_zeros(())
                           for row, mask_row in zip(nll, m.bool(), strict=True)])
        surprising = ((nll > 3.0).float() * m).sum(1) / n
        out[i : i + len(chunk)] = torch.stack([mean, mx, std, q90, surprising], 1).cpu().numpy()
    return out


@torch.no_grad()
def lm_generate(model: CharTransformer, vocab: CharVocab, prompts: list[str], device: torch.device,
                temperature: float, max_chars: int, min_chars: int = 30,
                batch_size: int = 128, seed: int = 0) -> list[str]:
    """Sample continuations of short real prompts; cut at the first sentence end."""
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    results: list[str] = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        seqs = [[vocab.space] + vocab.encode(p) for p in chunk]
        width = max(len(s) for s in seqs)
        seqs = [[vocab.space] * (width - len(s)) + s for s in seqs]  # left-pad prompts
        ids = torch.tensor(seqs, dtype=torch.long)
        steps = max_chars - min(len(p) for p in chunk)
        for _ in range(steps):
            ctx = ids[:, -model.max_len :].to(device)
            logits = model(ctx).float().cpu() / temperature
            logits[:, vocab.unk] = -1e9
            nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=gen)
            ids = torch.cat([ids, nxt], 1)
        for row, p in zip(ids.tolist(), chunk, strict=True):
            text = vocab.decode(row).strip()
            start = text.find(p)
            text = text[start:] if start >= 0 else text
            cut = _first_sentence_end(text, min_chars)
            results.append(text[:cut].strip()[:max_chars])
    return results


def _first_sentence_end(text: str, min_chars: int) -> int:
    for j in range(min_chars, len(text)):
        if text[j] in ".!?" and (j + 1 == len(text) or text[j + 1] == " "):
            return j + 1
    return len(text)


# ---------------------------------------------------------------------------
# W4: sentence autoencoder
# ---------------------------------------------------------------------------
def build_ae(vocab_size: int, cfg: AEConfig) -> nn.Module:
    w4 = load_workshop_module(4, "autoencoder")
    return w4.SeqTextAutoencoder(
        vocab_size=vocab_size, z_dim=cfg.z_dim, variational=False,
        emb_dim=cfg.emb_dim, d_model=cfg.d_model, seq_len=cfg.seq_len,
    )


def _ae_loss(logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    ce = F.cross_entropy(logits.transpose(1, 2), ids, reduction="none")
    weight = mask.float() + 0.05 * (~mask).float()  # padding counts a little
    return (ce * weight).sum() / weight.sum()


def train_ae(texts: list[str], vocab: CharVocab, cfg: AEConfig, device: torch.device,
             rng: np.random.Generator, val_texts: list[str] | None = None) -> tuple[nn.Module, list[dict]]:
    model = build_ae(len(vocab), cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = build_warmup_cosine_scheduler(opt, cfg.steps)
    history = []
    for step in range(1, cfg.steps + 1):
        idx = rng.integers(0, len(texts), size=cfg.batch_size)
        ids, mask = vocab.batch([texts[i] for i in idx], cfg.seq_len)
        ids, mask = ids.to(device), mask.to(device)
        model.train()
        logits, _, _ = model(ids)
        loss = _ae_loss(logits, ids, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm_safe(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % max(1, cfg.steps // 20) == 0 or step == cfg.steps:
            rec = {"step": step, "train_ce": loss.item()}
            if val_texts:
                _, err = ae_encode(model, vocab, val_texts[:512], device)
                rec["val_ce"] = float(err.mean())
            history.append(rec)
            log(f"[AE] step {step}/{cfg.steps} " + " ".join(f"{k}={v:.3f}" for k, v in rec.items() if k != "step"))
    return model.eval(), history


@torch.no_grad()
def ae_encode(model: nn.Module, vocab: CharVocab, texts: list[str], device: torch.device,
              batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Return latent codes [N, z] and the per-sentence reconstruction CE (anomaly score)."""
    model.eval()
    L = model.seq_len
    zs, errs = [], []
    for i in range(0, len(texts), batch_size):
        ids, mask = vocab.batch(texts[i : i + batch_size], L)
        ids, mask = ids.to(device), mask.to(device)
        logits, mu, _ = model(ids, sample_posterior=False)
        ce = F.cross_entropy(logits.transpose(1, 2), ids, reduction="none")
        errs.append(((ce * mask).sum(1) / mask.sum(1).clamp_min(1)).cpu().numpy())
        zs.append(mu.cpu().numpy())
    return np.concatenate(zs).astype(np.float32), np.concatenate(errs).astype(np.float32)


# ---------------------------------------------------------------------------
# Persistence (pure tensors + JSON metadata, shared W1-W6 convention)
# ---------------------------------------------------------------------------
def save_model(model: nn.Module, path: Path, meta: dict) -> None:
    save_checkpoint(path, cpu_state_dict(model), meta)


def load_lm(path: Path, vocab: CharVocab, cfg: LMConfig, device: torch.device) -> CharTransformer:
    state, _ = load_checkpoint(path)
    model = build_lm(len(vocab), cfg)
    model.load_state_dict(state)
    return model.to(device).eval()


def load_ae(path: Path, vocab: CharVocab, cfg: AEConfig, device: torch.device) -> nn.Module:
    state, _ = load_checkpoint(path)
    model = build_ae(len(vocab), cfg)
    model.load_state_dict(state)
    return model.to(device).eval()
