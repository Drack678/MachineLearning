"""Discrete policies and shared representations from Workshops 2 and 4."""

import random

import torch
from torch import nn
from torch.distributions import Categorical

from shared.models import CharTransformer
from Workshop_4.src.autoencoder import SeqTextAutoencoder

from ..environment.domain import (
    CRITERIA, FIELDS, FIELD_NAMES, VALUES, baseline, claim, clause, fluent, lines, render_action,
)


STYLES = ("copy", "compact", "default")
ACTIONS = [(key, style) for key in FIELDS for style in STYLES]
END = len(ACTIONS)
ALPHABET = sorted(set("\n " + "".join(
    clause(k, v) + k for k in FIELDS for v in VALUES[k]
)))
CHAR_ID = {ch: i for i, ch in enumerate(ALPHABET, start=2)}  # 0=PAD, 1=UNK
VOCAB = len(ALPHABET) + 2
WIDTH = 96
LATENT = 12
OBS = LATENT + 4 * len(FIELDS)


def encode(text):
    ids = [CHAR_ID.get(ch, 1) for ch in text]
    if len(ids) > WIDTH:
        raise ValueError(f"Text has {len(ids)} characters. Maximum length is {WIDTH}.")
    return torch.tensor(ids + [0] * (WIDTH - len(ids)))


def choose(logits, sample):
    dist = Categorical(logits=logits)
    action = dist.sample() if sample else logits.argmax(-1)
    return action, dist.log_prob(action), dist.entropy()


def head(width, actions):
    return nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, actions))


class Agents(nn.Module):
    def __init__(self):
        super().__init__()
        self.writer = CharTransformer(
            VOCAB + END + 2, d_model=24, n_heads=2, n_layers=1, dropout=0,
            max_len=WIDTH + len(FIELDS) + 1,
        )
        self.ae = SeqTextAutoencoder(VOCAB, z_dim=LATENT, emb_dim=8, d_model=8, seq_len=WIDTH)
        self.editors = nn.ModuleDict({r: head(OBS, 2) for r in CRITERIA})
        self.reviser = head(2 * OBS + len(CRITERIA), 2)
        self.judge = head(OBS, 3 * len(CRITERIA))
        self.discriminator = head(LATENT, 1)

    def draft(self, case, sample):
        record = "\n".join(f"{key} {case.facts[key]}" for key in sorted(FIELDS))
        source = [CHAR_ID[ch] for ch in record]
        prefix = source + [VOCAB + END + 1]
        actions, decisions, report, used = [], [], [], set()
        for _ in FIELDS:
            logits = self.writer(torch.tensor([prefix]))[0, VOCAB:VOCAB + END + 1]
            forbidden = [key in used for key, _ in ACTIONS] + [not used]
            act, logp, entropy = choose(logits.masked_fill(torch.tensor(forbidden), -torch.inf), sample)
            action = int(act)
            decisions.append((logp, entropy))
            if action == END:
                actions.append("stop")
                break
            field, style = ACTIONS[action]
            used.add(field)
            prefix.append(VOCAB + action)
            actions.append(f"{FIELD_NAMES[field]}/{style}")
            report.append(render_action(case, field, style))
        return "\n".join(report), actions, decisions

    def observe(self, case, text):
        with torch.no_grad():
            latent = self.ae.encode(encode(text)[None])[0][0]
        rows = lines(text)
        parsed = [claim(row) for row in rows]
        features = []
        for key in FIELDS:
            hits = [(i, v) for i, (k, v) in enumerate(parsed) if k == key]
            if hits:
                i, value = hits[0]
                features.extend((1, float(value == case.facts[key]), float(fluent(rows[i])),
                                 (i + 1) / len(FIELDS)))
            else:
                features.extend((0, 0, 0, 0))
        return torch.cat((latent, torch.tensor(features, dtype=torch.float32)))

    def judgement(self, obs, sample):
        levels, logp, entropy = choose(self.judge(obs).reshape(len(CRITERIA), 3), sample)
        scores = dict(zip(CRITERIA, (levels / 2).tolist(), strict=True))
        return scores, logp, entropy


def fit_representation(agents, train_cases, config):
    """Train character reconstruction with padding excluded from cross-entropy."""
    rng = random.Random(config["seed"])
    samples = []
    for case in train_cases:
        samples.append(encode(baseline(case)))
        for _ in range(2):
            keys = rng.sample(FIELDS, rng.randint(1, len(FIELDS)))
            samples.append(encode("\n".join(render_action(case, k, rng.choice(STYLES)) for k in keys)))
    data = torch.stack(samples)
    opt = torch.optim.Adam(agents.ae.parameters(), lr=config["ae_lr"])
    losses = []
    for _ in range(config["ae_steps"]):
        batch = data[torch.randint(len(data), (config["ae_batch"],))]
        logits, _, _ = agents.ae(batch)
        loss = nn.functional.cross_entropy(logits.transpose(1, 2), batch, ignore_index=0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    agents.ae.requires_grad_(False)
    return losses
