"""Learning agents: Writer and Evaluator (Double + Dueling DQN) and Editors (REINFORCE).

The DQN follows the Workshop 3 recipe (Double DQN target, dueling heads, soft target
updates, Huber loss, safe gradient clipping) and reuses W3's ``ReplayBuffer`` directly.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from shared.checkpoints import load_checkpoint, save_checkpoint  # noqa: E402
from shared.device import clip_grad_norm_safe, cpu_state_dict  # noqa: E402
from torch import nn
from torch.nn import functional as F

from src.agents.networks import BernoulliPolicy, CandidateDuelingQNet, DuelingQNet
from src.utils import load_workshop_module

ReplayBuffer = load_workshop_module(3, "agent").ReplayBuffer  # W3 experience replay


class DoubleDQN:
    """Generic Double + Dueling DQN learner around any Q-network."""

    def __init__(self, q_net: nn.Module, target_net: nn.Module, n_actions: int, lr: float,
                 gamma: float, tau: float, batch_size: int, buffer_size: int,
                 device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        self.q = q_net.to(self.device)
        self.target_q = target_net.to(self.device)
        self.target_q.load_state_dict(self.q.state_dict())
        self.target_q.eval()
        self.n_actions, self.gamma, self.tau, self.batch_size = n_actions, gamma, tau, batch_size
        self.optimizer = torch.optim.AdamW(self.q.parameters(), lr=lr, weight_decay=1e-4)
        self.buffer = ReplayBuffer(buffer_size)
        self.learning = True

    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        self.q.eval()
        t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.q(t).squeeze(0).cpu().numpy()

    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        return int(np.argmax(self.q_values(obs)))

    def observe(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool) -> None:
        if self.learning:
            self.buffer.add(obs, action, reward, next_obs, done)

    def update(self) -> float | None:
        if not self.learning or len(self.buffer) < self.batch_size:
            return None
        obs, actions, rewards, next_obs, done = self.buffer.sample(self.batch_size)
        dev = self.device
        obs_t = torch.as_tensor(obs, device=dev)
        next_t = torch.as_tensor(next_obs, device=dev)
        a_t = torch.as_tensor(actions, device=dev)
        r_t = torch.as_tensor(rewards, device=dev)
        d_t = torch.as_tensor(done, device=dev)
        self.q.train()
        q = self.q(obs_t).gather(1, a_t[:, None]).squeeze(1)
        with torch.no_grad():
            best = self.q(next_t).argmax(1, keepdim=True)          # Double DQN: online selects
            next_q = self.target_q(next_t).gather(1, best).squeeze(1)  # target evaluates
            target = r_t + self.gamma * (1.0 - d_t) * next_q
        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _, ok = clip_grad_norm_safe(self.q.parameters(), 1.0)
        if ok:
            self.optimizer.step()
            with torch.no_grad():
                for p_t, p in zip(self.target_q.parameters(), self.q.parameters(), strict=True):
                    p_t.mul_(1.0 - self.tau).add_(p, alpha=self.tau)
        return float(loss.item())

    def save(self, path: Path, meta: dict) -> None:
        save_checkpoint(path, cpu_state_dict(self.q), meta)

    def load(self, path: Path) -> None:
        state, _ = load_checkpoint(path, device=self.device)
        self.q.load_state_dict(state)
        self.target_q.load_state_dict(state)


class WriterAgent(DoubleDQN):
    """Chooses one sentence among K candidates for the current slot."""

    def __init__(self, n_candidates: int, cand_dim: int, ctx_dim: int, hidden_dim: int, lr: float,
                 gamma: float, tau: float, batch_size: int, buffer_size: int, device="cpu") -> None:
        def net() -> CandidateDuelingQNet:
            return CandidateDuelingQNet(n_candidates, cand_dim, ctx_dim, hidden_dim)
        super().__init__(net(), net(), n_candidates, lr, gamma, tau, batch_size, buffer_size, device)


class EvaluatorAgent(DoubleDQN):
    """Accept (0) or send back for revision / reject (1) a draft."""

    def __init__(self, obs_dim: int, hidden_dim: int, lr: float, gamma: float, tau: float,
                 batch_size: int, buffer_size: int, device="cpu") -> None:
        super().__init__(DuelingQNet(obs_dim, 2, hidden_dim), DuelingQNet(obs_dim, 2, hidden_dim),
                         2, lr, gamma, tau, batch_size, buffer_size, device)


class EditorAgent:
    """Stochastic flag/pass policy trained with REINFORCE + learned baseline (contextual bandit).

    loss = -(r - V(s)) * log pi(a|s) + 0.5 * (V(s) - r)^2 - beta * H(pi(.|s)).
    The state-dependent baseline V(s) removes most of the variance that made plain REINFORCE
    collapse to "never flag" on rare defects. Data is on-policy: the buffer is cleared after
    every update, so the editor always learns from the writer's *current* behaviour
    (non-stationary, adversarial data).
    """

    def __init__(self, criterion: str, obs_dim: int, hidden_dim: int, lr: float, entropy_coef: float,
                 min_batch: int, epochs: int = 1, device="cpu") -> None:
        self.criterion = criterion
        self.device = torch.device(device)
        self.policy = BernoulliPolicy(obs_dim, hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.entropy_coef, self.min_batch, self.epochs = entropy_coef, min_batch, epochs
        self.learning = True
        self._obs: list[np.ndarray] = []
        self._act: list[np.ndarray] = []
        self._rew: list[np.ndarray] = []

    @torch.no_grad()
    def flag_probs(self, obs: np.ndarray) -> np.ndarray:
        self.policy.eval()
        logits = self.policy(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        return torch.sigmoid(logits).cpu().numpy()

    def act(self, obs: np.ndarray, explore: bool) -> tuple[np.ndarray, np.ndarray]:
        p = self.flag_probs(obs)
        flags = (np.random.random(len(p)) < p) if explore else (p > 0.5)
        return flags, p

    def store(self, obs: np.ndarray, flags: np.ndarray, rewards: np.ndarray) -> None:
        if self.learning and len(obs):
            self._obs.append(obs)
            self._act.append(flags.astype(np.float32))
            self._rew.append(rewards.astype(np.float32))

    def pending(self) -> int:
        return sum(len(o) for o in self._obs)

    def update(self) -> float | None:
        if not self.learning or self.pending() < self.min_batch:
            return None
        obs = torch.as_tensor(np.concatenate(self._obs), device=self.device)
        act = torch.as_tensor(np.concatenate(self._act), device=self.device)
        rew = torch.as_tensor(np.concatenate(self._rew), device=self.device)
        self._obs, self._act, self._rew = [], [], []
        self.policy.train()
        for _ in range(self.epochs):
            logits, value = self.policy.forward_with_value(obs)
            adv = rew - value.detach()
            logp = act * F.logsigmoid(logits) + (1 - act) * F.logsigmoid(-logits)
            p = torch.sigmoid(logits)
            entropy = -(p * F.logsigmoid(logits) + (1 - p) * F.logsigmoid(-logits))
            loss = (-(adv * logp).mean() + 0.5 * F.mse_loss(value, rew)
                    - self.entropy_coef * entropy.mean())
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_safe(self.policy.parameters(), 1.0)
            self.optimizer.step()
        return float(loss.item())

    def save(self, path: Path, meta: dict) -> None:
        save_checkpoint(path, cpu_state_dict(self.policy), meta)

    def load(self, path: Path) -> None:
        state, _ = load_checkpoint(path, device=self.device)
        self.policy.load_state_dict(state)
