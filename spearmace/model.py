"""Actor-critic with factored, masked action heads.

Heads are sampled in order. The attack head is conditioned on the slot sampled in the
same step (its input includes the slot one-hot, and its mask comes from a per-slot
table), so "swap to mace and hit this tick" is a single, correctly masked decision.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e8  # logit for invalid actions (Huang & Ontanon 2022)


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, logits, torch.full_like(logits, NEG))


def masked_entropy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=-1)
    p = logp.exp()
    return -torch.where(mask, p * logp, torch.zeros_like(p)).sum(-1)


class Agent(nn.Module):
    def __init__(self, obs_dim: int, nvec: list[int], hidden: int = 256, slot_head: int = 0, attack_head: int = 1):
        super().__init__()
        self.nvec = list(nvec)
        self.n_slot = self.nvec[slot_head]
        self.slot_head, self.attack_head = slot_head, attack_head
        self.obs_dim = obs_dim
        self.trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.heads = nn.ModuleList([
            layer_init(nn.Linear(hidden + (self.n_slot if k == attack_head else 0), n), std=0.01)
            for k, n in enumerate(self.nvec)
        ])
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.obs_mean) / self.obs_std

    def split_mask(self, mask: torch.Tensor):
        out, i = [], 0
        for n in self.nvec:
            out.append(mask[:, i:i + n])
            i += n
        table = mask[:, i:].reshape(mask.shape[0], self.n_slot, 2)
        return out, table

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self.norm(x)).squeeze(-1)

    def head_logits(self, x: torch.Tensor, mask: torch.Tensor, slot_action: torch.Tensor | None = None):
        """Return masked logits per head. If slot_action is None the slot is sampled first."""
        h = self.trunk(self.norm(x))
        head_masks, table = self.split_mask(mask)
        logits = [None] * len(self.nvec)
        masks = [None] * len(self.nvec)
        for k in range(len(self.nvec)):
            if k == self.attack_head:
                continue
            logits[k] = masked_logits(self.heads[k](h), head_masks[k])
            masks[k] = head_masks[k]
        return h, logits, masks, table

    def get_action_and_value(self, x: torch.Tensor, mask: torch.Tensor, action: torch.Tensor | None = None,
                             deterministic: bool = False):
        mask = mask.bool()
        h, logits, masks, table = self.head_logits(x, mask)
        B = x.shape[0]
        acts = torch.zeros(B, len(self.nvec), dtype=torch.long, device=x.device)
        logp = torch.zeros(B, device=x.device)
        ent = torch.zeros(B, device=x.device)

        def pick(k, lg, m):
            if action is not None:
                a = action[:, k].long()
            elif deterministic:
                a = lg.argmax(-1)
            else:
                a = torch.distributions.Categorical(logits=lg).sample()
            lp = F.log_softmax(lg, -1).gather(1, a[:, None]).squeeze(1)
            return a, lp, masked_entropy(lg, m)

        # slot first
        k = self.slot_head
        a, lp, e = pick(k, logits[k], masks[k])
        acts[:, k], logp, ent = a, logp + lp, ent + e
        # attack, conditioned on the chosen slot
        k = self.attack_head
        slot_oh = F.one_hot(acts[:, self.slot_head], self.n_slot).float()
        am = table[torch.arange(B, device=x.device), acts[:, self.slot_head]]
        al = masked_logits(self.heads[k](torch.cat([h, slot_oh], -1)), am)
        a, lp, e = pick(k, al, am)
        acts[:, k], logp, ent = a, logp + lp, ent + e
        # the rest are independent given the state
        for k in range(len(self.nvec)):
            if k in (self.slot_head, self.attack_head):
                continue
            a, lp, e = pick(k, logits[k], masks[k])
            acts[:, k], logp, ent = a, logp + lp, ent + e
        return acts, logp, ent, self.get_value(x)

    def set_obs_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.obs_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.obs_std.copy_(torch.as_tensor(np.maximum(std, 1e-3), dtype=torch.float32))


def save_checkpoint(path, agent: Agent, meta: dict) -> None:
    torch.save({"model": agent.state_dict(), "obs_dim": agent.obs_dim, "nvec": agent.nvec, "meta": meta}, path)


def load_checkpoint(path, device="cpu") -> tuple[Agent, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    agent = Agent(ck["obs_dim"], ck["nvec"]).to(device)
    agent.load_state_dict(ck["model"])
    return agent, ck.get("meta", {})
