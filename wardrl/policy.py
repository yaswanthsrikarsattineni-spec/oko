"""Recurrent actor + centralised critic for the 3-AP ward."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class Actor(nn.Module):
    def __init__(self, obs_dim: int = 89, action_dims=(4, 4, 16, 3), hidden: int = 32):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dims = action_dims
        self.hidden = hidden
        self.fc = nn.Linear(obs_dim, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.heads = nn.ModuleList([nn.Linear(hidden, d) for d in action_dims])

    def init_hidden(self, batch: int = 1, device=None):
        return torch.zeros(batch, self.hidden, device=device or "cpu")

    def forward(self, obs: torch.Tensor, hidden=None, masks=None):
        """
        obs: (batch, obs_dim)
        hidden: (batch, hidden) or None
        masks: dict head_idx -> (batch, head_dim) bool, True = allowed
        Returns: list of logits tensors, new hidden, dict of sampled/None
        """
        x = torch.relu(self.fc(obs))
        h = self.gru(x, hidden) if hidden is not None else self.gru(x)
        logits = []
        for i, head in enumerate(self.heads):
            l = head(h)
            if masks is not None and i in masks:
                m = masks[i]
                l = l.masked_fill(~m, float("-inf"))
            logits.append(l)
        return logits, h

    def sample(self, obs, hidden=None, masks=None):
        logits, h = self.forward(obs, hidden, masks)
        actions = []
        log_probs = torch.zeros(obs.shape[0], device=obs.device)
        entropies = torch.zeros(obs.shape[0], device=obs.device)
        for i, l in enumerate(logits):
            # If all masked (shouldn't happen), force index 0
            all_masked = torch.all(l == float("-inf"), dim=-1, keepdim=True)
            l = torch.where(all_masked, torch.zeros_like(l), l)
            dist = torch.distributions.Categorical(logits=l)
            a = dist.sample()
            actions.append(a)
            log_probs = log_probs + dist.log_prob(a)
            entropies = entropies + dist.entropy()
        return actions, log_probs, entropies, h

    def evaluate(self, obs, actions, hidden=None, masks=None):
        logits, h = self.forward(obs, hidden, masks)
        log_probs = torch.zeros(obs.shape[0], device=obs.device)
        entropies = torch.zeros(obs.shape[0], device=obs.device)
        for i, l in enumerate(logits):
            all_masked = torch.all(l == float("-inf"), dim=-1, keepdim=True)
            l = torch.where(all_masked, torch.zeros_like(l), l)
            dist = torch.distributions.Categorical(logits=l)
            log_probs = log_probs + dist.log_prob(actions[i])
            entropies = entropies + dist.entropy()
        return log_probs, entropies, h


class Critic(nn.Module):
    def __init__(self, n_agents: int = 3, obs_dim: int = 89, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_agents * obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs_all: torch.Tensor) -> torch.Tensor:
        return self.net(obs_all).squeeze(-1)


def masks_to_tensors(masks_per_agent: dict, device):
    """Build per-head mask tensors for one batch of one agent.

    masks_per_agent: dict agent_name -> np.ndarray (27,) bool
    Returns: dict head_idx -> (1, head_dim) bool tensor
    """
    out = {}
    head_sizes = (4, 4, 16, 3)
    for agent_name, m in masks_per_agent.items():
        parts = []
        idx = 0
        for i, d in enumerate(head_sizes):
            parts.append(m[idx:idx + d])
            idx += d
        out[agent_name] = {
            i: torch.as_tensor(parts[i], device=device).unsqueeze(0)
            for i in range(len(head_sizes))
        }
    return out