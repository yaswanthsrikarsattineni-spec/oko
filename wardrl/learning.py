"""Constrained MAPPO training core.

Independent-actor variant: set shared_actor=False; actors are still on the GPU but
not weight-tied. Fully independent variant (same actor capacity, no critic
coupling) also supported via `independent=True`.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .policy import Actor, Critic


@dataclass
class MAPPOConfig:
    obs_dim: int = 89
    n_agents: int = 3
    action_dims: tuple = (4, 4, 16, 3)
    actor_hidden: int = 32
    critic_hidden: int = 64
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    shared_actor: bool = True
    independent: bool = False       # if True, no centralised critic
    # Lyapunov
    staleness_budget_us: float = 500_000.0
    lyapunov_lr: float = 1e-3        # dual ascent step for Z
    lyapunov_weight: float = 1.0


class VirtualQueue:
    """Z_next = max(0, Z_now + v - delta), where v is fraction of interval above budget."""

    def __init__(self, n_streams: int = 120, budget_us: float = 500_000.0, delta: float = 0.1):
        self.n = n_streams
        self.budget_us = budget_us
        self.delta = delta
        self.z = [0.0] * n_streams

    def update(self, ages_us: list) -> float:
        """One interval: update z, return the dual penalty sum_i Z_i * (v_i - delta)."""
        penalty = 0.0
        for i, age in enumerate(ages_us):
            v = 1.0 if age > self.budget_us else 0.0
            self.z[i] = max(0.0, self.z[i] + v - self.delta)
            penalty += self.z[i] * (v - self.delta)
        return penalty


class Rollout:
    def __init__(self):
        self.obs = []          # list of dicts (agent -> (obs_dim,))
        self.actions = []      # list of dicts (agent -> tuple of 4 ints)
        self.log_probs = []    # list of dicts (agent -> float)
        self.rewards = []      # list of float (team reward)
        self.dones = []        # list of bool
        self.values = []       # list of float (team value)
        self.masks = []        # list of dicts (agent -> np.ndarray 27 bool)

    def __len__(self):
        return len(self.obs)


class MAPPOTrainer:
    def __init__(self, cfg: MAPPOConfig, device: str = "cpu", seed: int = 0):
        self.cfg = cfg
        self.device = torch.device(device)
        torch.manual_seed(seed)

        if cfg.shared_actor:
            self.actor = Actor(cfg.obs_dim, cfg.action_dims, cfg.actor_hidden).to(self.device)
            self.actors = {a: self.actor for a in ("ap1", "ap2", "ap3")}
        else:
            self.actors = {
                a: Actor(cfg.obs_dim, cfg.action_dims, cfg.actor_hidden).to(self.device)
                for a in ("ap1", "ap2", "ap3")
            }
            self.actor = None  # not used

        if cfg.independent:
            self.critics = {
                a: Critic(1, cfg.obs_dim, cfg.critic_hidden).to(self.device)
                for a in ("ap1", "ap2", "ap3")
            }
            self.critic = None
        else:
            self.critic = Critic(cfg.n_agents, cfg.obs_dim, cfg.critic_hidden).to(self.device)
            self.critics = {a: self.critic for a in ("ap1", "ap2", "ap3")}

        # Single optimizer over all trainable params
        params = list(self.actors["ap1"].parameters()) if cfg.shared_actor else []
        if not cfg.shared_actor:
            for a in ("ap1", "ap2", "ap3"):
                params.extend(self.actors[a].parameters())
        if cfg.independent:
            for a in ("ap1", "ap2", "ap3"):
                params.extend(self.critics[a].parameters())
        else:
            params.extend(self.critic.parameters())
        self.opt = torch.optim.Adam(params, lr=cfg.lr)

        self.queue = VirtualQueue(n_streams=120, budget_us=cfg.staleness_budget_us)
        self.hiddens = {a: None for a in ("ap1", "ap2", "ap3")}

    def reset_hiddens(self):
        for a in self.actors:
            actor = self.actors[a]
            self.hiddens[a] = actor.init_hidden(1, self.device)

    # ---------- rollout ----------

    def act(self, obs_dict: dict, masks_dict: dict) -> tuple:
        """
        obs_dict: agent -> np.ndarray (89,)
        masks_dict: agent -> dict head_idx -> (1, head_dim) bool tensor
        Returns: actions_dict agent -> tuple[int,int,int,int], log_probs_dict agent -> float
        """
        actions = {}
        log_probs = {}
        for a, actor in self.actors.items():
            obs_t = torch.as_tensor(obs_dict[a], dtype=torch.float32, device=self.device).unsqueeze(0)
            m = masks_dict[a]
            sample_actions, lp, _, h = actor.sample(obs_t, self.hiddens[a], m)
            self.hiddens[a] = h
            actions[a] = tuple(int(x.item()) for x in sample_actions)
            log_probs[a] = float(lp.item())
        return actions, log_probs

    def value(self, obs_dict: dict) -> float:
        if self.cfg.independent:
            v = 0.0
            for a in ("ap1", "ap2", "ap3"):
                obs_t = torch.as_tensor(obs_dict[a], dtype=torch.float32, device=self.device).unsqueeze(0)
                v += float(self.critics[a](obs_t).item()) / 3.0
            return v
        cat = torch.cat([torch.as_tensor(obs_dict[a], dtype=torch.float32, device=self.device) for a in ("ap1", "ap2", "ap3")]).unsqueeze(0)
        return float(self.critic(cat).item())

    # ---------- update ----------

    def update(self, rollout: Rollout, minibatch_size: int = 16, epochs: int = 2) -> dict:
        T = len(rollout)
        if T == 0:
            return {"loss": 0.0, "updates": 0}

        # Compute returns and GAE
        rewards = torch.tensor(rollout.rewards, dtype=torch.float32, device=self.device)
        values = torch.tensor(rollout.values, dtype=torch.float32, device=self.device)
        dones = torch.tensor(rollout.dones, dtype=torch.float32, device=self.device)
        adv = torch.zeros(T, device=self.device)
        last_gae = 0.0
        next_value = 0.0
        for t in reversed(range(T)):
            if t == T - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            delta = rewards[t] + self.cfg.gamma * next_val * (1.0 - dones[t]) - values[t]
            last_gae = delta + self.cfg.gamma * self.cfg.lam * (1.0 - dones[t]) * last_gae
            adv[t] = last_gae
        returns = adv + values

        # Normalize
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n_updates = 0
        total_loss = 0.0
        idx_all = torch.arange(T, device=self.device)
        for _epoch in range(epochs):
            perm = idx_all[torch.randperm(T, device=self.device)]
            for start in range(0, T, minibatch_size):
                idx = perm[start:start + minibatch_size]
                if len(idx) == 0:
                    continue
                self.opt.zero_grad()
                loss = self._loss_batch(rollout, idx, adv, returns)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for g in self.opt.param_groups for p in g["params"]],
                    self.cfg.max_grad_norm,
                )
                self.opt.step()
                n_updates += 1
                total_loss += float(loss.item())
        return {"loss": total_loss / max(1, n_updates), "updates": n_updates}

    def _loss_batch(self, rollout, idx, adv, returns):
        idx_list = idx.tolist()
        # Build per-agent tensors
        obs_a = {a: torch.stack([torch.as_tensor(rollout.obs[i][a], dtype=torch.float32, device=self.device) for i in idx_list]) for a in ("ap1", "ap2", "ap3")}
        act_a = {a: [torch.tensor([rollout.actions[i][a][h] for i in idx_list], device=self.device) for h in range(4)] for a in ("ap1", "ap2", "ap3")}
        old_lp_a = {a: torch.tensor([rollout.log_probs[i][a] for i in idx_list], dtype=torch.float32, device=self.device) for a in ("ap1", "ap2", "ap3")}

        # Central state
        if self.cfg.independent:
            value_preds = []
            for a in ("ap1", "ap2", "ap3"):
                v = self.critics[a](obs_a[a])
                value_preds.append(v)
            value_pred = torch.stack(value_preds, dim=0).mean(dim=0)
        else:
            cat = torch.cat([obs_a["ap1"], obs_a["ap2"], obs_a["ap3"]], dim=-1)
            value_pred = self.critic(cat)

        adv_b = adv[idx]
        ret_b = returns[idx]
        val_loss = F.mse_loss(value_pred, ret_b)

        pg_loss = torch.tensor(0.0, device=self.device)
        entropy_bonus = torch.tensor(0.0, device=self.device)
        for a, actor in self.actors.items():
            # Rebuild masks for this minibatch
            masks = {h: torch.stack([torch.as_tensor(rollout.masks[i][a][h], dtype=torch.bool, device=self.device) for i in idx_list]) for h in range(4)}
            new_lp, ent, _ = actor.evaluate(obs_a[a], act_a[a], None, masks)
            ratio = torch.exp(new_lp - old_lp_a[a])
            surr1 = ratio * adv_b
            surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_b
            pg_loss = pg_loss + (-torch.min(surr1, surr2).mean()) / 3.0
            entropy_bonus = entropy_bonus + ent.mean() / 3.0

        total = pg_loss + self.cfg.value_coef * val_loss - self.cfg.entropy_coef * entropy_bonus
        return total

    # ---------- save / load ----------

    def state_dict(self) -> dict:
        out = {"opt": self.opt.state_dict(),
               "queue_z": list(self.queue.z)}
        if self.cfg.shared_actor:
            out["actor"] = self.actor.state_dict()
        else:
            for a in ("ap1", "ap2", "ap3"):
                out[f"actor_{a}"] = self.actors[a].state_dict()
        if self.cfg.independent:
            for a in ("ap1", "ap2", "ap3"):
                out[f"critic_{a}"] = self.critics[a].state_dict()
        else:
            out["critic"] = self.critic.state_dict()
        return out

    def load_state_dict(self, sd: dict) -> None:
        self.opt.load_state_dict(sd["opt"])
        self.queue.z = list(sd["queue_z"])
        if self.cfg.shared_actor:
            self.actor.load_state_dict(sd["actor"])
        else:
            for a in ("ap1", "ap2", "ap3"):
                self.actors[a].load_state_dict(sd[f"actor_{a}"])
        if self.cfg.independent:
            for a in ("ap1", "ap2", "ap3"):
                self.critics[a].load_state_dict(sd[f"critic_{a}"])
        else:
            self.critic.load_state_dict(sd["critic"])