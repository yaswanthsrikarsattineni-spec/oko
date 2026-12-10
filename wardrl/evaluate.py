"""Evaluation harness.

Runs a policy on held-out patients (default: 25-30) and seeds (200-202)
defined in splits.yaml's eval section. Reports per-episode metrics and an
aggregated comparison, plus a PNG. Uses CPU by default.
"""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional
import numpy as np
import torch

from .config import WardConfig
from .env import WardEnv, OBS_DIM, N_STREAMS
from .learning import MAPPOConfig
from .policy import Actor


@dataclass
class EpisodeResult:
    policy_name: str
    seed: int
    episode_idx: int
    alerts_total: int
    alerts_served: int
    alerts_missed: int
    miss_rate: float
    staleness_mean_us: float
    energy_spent_j: float
    energy_harvested_j: float
    steps: int


@dataclass
class PolicyResult:
    policy_name: str
    n_episodes: int
    episodes: list
    mean_miss_rate: float
    std_miss_rate: float
    mean_staleness_us: float
    std_staleness_us: float
    mean_energy_spent_j: float


def _episode(env: WardEnv, policy_fn: Callable, seed: int, episode_idx: int,
             policy_name: str) -> EpisodeResult:
    env.reset(seed=seed * 1000 + episode_idx)
    obs = env._observe()
    masks = {a: {"action_mask": env._action_mask(a)} for a in env.agents}
    steps = 0
    done = False
    info = {a: {"alerts_total": 0, "alerts_missed": 0,
                "staleness_mean_us": 0.0, "energy_spent_j": 0.0,
                "energy_harvested_j": 0.0} for a in env.agents}
    while not done:
        actions = policy_fn(obs, {a: masks[a]["action_mask"] for a in env.agents}, env)
        obs, rewards, terms, truncs, info = env.step(actions)
        done = terms["ap1"] or truncs["ap1"]
        steps += 1
    total = info["ap1"]["alerts_total"]
    missed = info["ap1"]["alerts_missed"]
    served = total - missed
    return EpisodeResult(
        policy_name=policy_name,
        seed=seed, episode_idx=episode_idx,
        alerts_total=total, alerts_served=served, alerts_missed=missed,
        miss_rate=(missed / total) if total else 0.0,
        staleness_mean_us=info["ap1"]["staleness_mean_us"],
        energy_spent_j=info["ap1"]["energy_spent_j"],
        energy_harvested_j=info["ap1"]["energy_harvested_j"],
        steps=steps,
    )


def _aggregate(policy_name: str, episodes: list) -> PolicyResult:
    mr = [e.miss_rate for e in episodes]
    st = [e.staleness_mean_us for e in episodes]
    en = [e.energy_spent_j for e in episodes]
    return PolicyResult(
        policy_name=policy_name,
        n_episodes=len(episodes),
        episodes=episodes,
        mean_miss_rate=float(np.mean(mr)) if mr else 0.0,
        std_miss_rate=float(np.std(mr)) if mr else 0.0,
        mean_staleness_us=float(np.mean(st)) if st else 0.0,
        std_staleness_us=float(np.std(st)) if st else 0.0,
        mean_energy_spent_j=float(np.mean(en)) if en else 0.0,
    )


def run_hand_policy(cfg, policy_fn: Callable, name: str, seeds: list,
                    episodes_per_seed: int, patients: set) -> PolicyResult:
    env = WardEnv(cfg, seed=seeds[0], patient_whitelist=patients)
    episodes = []
    for seed in seeds:
        for ep_idx in range(episodes_per_seed):
            episodes.append(_episode(env, policy_fn, seed, ep_idx, name))
    return _aggregate(name, episodes)


def _load_actor(ckpt_path: Path, device: str) -> tuple:
    """Return (actor_or_dict, shared: bool)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model"]
    mcfg = MAPPOConfig()
    if "actor" in state:
        actor = Actor(mcfg.obs_dim, mcfg.action_dims, mcfg.actor_hidden).to(device)
        actor.load_state_dict(state["actor"])
        actor.eval()
        return actor, True
    actors = {}
    for a in ("ap1", "ap2", "ap3"):
        actor = Actor(mcfg.obs_dim, mcfg.action_dims, mcfg.actor_hidden).to(device)
        actor.load_state_dict(state[f"actor_{a}"])
        actor.eval()
        actors[a] = actor
    return actors, False


def run_checkpoint(cfg, ckpt_path: Path, name: str, seeds: list,
                   episodes_per_seed: int, patients: set,
                   device: str = "cpu") -> PolicyResult:
    mcfg = MAPPOConfig()
    actor_or_actors, shared = _load_actor(ckpt_path, device)
    env = WardEnv(cfg, seed=seeds[0], patient_whitelist=patients)
    episodes = []

    with torch.no_grad():
        for seed in seeds:
            for ep_idx in range(episodes_per_seed):
                env.reset(seed=seed * 1000 + ep_idx)
                obs = env._observe()
                info_local = {a: {"action_mask": env._action_mask(a)} for a in env.agents}
                if shared:
                    hiddens = {a: actor_or_actors.init_hidden(1, device) for a in env.agents}
                else:
                    hiddens = {a: actor_or_actors[a].init_hidden(1, device) for a in env.agents}

                steps = 0
                done = False
                info = {a: {"alerts_total": 0, "alerts_missed": 0,
                            "staleness_mean_us": 0.0, "energy_spent_j": 0.0,
                            "energy_harvested_j": 0.0} for a in env.agents}
                while not done:
                    actions = {}
                    for a in env.agents:
                        m = info_local[a]["action_mask"]
                        masks_t = {
                            i: torch.as_tensor(
                                m[sum(mcfg.action_dims[:i]):sum(mcfg.action_dims[:i+1])],
                                dtype=torch.bool, device=device).unsqueeze(0)
                            for i in range(4)
                        }
                        obs_t = torch.as_tensor(obs[a], dtype=torch.float32,
                                                 device=device).unsqueeze(0)
                        actor = actor_or_actors if shared else actor_or_actors[a]
                        logits, h_new = actor(obs_t, hiddens[a], masks_t)
                        hiddens[a] = h_new
                        actions[a] = tuple(int(l.argmax(dim=-1).item()) for l in logits)

                    obs, rewards, terms, truncs, info = env.step(actions)
                    info_local = {a: {"action_mask": env._action_mask(a)} for a in env.agents}
                    done = terms["ap1"] or truncs["ap1"]
                    steps += 1

                total = info["ap1"]["alerts_total"]
                missed = info["ap1"]["alerts_missed"]
                episodes.append(EpisodeResult(
                    policy_name=name,
                    seed=seed, episode_idx=ep_idx,
                    alerts_total=total,
                    alerts_served=total - missed,
                    alerts_missed=missed,
                    miss_rate=(missed / total) if total else 0.0,
                    staleness_mean_us=info["ap1"]["staleness_mean_us"],
                    energy_spent_j=info["ap1"]["energy_spent_j"],
                    energy_harvested_j=info["ap1"]["energy_harvested_j"],
                    steps=steps,
                ))
    return _aggregate(name, episodes)


def write_comparison(results: list, out_dir: Path, extra_meta: Optional[dict] = None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "policies": [
            {
                "name": r.policy_name,
                "n_episodes": r.n_episodes,
                "mean_miss_rate": r.mean_miss_rate,
                "std_miss_rate": r.std_miss_rate,
                "mean_staleness_us": r.mean_staleness_us,
                "std_staleness_us": r.std_staleness_us,
                "mean_energy_spent_j": r.mean_energy_spent_j,
            }
            for r in results
        ],
        "extra": extra_meta or {},
    }
    (out_dir / "comparison.json").write_text(json.dumps(summary, indent=2))
    per_ep = {r.policy_name: [asdict(e) for e in r.episodes] for r in results}
    (out_dir / "episodes.json").write_text(json.dumps(per_ep, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        names = [r.policy_name for r in results]
        x = np.arange(len(names))
        miss = [r.mean_miss_rate * 100 for r in results]
        miss_std = [r.std_miss_rate * 100 for r in results]
        axes[0].bar(x, miss, yerr=miss_std, capsize=5, color="steelblue")
        axes[0].axhline(20.0, color="red", linestyle="--", label="blockage floor (20%)")
        axes[0].axhline(21.7, color="orange", linestyle="--", label="max-grant hand ceiling (21.7%)")
        axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=20)
        axes[0].set_ylabel("alert miss rate (%)")
        axes[0].set_title("Primary metric: fraction of alerts missed")
        axes[0].legend(fontsize=8)

        stale = [r.mean_staleness_us / 1000 for r in results]
        stale_std = [r.std_staleness_us / 1000 for r in results]
        axes[1].bar(x, stale, yerr=stale_std, capsize=5, color="coral")
        axes[1].axhline(500, color="red", linestyle="--", label="staleness budget (500 ms)")
        axes[1].set_xticks(x); axes[1].set_xticklabels(names, rotation=20)
        axes[1].set_ylabel("mean stream staleness (ms)")
        axes[1].set_title("Constraint metric")
        axes[1].legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(out_dir / "comparison.png", dpi=150)
        fig.savefig(out_dir / "comparison.pdf")
        plt.close(fig)
    except ImportError:
        pass

    return summary