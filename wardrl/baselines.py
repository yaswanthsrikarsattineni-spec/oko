"""Hand-coded baseline policies for evaluation.

Every baseline reads ONLY information the AP sees: the reported gateway state
(`track.reported`, one-epoch lag) and the action mask. No truth peeking. The
max-grant baseline ignores observation and returns a constant — that is its
point: it is the ceiling of "serve alerts at max priority, no learning".
"""
from __future__ import annotations
import random
from typing import Callable
import numpy as np


ActionFn = Callable[[dict, dict, "object"], dict]


def heuristic_deadline_age(obs: dict, masks: dict, env) -> dict:
    """Deadline/age-aware heuristic.

    Per AP, based on the *reported* alert state (not truth):
      - oldest alert age > 100 ms  -> grants bin 3 (8/epoch)
      - any alert pending          -> grants bin 2 (4/epoch)
      - else                       -> grants bin 1 (2/epoch)
    Power bin 2 (moderate charging). RIS code 0. Urgency 2 if any alert
    pending, 1 otherwise (so routine still flows when idle).
    """
    actions = {}
    for agent_name, ap_id in env.agent_to_ap.items():
        max_age_us = 0
        any_alert = False
        for pid in env.ap_to_pid[ap_id]:
            r = env.tracks[pid].reported
            if r is None:
                continue
            if r.queue_size_alerts > 0:
                any_alert = True
                # Use track's reported-age proxy (set by env when serving)
                a = env.tracks[pid].age_of_oldest_alert_us
                if a > max_age_us:
                    max_age_us = a
        ru_t = 3 if max_age_us > 100_000 else (2 if any_alert else 1)
        actions[agent_name] = (ru_t, 2, 0, 2 if any_alert else 1)
    return actions


def max_grant(obs: dict, masks: dict, env) -> dict:
    """Constant policy: 8 grants, moderate power, code 0, urgency 2.

    Baseline ceiling: serve alerts at max priority, never learn. If the learned
    policy cannot beat this on miss rate, coordination has no headroom here.
    """
    return {a: (3, 2, 0, 2) for a in env.agents}


def random_baseline(obs: dict, masks: dict, env, rng: random.Random = None) -> dict:
    """Uniform legal action per AP, reseeded per episode for paired comparison."""
    if rng is None:
        rng = random.Random(0)
    actions = {}
    for agent_name in env.agents:
        m = masks[agent_name]
        ru_t = rng.choice([i for i in range(4) if m[i]])
        power_bin = rng.choice([i for i in range(4) if m[4 + i]])
        ris_code = rng.choice([i for i in range(16) if m[8 + i]])
        urgency = rng.choice([i for i in range(3) if m[24 + i]])
        actions[agent_name] = (ru_t, power_bin, ris_code, urgency)
    return actions


def make_random(seed: int) -> ActionFn:
    rng = random.Random(seed)
    def _fn(obs, masks, env):
        return random_baseline(obs, masks, env, rng)
    _fn.__name__ = "random"
    return _fn