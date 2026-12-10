import random
import numpy as np
import pytest
from pathlib import Path

from wardrl.config import WardConfig
from wardrl.env import WardEnv, ACTION_MASK_LEN
from wardrl.baselines import (
    heuristic_deadline_age, max_grant, random_baseline, make_random,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def cfg():
    return WardConfig.load(ROOT / "configs" / "synthetic_v0_stress.yaml")


def _initial_env(cfg):
    env = WardEnv(cfg, seed=0)
    _, info = env.reset()
    masks = {a: info[a]["action_mask"] for a in env.agents}
    return env, masks


def test_heuristic_returns_valid_actions(cfg):
    env, masks = _initial_env(cfg)
    obs = env._observe()
    acts = heuristic_deadline_age(obs, masks, env)
    assert set(acts.keys()) == set(env.agents)
    for a, (ru, pw, rc, ur) in acts.items():
        assert 0 <= ru < 4
        assert 0 <= pw < 4
        assert 0 <= rc < 16
        assert 0 <= ur < 3


def test_heuristic_uses_more_grants_when_alert_is_urgent(cfg):
    """With a long-pending alert, the heuristic must escalate the grant bin."""
    env = WardEnv(cfg, seed=0)
    env.reset()
    # Inject a stale alert on P5 (AP1)
    env.tracks[5].queue_alerts.append((999, env.time_us - 200_000,
                                        env.time_us + 1_000_000, 20, False))
    # Set the reported view so heuristic sees it (AP only sees reports)
    from wardrl.env import GatewayReport
    env.tracks[5].reported = GatewayReport(
        battery_j=0.5, queue_size_alerts=1, queue_size_routine=0,
        priority=2, valid=True)
    env.tracks[5].age_of_oldest_alert_us = 200_000
    obs = env._observe()
    masks = {a: {"action_mask": env._action_mask(a)} for a in env.agents}
    acts = heuristic_deadline_age(obs, masks, env)
    assert acts["ap1"][0] == 3, f"expected max grants on AP1, got {acts['ap1']}"


def test_max_grant_returns_constant_action(cfg):
    env, masks = _initial_env(cfg)
    obs = env._observe()
    acts = max_grant(obs, masks, env)
    assert acts == {"ap1": (3, 2, 0, 2), "ap2": (3, 2, 0, 2), "ap3": (3, 2, 0, 2)}


def test_random_returns_legal_action(cfg):
    env, masks = _initial_env(cfg)
    obs = env._observe()
    rng = random.Random(0)
    for _ in range(20):
        acts = random_baseline(obs, masks, env, rng)
        for a, (ru, pw, rc, ur) in acts.items():
            assert 0 <= ru < 4 and 0 <= pw < 4 and 0 <= rc < 16 and 0 <= ur < 3
            # Must respect the per-head mask
            assert masks[a][ru]
            assert masks[a][4 + pw]
            assert masks[a][8 + rc]
            assert masks[a][24 + ur]


def test_all_baselines_run_one_episode(cfg):
    """Smoke: each baseline completes 200 steps without crashing."""
    for fn in (heuristic_deadline_age, max_grant, make_random(0)):
        env = WardEnv(cfg, seed=0)
        obs, info = env.reset()
        masks = {a: info[a]["action_mask"] for a in env.agents}
        done = False
        steps = 0
        while not done and steps < 200:
            acts = fn(obs, masks, env)
            obs, r, terms, truncs, info = env.step(acts)
            masks = {a: info[a]["action_mask"] for a in env.agents}
            done = terms["ap1"] or truncs["ap1"]
            steps += 1
        assert steps == 200