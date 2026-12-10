import numpy as np
import pytest
from pathlib import Path
from wardrl.config import WardConfig
from wardrl.env import (
    WardEnv, OBS_DIM, ACTION_MASK_LEN, N_STREAMS,
    EPOCH_US,
)

ROOT = Path(__file__).resolve().parent.parent


def test_three_agents(cfg):
    env = WardEnv(cfg, seed=0)
    assert env.agents == ["ap1", "ap2", "ap3"]
    assert env.agent_to_ap == {"ap1": 1, "ap2": 2, "ap3": 3}


def test_obs_shape_and_mask_shape(cfg):
    env = WardEnv(cfg, seed=0)
    obs, info = env.reset()
    for a in env.agents:
        assert obs[a].shape == (OBS_DIM,)
        assert obs[a].dtype == np.float32
        assert info[a]["action_mask"].shape == (ACTION_MASK_LEN,)
        assert info[a]["action_mask"].dtype == bool


def test_reset_determinism(cfg):
    env1 = WardEnv(cfg, seed=42)
    env2 = WardEnv(cfg, seed=42)
    o1, i1 = env1.reset()
    o2, i2 = env2.reset()
    for a in env1.agents:
        assert np.allclose(o1[a], o2[a])
        assert np.array_equal(i1[a]["action_mask"], i2[a]["action_mask"])


def test_full_topology(cfg):
    env = WardEnv(cfg, seed=0)
    env.reset()
    total_gw = sum(len(v) for v in env.ap_to_pid.values())
    assert total_gw == 30
    assert len(env.panels) == 2
    assert N_STREAMS == 120


def test_action_effect_on_reward(cfg):
    env1 = WardEnv(cfg, seed=7)
    env2 = WardEnv(cfg, seed=7)
    env1.reset()
    env2.reset()
    total_r1 = 0.0
    total_r2 = 0.0
    a_low = {"ap1": (0, 0, 0, 0), "ap2": (0, 0, 0, 0), "ap3": (0, 0, 0, 0)}
    a_high = {"ap1": (3, 3, 0, 2), "ap2": (3, 3, 0, 2), "ap3": (3, 3, 0, 2)}
    for _ in range(40):
        _, r1, _, _, _ = env1.step(a_low)
        _, r2, _, _, _ = env2.step(a_high)
        total_r1 += r1["ap1"]
        total_r2 += r2["ap1"]
    assert total_r1 != total_r2


def test_routine_traffic_exists(cfg):
    env = WardEnv(cfg, seed=0)
    env.reset()
    a_noop = {"ap1": (0, 0, 0, 0), "ap2": (0, 0, 0, 0), "ap3": (0, 0, 0, 0)}
    for _ in range(10):
        env.step(a_noop)
    assert env.routine_generated > 0
    assert 30 <= env.routine_generated <= 250


def test_high_policy_serves_routine(cfg):
    env = WardEnv(cfg, seed=0)
    env.reset()
    a_high = {"ap1": (3, 3, 0, 2), "ap2": (3, 3, 0, 2), "ap3": (3, 3, 0, 2)}
    for _ in range(10):
        env.step(a_high)
    refreshed = sum(1 for sid in env.stream_last_delivered_us
                    if env.stream_last_delivered_us[sid] >= 0)
    assert refreshed > 0


def test_unobservable_truth_never_leaks(cfg):
    env = WardEnv(cfg, seed=0)
    env.reset()
    obs_before = env._observe()
    env._mutate_unobservable_truth()
    obs_after = env._observe()
    for a in env.agents:
        assert np.array_equal(obs_before[a], obs_after[a])


def test_delayed_truth_has_report_lag(cfg):
    env = WardEnv(cfg, seed=0)
    env.reset()
    obs_before = env._observe()
    env._mutate_delayed_truth()
    obs_after = env._observe()
    for a in env.agents:
        assert np.array_equal(obs_before[a], obs_after[a])

    a_noop = {"ap1": (0, 0, 0, 0), "ap2": (0, 0, 0, 0), "ap3": (0, 0, 0, 0)}
    env.step(a_noop)
    obs_step2, _, _, _, _ = env.step(a_noop)

    any_changed = any(
        not np.array_equal(obs_before[a], obs_step2[a]) for a in env.agents
    )
    assert any_changed


def test_before_notification_invariance(cfg):
    env1 = WardEnv(cfg, seed=3)
    env1.reset()
    env1.event_schedule = []

    env2 = WardEnv(cfg, seed=3)
    env2.reset()
    env2.event_schedule = [(500_000, 5, 20, False)]

    a_noop = {"ap1": (0, 0, 0, 0), "ap2": (0, 0, 0, 0), "ap3": (0, 0, 0, 0)}
    for _ in range(5):
        o1, _, _, _, _ = env1.step(a_noop)
        o2, _, _, _, _ = env2.step(a_noop)
    for a in env1.agents:
        assert np.array_equal(o1[a], o2[a])


def test_action_mask_ris_code(cfg):
    env = WardEnv(cfg, seed=0)
    env.reset()
    env.epoch = 0
    for a in env.agents:
        m = env._action_mask(a)
        ap_id = env.agent_to_ap[a]
        ris_part = m[8:8 + 16]
        if ap_id in (1, 2):
            assert ris_part[0] and ris_part[15]
        else:
            assert ris_part[0] and not ris_part[15]


def test_reset_seed_varies_events(cfg):
    env = WardEnv(cfg, seed=0)
    env.reset(seed=10)
    events_a = list(env.event_schedule)
    env.reset(seed=11)
    events_b = list(env.event_schedule)
    assert events_a != events_b


def test_reset_same_seed_same_events(cfg):
    env = WardEnv(cfg, seed=0)
    env.reset(seed=42)
    events_a = list(env.event_schedule)
    env.reset(seed=42)
    events_b = list(env.event_schedule)
    assert events_a == events_b


def test_reward_rewards_alert_service(cfg):
    ALERT_EPOCH = 20
    N_EPOCHS_LOCAL = 40
    a_max = {"ap1": (3, 3, 0, 2), "ap2": (3, 3, 0, 2), "ap3": (3, 3, 0, 2)}

    def run(with_alert: bool):
        env = WardEnv(cfg, seed=0)
        env.reset()
        if with_alert:
            env.event_schedule = [(ALERT_EPOCH * EPOCH_US, 5, 20, False)]
        else:
            env.event_schedule = []
        total_reward = 0.0
        served_total = 0
        alerts_total_final = 0
        for _ in range(N_EPOCHS_LOCAL):
            _, r, _, _, info = env.step(a_max)
            total_reward += r["ap1"]
            served_total += info["ap1"]["alerts_delivered_this_epoch"]
            alerts_total_final = info["ap1"]["alerts_total"]
        return total_reward, alerts_total_final, served_total

    r_serve, fired_with, served_with = run(True)
    r_miss, fired_without, served_without = run(False)

    assert fired_with >= 1
    assert served_with >= 1
    assert fired_without == 0
    assert served_without == 0
    assert r_serve > r_miss


def test_stress_benchmark_discriminative(cfg_stress):
    blocked_floor = float(cfg_stress.open.get("env_blocked_event_fraction", 0.0))

    a_min = {"ap1": (0, 2, 0, 0), "ap2": (0, 2, 0, 0), "ap3": (0, 2, 0, 0)}
    a_max = {"ap1": (3, 2, 0, 0), "ap2": (3, 2, 0, 0), "ap3": (3, 2, 0, 0)}

    seeds = [0, 1, 2]
    min_rates, max_rates = [], []

    for seed in seeds:
        for name, acts, rates in (("min", a_min, min_rates), ("max", a_max, max_rates)):
            env = WardEnv(cfg_stress, seed=seed)
            env.reset()
            while True:
                _, _, term, trunc, info = env.step(acts)
                if term["ap1"] or trunc["ap1"]:
                    break
            fired = info["ap1"]["alerts_total"]
            missed = info["ap1"]["alerts_missed"]
            assert fired > 0
            rates.append(missed / fired)

    avg_min = sum(min_rates) / len(min_rates)
    avg_max = sum(max_rates) / len(max_rates)
    gap = avg_min - avg_max

    assert avg_max <= blocked_floor + 0.10
    assert avg_min >= blocked_floor + 0.15
    assert gap >= 0.10


def test_lyapunov_z_grows_under_sustained_staleness(cfg):
    """Per-stream Z must grow when all streams are stale for multiple epochs."""
    env = WardEnv(cfg, seed=0)
    env.reset()
    a_noop = {"ap1": (0, 0, 0, 0), "ap2": (0, 0, 0, 0), "ap3": (0, 0, 0, 0)}
    for _ in range(20):
        env.step(a_noop)
    mean_z = sum(env.lyapunov_z) / N_STREAMS
    assert mean_z > 0.5, (
        f"Lyapunov Z did not grow under sustained staleness: mean_z={mean_z:.3f}"
    )
    assert max(env.lyapunov_z) <= env._lyapunov_z_max + 1e-9


def test_lyapunov_penalty_mechanism(cfg):
    """The Lyapunov cost is Z*(v-delta). Tests both regimes:

    - v=1 (stale): high Z must LOWER reward (positive cost, constraint bites).
    - v=0 (fresh):  high Z must NOT lower reward (negative cost; correct DPP
      behavior that rewards recovery from prior over-budget history).

    Round-1 test asserted only the first regime but at v=0, where high Z is
    supposed to reward, not penalize. This test pins both.
    """
    a_noop = {"ap1": (0, 0, 0, 0), "ap2": (0, 0, 0, 0), "ap3": (0, 0, 0, 0)}

    # --- Regime 1: streams stale (v=1), high Z penalizes ---
    env1 = WardEnv(cfg, seed=0); env1.reset()
    env2 = WardEnv(cfg, seed=0); env2.reset()
    for _ in range(15):
        env1.step(a_noop)
        env2.step(a_noop)
    for i in range(N_STREAMS):
        env1.lyapunov_z[i] = 0.0
        env2.lyapunov_z[i] = 10.0
    _, r1, _, _, _ = env1.step(a_noop)
    _, r2, _, _, _ = env2.step(a_noop)
    assert r2["ap1"] < r1["ap1"], (
        f"stale streams (v=1): high Z must lower reward. "
        f"r1(Z=0)={r1['ap1']:.4f} r2(Z=10)={r2['ap1']:.4f}"
    )

    # --- Regime 2: streams fresh (v=0), high Z rewards (DPP recovery) ---
    env3 = WardEnv(cfg, seed=0); env3.reset()
    env4 = WardEnv(cfg, seed=0); env4.reset()
    for i in range(N_STREAMS):
        env3.lyapunov_z[i] = 0.0
        env4.lyapunov_z[i] = 10.0
    _, r3, _, _, _ = env3.step(a_noop)
    _, r4, _, _, _ = env4.step(a_noop)
    assert r4["ap1"] >= r3["ap1"], (
        f"fresh streams (v=0): high Z must NOT lower reward (DPP rewards "
        f"recovery). r3(Z=0)={r3['ap1']:.4f} r4(Z=10)={r4['ap1']:.4f}"
    )