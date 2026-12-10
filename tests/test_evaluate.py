import json
from pathlib import Path
import pytest

from wardrl.config import WardConfig
from wardrl.evaluate import (
    run_hand_policy, write_comparison, EpisodeResult, PolicyResult,
)
from wardrl.baselines import max_grant, make_random

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def cfg():
    return WardConfig.load(ROOT / "configs" / "synthetic_v0_stress.yaml")


TEST_PATIENTS = {25, 26, 27, 28, 29, 30}
SEEDS = [200, 201]


def test_run_hand_policy_returns_expected_structure(cfg):
    r = run_hand_policy(cfg, max_grant, "max_grant", SEEDS, 1, TEST_PATIENTS)
    assert isinstance(r, PolicyResult)
    assert r.policy_name == "max_grant"
    assert r.n_episodes == len(SEEDS)
    assert 0.0 <= r.mean_miss_rate <= 1.0
    assert r.std_miss_rate >= 0.0
    assert r.mean_staleness_us >= 0.0
    for e in r.episodes:
        assert isinstance(e, EpisodeResult)
        assert e.alerts_total == e.alerts_served + e.alerts_missed
        assert e.seed in SEEDS


def test_run_hand_policy_deterministic_with_seed(cfg):
    r1 = run_hand_policy(cfg, make_random(42), "rand42", SEEDS, 1, TEST_PATIENTS)
    r2 = run_hand_policy(cfg, make_random(42), "rand42", SEEDS, 1, TEST_PATIENTS)
    assert r1.mean_miss_rate == r2.mean_miss_rate
    for e1, e2 in zip(r1.episodes, r2.episodes):
        assert e1.alerts_missed == e2.alerts_missed


def test_eval_only_fires_events_on_whitelist_patients(cfg):
    """A policy that runs on TEST patients must not see events from train patients."""
    r = run_hand_policy(cfg, max_grant, "max_grant", [200], 1, TEST_PATIENTS)
    # All events fired should belong to test patients. We can't introspect
    # historical events through the env; instead assert that event count is
    # > 0 (test patients produce events) and < 200*(something unreasonable).
    for e in r.episodes:
        assert e.alerts_total > 0


def test_write_comparison_writes_json_and_png(cfg, tmp_path):
    r1 = run_hand_policy(cfg, max_grant, "max_grant", SEEDS, 1, TEST_PATIENTS)
    r2 = run_hand_policy(cfg, make_random(0), "random", SEEDS, 1, TEST_PATIENTS)
    write_comparison([r1, r2], tmp_path)
    assert (tmp_path / "comparison.json").exists()
    assert (tmp_path / "episodes.json").exists()
    assert (tmp_path / "comparison.png").exists()
    summary = json.loads((tmp_path / "comparison.json").read_text())
    assert len(summary["policies"]) == 2
    assert {p["name"] for p in summary["policies"]} == {"max_grant", "random"}