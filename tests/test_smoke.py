import pytest
from pathlib import Path
from wardrl.config import WardConfig
from wardrl.scenarios import make_all, hidden_event_variant
from wardrl.ward_sim import WardSim

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def cfg():
    return WardConfig.load(ROOT / "configs" / "synthetic_v0.yaml")


def _run(cfg, scenario, tmp_path):
    return WardSim(cfg, scenario, out_dir=tmp_path).run()


def _ontime(result):
    n = len(result.events)
    if n == 0:
        return 0, 0
    hits = 0
    for (onset_us, pid, sid, dl_us) in result.events:
        for r in result.receipts:
            if r.msg_type != "alert" or r.duplicate:
                continue
            if r.gateway_id == pid and sid in r.stream_ids and r.server_arrival_us <= onset_us + dl_us:
                hits += 1
                break
    return hits, n


def test_scenario_on_time_alert(cfg, tmp_path):
    sc = next(s for s in make_all() if s.name == "on_time_alert")
    res = _run(cfg, sc, tmp_path)
    hits, n = _ontime(res)
    assert (hits, n) == (1, 1), f"expected 1/1 on-time, got {hits}/{n}"
    alerts_tx = [t for t in res.transmissions if t.msg_type == "alert"]
    assert len(alerts_tx) == 1, f"one alert, one transmission, got {len(alerts_tx)}"


def test_scenario_genuine_miss(cfg, tmp_path):
    sc = next(s for s in make_all() if s.name == "genuine_miss")
    res = _run(cfg, sc, tmp_path)
    hits, n = _ontime(res)
    assert n == 1
    assert hits == 0, "forced MAC loss must produce a miss"


def test_genuine_miss_bounded_retries(cfg, tmp_path):
    """The retry loop must stop at mac_max_retries; not run forever.

    Catches the Stage-3 defect where _try_send hardcoded attempt=1, producing
    900+ retransmissions per event.
    """
    sc = next(s for s in make_all() if s.name == "genuine_miss")
    res = _run(cfg, sc, tmp_path)
    alerts_tx = [t for t in res.transmissions if t.msg_type == "alert"]
    assert len(alerts_tx) <= 3, (
        f"retry loop overran: {len(alerts_tx)} transmissions for one alert "
        f"(max_retries=3 should cap this)"
    )
    attempts = sorted(t.attempt for t in alerts_tx)
    assert attempts == [1, 2, 3], f"attempts should be 1,2,3, got {attempts}"


def test_scenario_two_simultaneous(cfg, tmp_path):
    sc = next(s for s in make_all() if s.name == "two_simultaneous_alerts")
    res = _run(cfg, sc, tmp_path)
    hits, n = _ontime(res)
    assert n == 2
    assert hits == 2, f"both alerts should arrive within 150ms, got {hits}/2"


def test_scenario_routine_third_ap(cfg, tmp_path):
    sc = next(s for s in make_all() if s.name == "routine_third_ap")
    res = _run(cfg, sc, tmp_path)
    alert_txs = [t for t in res.transmissions if t.msg_type == "alert"]
    assert all(t.ap_id != 3 for t in alert_txs), "AP3 must not transmit alerts in this scenario"
    routine_txs = [t for t in res.transmissions if t.msg_type == "routine"]
    aps_with_routine = {t.ap_id for t in routine_txs}
    assert aps_with_routine == {1, 2, 3}, f"AP3 must serve routine, got {aps_with_routine}"


def test_scenario_depleted_gateway(cfg, tmp_path):
    sc = next(s for s in make_all() if s.name == "depleted_gateway")
    res = _run(cfg, sc, tmp_path)
    hits, n = _ontime(res)
    assert n == 1
    assert hits == 0, "depleted gateway must not deliver"


def test_scenario_blocked_link(cfg, tmp_path):
    sc = next(s for s in make_all() if s.name == "blocked_link")
    res = _run(cfg, sc, tmp_path)
    hits, n = _ontime(res)
    assert n == 1
    assert hits == 0, "blocked / lost link must miss"
    alerts_tx = [t for t in res.transmissions if t.msg_type == "alert"]
    assert len(alerts_tx) <= 3, (
        f"retry loop overran on blocked_link: {len(alerts_tx)} transmissions"
    )


def test_scenario_lost_ack_duplicate(cfg, tmp_path):
    sc = next(s for s in make_all() if s.name == "lost_ack_duplicate")
    res = _run(cfg, sc, tmp_path)
    hits, n = _ontime(res)
    assert n == 1
    assert hits == 1, "alert should still arrive on-time despite ACK loss"
    alert_txs = [t for t in res.transmissions if t.msg_type == "alert"]
    assert len(alert_txs) == 2, (
        f"expected 2 transmissions (initial + retry), got {len(alert_txs)}"
    )
    assert alert_txs[0].ack_ok is False and alert_txs[0].reason == "ack_lost"
    assert alert_txs[1].ack_ok is True and alert_txs[1].reason == "ok"
    assert alert_txs[0].message_id == alert_txs[1].message_id, "retry must reuse message id"
    alert_receipts = [r for r in res.receipts if r.msg_type == "alert"]
    delivered = [r for r in alert_receipts if not r.duplicate]
    duplicates = [r for r in alert_receipts if r.duplicate]
    assert len(delivered) == 1, f"exactly one first delivery, got {len(delivered)}"
    assert len(duplicates) == 1, f"exactly one duplicate, got {len(duplicates)}"


def test_lost_ack_only_affects_alerts(cfg, tmp_path):
    """The ACK-loss force is scoped to alerts; routine traffic must be unaffected.

    Catches the over-broad force that produced 3 routine duplicates in the
    Stage-3 first-attempt run.
    """
    sc = next(s for s in make_all() if s.name == "lost_ack_duplicate")
    res = _run(cfg, sc, tmp_path)
    routine_receipts = [r for r in res.receipts if r.msg_type == "routine"]
    routine_dups = [r for r in routine_receipts if r.duplicate]
    assert len(routine_dups) == 0, (
        f"routine traffic should not be affected by the ACK-loss force; "
        f"got {len(routine_dups)} routine duplicates"
    )
    routine_txs = [t for t in res.transmissions if t.msg_type == "routine"]
    assert all(t.attempt == 1 for t in routine_txs), (
        f"routine transmissions must not be retried in this scenario; "
        f"attempts observed: {sorted({t.attempt for t in routine_txs})}"
    )


def test_scenario_before_notification_invariance(cfg, tmp_path):
    sc_with = next(s for s in make_all() if s.name == "before_notification_invariance")
    sc_without = hidden_event_variant()
    res_with = _run(cfg, sc_with, tmp_path)
    res_without = _run(cfg, sc_without, tmp_path)

    ap_id = 1
    alert_decoded_time = None
    for t, aid, entry in res_with.observation_log:
        if aid == ap_id and entry[1] == "alert":
            alert_decoded_time = t
            break
    assert alert_decoded_time is not None, "alert must reach AP1 in the with-event run"

    log_with = [(t, a, e) for (t, a, e) in res_with.observation_log
                if t < alert_decoded_time and e[1] != "alert"]
    log_without = [(t, a, e) for (t, a, e) in res_without.observation_log
                   if t < alert_decoded_time and e[1] != "alert"]
    assert log_with == log_without, (
        f"AP observation log diverged before notification: "
        f"{len(log_with)} vs {len(log_without)} entries"
    )