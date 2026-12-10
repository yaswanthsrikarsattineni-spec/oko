from dataclasses import replace

import pytest

from wardrl.geometry import segment_hits_aabb
from wardrl.research.sim import Action, IntegratedWard
from wardrl.scenarios import make_all
from wardrl.types import EventRef, Message, MsgType

EVENT = EventRef(1, 8, 30, 100000, 300000)
IDLE = {ap: Action() for ap in (1, 2, 3)}


@pytest.mark.parametrize("arrival,expected", [(300000, True), (350000, False)])
def test_absolute_server_deadline(cfg, arrival, expected):
    # Set only backhaul latency. The gateway must still capture, announce and decode.
    cfg.open["backhaul_delay_us"] = arrival - 101812
    sim = IntegratedWard(cfg, [EVENT])
    for _ in range(8):
        sim.step(IDLE)
    event, = sim.outcomes.summary(400000, sim.t)["events"]
    assert event["first_receipt_us"] == arrival
    assert event["on_time"] is expected


def test_capture_age_duplicate_and_out_of_order(cfg):
    sim = IntegratedWard(cfg, [EVENT])
    m = Message("research", 1, 99, (1,), MsgType.ROUTINE, 25000, 20000, 512)
    for t, msg in [(60000, m), (70000, m), (80000, replace(m, message_id=100, capture_time_us=10000))]:
        sim.engine.schedule(t, sim._receive, msg)
    sim.engine.run_until(100000)
    assert sim.outcomes.summary(100000, sim.t)["stream_mean_aoi_us"][1] == 42000
    assert sim.server.receipt_log[1].duplicate


def test_patient8_geometry_and_causal_service(cfg):
    b, = make_all()[5].blockages
    sim = IntegratedWard(cfg, [EVENT], [b])
    twin = IntegratedWard(cfg, blockers=[b])
    p, a, r = sim.radio.gateways[8], sim.radio.aps[2], sim.radio.panels[0].centre
    assert [segment_hits_aabb(x,y,b.lo,b.hi) for x,y in [(a,p),(a,r),(r,p)]] == [True,False,False]
    for band in ("5GHz","2.4GHz"):
        paths = sim.radio.paths(2,8,band,(0,0))
        assert all(abs(h)>0 for h in paths)
        assert sim.radio.paths(2,8,band,(None,None)) == (paths[0],0j,0j)
        assert sim.radio.paths(2,8,band,(1,0))[1] != paths[1]
    for _ in range(2):
        assert sim.step(IDLE) == twin.step(IDLE)
    received = sim.step(IDLE)[2][8]
    assert received["alert"] and received["age_us"] == 50000
    assert received["decode_us"] == 101812
    sim.step({**IDLE, 2:Action((8,))})
    grant, = [r for r in sim.ledger if r["kind"]=="grant"]
    assert grant["priority"] and grant["time_us"] > received["decode_us"]
    assert sim.outcomes.first[1] == 102812
    assert sim.server.receipt_log[-1].msg_type == "routine"


def test_storage_conservation_and_outage(cfg):
    cfg.open["rectenna_sensitivity_w"] = 1e-12  # synthetic curve exercise only
    sim = IntegratedWard(cfg, initial_j={1:0., 8:.2})
    sim.step({ap:Action(charge_fraction=1.) for ap in IDLE})
    rows = [r for r in sim.ledger if r["kind"]=="storage"]
    assert any(r["dc_j"]>0 for r in rows)
    assert any(r["outage"] for r in sim.ledger if r["kind"]=="expenditure")
    for r in rows:
        assert r["after_j"] == pytest.approx(r["before_j"]+r["dc_j"]-r["leakage_j"]-r["overflow_j"],abs=1e-12,rel=0)
    before = sim.engine.now_us
    with pytest.raises(ValueError):
        sim.step({**IDLE,1:Action((8,))})
    assert sim.engine.now_us == before


def test_shared_resource_and_pending_deadline(cfg):
    events = [replace(EVENT, event_id=pid, patient_id=pid, stream_id=4*pid,
                      onset_us=0) for pid in (1,6)]
    sim = IntegratedWard(cfg, events, initial_j={6:0.})
    sim.step(IDLE)
    result = sim.outcomes.summary(50000,sim.t)
    assert result["events"][1]["censored"]
    sim = IntegratedWard(cfg,events)
    sim.step(IDLE)
    simultaneous = [r for r in sim.ledger if r.get("purpose")=="announcement"]
    assert len(simultaneous)==2 and all(r["interference_w"]>0 for r in simultaneous)


def test_expired_duplicate_cannot_restore_credit(cfg):
    sim = IntegratedWard(cfg,[EVENT])
    m = Message("research",8,555,(30,),MsgType.ALERT,100000,100000,256,1)
    for t in (350000,360000):
        sim.engine.schedule(t,sim._receive,m)
    sim.engine.run_until(400000)
    summary = sim.outcomes.summary(400000,sim.t)
    assert summary["events"][0]["first_receipt_us"]==350000
    assert not summary["events"][0]["on_time"]
    assert sim.server.receipt_log[-1].duplicate
    assert summary["routine_mean_aoi_us"] > summary["mean_aoi_us"]
