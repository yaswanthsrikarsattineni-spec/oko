from wardrl.research.arms import Action, Intent, resolve, scripted_action
from wardrl.research.sim import IntegratedWard


def test_priority_relocates_without_creating_grants():
    action = Action((8,))
    local = Intent(2,50000,1,150000)
    peer = Intent(1,50000,1,150000)
    assert resolve(action,local,[],8)==action
    assert resolve(action,local,[peer],8).slots==(0,8)
    assert resolve(action,local,[peer],1)==action
    assert resolve(action,peer,[local],8)==action


def test_baseline_budgets_are_local():
    for name,n in [("four",4),("eight",8),("deadline",2)]:
        action,_=scripted_action(name,1,list(range(1,11)),{},0)
        assert len(action.slots)==n
        assert (action.charge_fraction,action.panel_code)==(.5,0)


def test_switch_cost_only_on_physical_change(cfg):
    sim=IntegratedWard(cfg,enabled=(True,False))
    actions={ap:Action(panel_code=3,charge_fraction=.5) for ap in (1,2,3)}
    sim.step(actions)
    sim.step(actions)
    switches=[r for r in sim.ledger if r["kind"]=="panel_switch"]
    assert len(switches)==1 and switches[0]["writer"]==1
    assert sim.codes==(3,None)
    import pytest
    assert sum(r["joules"] for r in sim.ledger if r["kind"]=="charging_tx")==pytest.approx(.015)


def test_delayed_report_changes_only_local_grant(cfg):
    from wardrl.research.arms import Runtime
    from wardrl.types import EventRef
    events = [EventRef(p,p,4*p,0,200000) for p in (1,8)]
    sim = IntegratedWard(cfg,events,enabled=(False,False))
    runtime = Runtime(sim, True)
    for _ in range(3):
        runtime.step("followup")
    change = next(r for r in sim.ledger if r["kind"]=="decision" and r["actual"]!=r["intended"])
    assert (change["ap"],change["time_us"],change["actual"])==(2,100000,(0,8))
    arrived = next(r for r in sim.ledger if r["kind"]=="intent_received" and r["dst"]==2
                   and r["sender"]==1 and r["bitmap"]==1)
    assert arrived["timestamp_us"]==50000 and arrived["time_us"]==51000


def test_empty_neighbor_information_has_no_nominal_switch_effect(cfg):
    from wardrl.research.arms import Runtime
    sims = [IntegratedWard(cfg,enabled=(False,False)) for _ in range(2)]
    drivers = [Runtime(sim, flag) for sim,flag in zip(sims,(False,True))]
    for driver in drivers:
        driver.step("four")
        for inbox in driver.inbox.values():
            inbox.clear()  # suppress delivery to the decision rule
        driver.step("four")
    def physical(sim):
        return [r for r in sim.ledger if r["kind"] not in ("decision","intent_sent","intent_received")]
    assert physical(sims[0])==physical(sims[1])
