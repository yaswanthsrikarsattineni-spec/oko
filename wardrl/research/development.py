"""Run preregistered paired CPU checks and retain numerical source data."""
import csv
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from ..config import WardConfig
from ..scenarios import make_all
from ..types import EventRef
from .arms import Runtime, NO_DEADLINE, ARMS
from .sim import IntegratedWard, Action
from .fixture import save
from .workload import workload,patients

CONFIG = Path("configs/development_checks.json")
BLOCKER, = make_all()[5].blockages


def write_csv(path, rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def energy(sim):
    usable=defaultdict(float)
    for r in sim.ledger:
        if r["kind"]=="storage":
            usable[r["pid"]]+=r["dc_j"]-r["overflow_j"]
    return dict(usable)


def ris_trials(out,cfg,design):
    trials, dc = [], []
    counts=defaultdict(Counter)
    for blocked in (False,True):
        blocks=[BLOCKER] if blocked else []
        probe=IntegratedWard(cfg,blockers=blocks)
        # Synthetic map-assisted controller with a preselected calibration patient.
        k=max(range(16),key=lambda i:probe.radio.power(2,8,"5GHz",(i,0),1.))
        for level in design["ris"]["noise_dbm"]:
            noise={} if level is None else {2:10**((level-30)/10)}
            for seed in range(design["ris"]["seeds"][0],design["ris"]["seeds"][1]+1):
                results={}
                for mode,code in [("off",0),("fixed",0),("adaptive",k)]:
                    event=EventRef(1,8,30,0,10000)
                    sim=IntegratedWard(cfg,[event],blocks,seed,(mode!="off",)*2,
                                       dict.fromkeys(range(1,31),.2),noise)
                    sim.radio=probe.radio
                    sim.step({ap:Action(charge_fraction=.5,panel_code=code if ap==1 else 0)
                              for ap in (1,2,3)})
                    receipt=sim.outcomes.first.get(1)
                    results[mode]=receipt is not None and receipt<=event.deadline_us
                    link=next(r for r in sim.ledger if r.get("purpose")=="announcement")
                    trials.append(dict(blocked=blocked, noise_dbm=level, seed=seed,mode=mode,code=code,
                                       first_us=receipt,ontime=results[mode],draw=link["draw"],
                                       rx_w=link["rx_w"],probability=link["success_probability"]))
                    dc.extend(dict(blocked=blocked,noise_dbm=level,seed=seed,mode=mode,pid=p,
                                   stored_dc_j=j) for p,j in energy(sim).items())
                for x,y in [("fixed","off"),("adaptive","off"),("adaptive","fixed")]:
                    delta=int(results[x])-int(results[y])
                    counts[f"{x}-{y}"][str(delta)]+=1
    write_csv(out/"ris.csv",trials)
    write_csv(out/"stored_dc.csv",dc)
    return counts


def coexist(out,cfg):
    rows=[]
    for seed in range(3100,3132):
        for on in (False,True):
            e=EventRef(1,8,30,100000,110000)
            sim=IntegratedWard(cfg,[e],[BLOCKER],seed,(False,False),coexistence=True)
            rt=Runtime(sim,on)
            for epoch in range(4):
                plans={ap:(Action(),NO_DEADLINE) for ap in (1,2,3)}
                if epoch==1:
                    plans[3]=(Action((0,0,11)),NO_DEADLINE)
                rt.step(None,plans=plans,receive_masks={2:4})
            receipt=sim.outcomes.first.get(1)
            link=next(r for r in sim.ledger if r.get("purpose")=="announcement")
            rows.append(dict(seed=seed,coord=on,first_us=receipt,ontime=receipt is not None and receipt<=110000,
                             grants=sum(r["kind"]=="grant" for r in sim.ledger),
                             interference_w=link["interference_w"],draw=link["draw"]))
            if seed==3100:
                save(out/f"coexist_{on}.json",[r for r in sim.ledger if r["kind"] in
                     ("decision","intent_sent","intent_received","grant","radio","server_receipt","ap_decode","local_detection")])
    write_csv(out/"coexist.csv",rows)
    assert all(r["grants"]==1 for r in rows)
    return Counter(str(int(b["ontime"])-int(a["ontime"])) for a,b in zip(rows[::2],rows[1::2]))


def run():
    cfg=WardConfig.load("configs/synthetic_v0_stress.yaml")
    out=Path(tempfile.mkdtemp(prefix="development-",dir="outputs"))
    print(out,flush=True)
    design=json.loads(CONFIG.read_text())
    save(out/"design.json",design)
    counts=ris_trials(out,cfg,design)
    paired=coexist(out,cfg)
    t=IntegratedWard(cfg).t
    split={name:patients(t,name) for name in ("train","validation","test")}
    assert len(set(p for groups in split.values() for group in groups.values() for p in group))==30
    rows=[]
    for seed in range(4100,4116):
        events=workload(t,"validation",seed)
        for arm,(coord,ris) in ARMS.items():
            sim=IntegratedWard(cfg,events,[BLOCKER],seed,(ris,ris),coexistence=True)
            rt=Runtime(sim,coord)
            for _ in range(6):
                rt.step("deadline")
            summary=sim.outcomes.summary(sim.engine.now_us,sim.t)
            rows.append(dict(seed=seed,arm=arm,pids=[e.patient_id for e in events],
                             ontime=sum(e["on_time"] for e in summary["events"]),events=len(events),
                             routine_aoi_ms=summary["routine_mean_aoi_us"]/1000,
                             grants=sum(r["kind"]=="grant" for r in sim.ledger),
                             peer_bytes=sum(r.get("bytes",0) for r in sim.ledger if r["kind"]=="intent_sent"),
                             dc_j=sum(energy(sim).values())))
    write_csv(out/"development_workload.csv",rows)
    save(out/"summary.json",dict(ris=counts,coord=paired,splits=split,
         development_arm_successes={arm:sum(r["ontime"] for r in rows if r["arm"]==arm) for arm in ARMS}))
    print((out/"summary.json").read_text())


if __name__=="__main__":
    run()
