"""Qualify the declared synthetic study mix without opening the held-out traces."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from collections import Counter

from ..config import WardConfig
from ..topology import build
from .arms import ARMS,Runtime
from .development import energy,write_csv
from .fixture import save
from .workload import patients,study_sim,workload


def run():
    plan=json.loads(Path("configs/study_candidate.json").read_text())
    cfg=WardConfig.load(plan["ward_profile"])
    t=build(cfg)
    out=Path(tempfile.mkdtemp(prefix="study-workload-",dir="outputs"))
    print(out,flush=True)
    rows=[]
    for seed in range(plan["development_seeds"][0],plan["development_seeds"][1]+1):
        for arm,(coord,ris) in ARMS.items():
            sim=study_sim(cfg,t,"validation",seed,ris)
            rt=Runtime(sim,coord)
            for _ in range(plan["epoch_count"]):
                rt.step("deadline")
            s=sim.outcomes.summary(sim.engine.now_us,t)
            resources=dict(grants=sum(r["kind"]=="grant" for r in sim.ledger),
                           gateway_j=sum(r.get("spent_j",0) for r in sim.ledger),
                           interference_w_us=sum(r["interference_w"]*r["airtime_us"] for r in sim.ledger if r["kind"]=="radio"),
                           routine_aoi_ms=s["routine_mean_aoi_us"]/1000,
                           worst_routine_ms=s["worst_patient_routine_mean_aoi_us"]/1000,
                           outages=sum(bool(r.get("outage")) for r in sim.ledger),
                           charge_j=sum(r["joules"] for r in sim.ledger if r["kind"]=="charging_tx"),
                           peer_bytes=sum(r["bytes"] for r in sim.ledger if r["kind"]=="intent_sent"),
                           stored_dc_j=sum(energy(sim).values()))
            for e in s["events"]:
                rows.append(dict(seed=seed,arm=arm,ap=sim.patients[e["patient_id"]].ap_id,
                                 **e,**resources))
    write_csv(out/"events.csv",rows)
    summary={}
    for arm in ARMS:
        subset=[r for r in rows if r["arm"]==arm]
        summary[arm]=dict(on_time=sum(r["on_time"] for r in subset),total=len(subset),
                          routine_ms=sum(r["routine_aoi_ms"] for r in subset)/len(subset))
    save(out/"summary.json",summary)
    print(summary)
    # Exercise the generator's split contract using independent diagnostic seeds.
    audits=[]
    for split in ("train","validation","test"):
        for seed in range(7200,7216):
            events=workload(t,split,seed)
            counts=Counter(t["patients"][e.patient_id-1].ap_id for e in events)
            assert counts=={1:1,2:1,3:1}
            assert all(e.patient_id in patients(t,split)[ap] for ap,e in enumerate(events,1))
            audits.append(dict(split=split,diagnostic_seed=seed,pids=[e.patient_id for e in events],counts=counts))
    save(out/"split_checks.json",audits)


if __name__=="__main__":
    run()
