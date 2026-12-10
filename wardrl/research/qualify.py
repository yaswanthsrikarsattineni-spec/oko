"""CPU-only matched development controls. Exit 2 indicates a failed scientific gate."""
import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import tempfile

from ..channel import bpsk_packet_success, noise_power_w
from ..config import WardConfig
from ..geometry import segment_hits_aabb
from ..scenarios import make_all
from ..topology import writer_rotation
from ..types import EventRef
from .arms import ARMS, Runtime
from .fixture import save
from .sim import Action, IntegratedWard

SEED = 42
BLOCKER, = make_all()[5].blockages


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def trace(pids, epochs, initial=None):
    return dict(events=[asdict(EventRef(i,p,4*p,0,200000)) for i,p in enumerate(pids,1)],
                initial_j=initial or {}, epochs=epochs, seed=SEED, blocker=asdict(BLOCKER))


def episode(cfg, spec, arm, policy, folder, disjoint=False, codes=None, enabled=None):
    coord, ris = ARMS[arm]
    active = (ris, ris) if enabled is None else enabled
    events = [EventRef(**e) for e in spec["events"]]
    sim = IntegratedWard(cfg, events, [BLOCKER], spec["seed"], active, spec["initial_j"], spec.get("ap_noise_w"))
    runtime = Runtime(sim, coord)
    for _ in range(spec["epochs"]):
        if codes is None:
            runtime.step(policy, disjoint)
        else:
            writers = writer_rotation(sim.epoch)
            commands = {ap: Action(charge_fraction=.5) for ap in sim.t["association"]}
            for panel, writer in writers.items():
                commands[writer] = Action(charge_fraction=.5, panel_code=codes[panel-1])
            sim.step(commands)
    folder.mkdir(parents=True)
    save(folder/"trace.json", spec)
    with gzip.open(folder/"ledger.json.gz","wt") as f:
        json.dump(sim.ledger,f)
    outcomes = sim.outcomes.summary(sim.engine.now_us,sim.t)
    save(folder/"outcomes.json",outcomes)
    rows = sim.ledger
    def of(kind):
        return [r for r in rows if r["kind"]==kind]
    radio = of("radio")
    uplinks = [r for r in radio if r["purpose"] in ("announcement","scheduled")]
    groups = Counter(r["time_us"] for r in uplinks)
    controls = Counter(r["time_us"] for r in of("grant"))
    metrics = dict(control_overlap_pairs=sum(math.comb(n,2) for n in controls.values()),
                   ontime=sum(e["on_time"] for e in outcomes["events"])/len(events),
                   routine_aoi_ms=outcomes["routine_mean_aoi_us"]/1000,
                   worst_routine_ms=outcomes["worst_patient_routine_mean_aoi_us"]/1000,
                   overlap_pairs=sum(math.comb(n,2) for n in groups.values()),
                   interference_w_us=sum(r["interference_w"]*r["airtime_us"] for r in radio),
                   switch_j=sum(r["joules"] for r in of("panel_switch")), grants=len(of("grant")), tx_airtime_us=sum(r["airtime_us"] for r in uplinks),
                   charging_j=sum(r["joules"] for r in of("charging_tx")),
                   ap_control_j=sum(r["ap_tx_j"] for r in of("grant")+of("ack_tx")),
                   gateway_j=sum(r["spent_j"] for r in of("expenditure")),
                   harvested_j=sum(r["dc_j"] for r in of("storage")),
                   outages=sum(r["outage"] for r in of("expenditure")),
                   peer_bytes=sum(r["bytes"] for r in of("intent_sent")))
    physical = [r for r in rows if r["kind"] not in ("decision","intent_sent","intent_received")]
    classifications = {}
    for e in outcomes["events"]:
        pid = e["patient_id"]
        ap = sim.patients[pid].ap_id
        obstructed = bool(segment_hits_aabb(sim.radio.aps[ap],sim.radio.gateways[pid],BLOCKER.lo,BLOCKER.hi))
        if not obstructed:
            label = "clear_direct"
        elif e["on_time"]:
            label = "recoverable_observed"
        else:
            label = "obstructed_unclassified"
        classifications[e["event_id"]] = label
    result = dict(obstruction_class=classifications, arm=arm, coordination=coord, active=active, policy=policy, codes=codes,
                  trace_hash=digest(spec), config_hash=cfg.hash(), physical_hash=digest(physical),
                  metrics=metrics, energy_final_j=sim.energy,
                  events_per_ap=dict(Counter(sim.patients[e.patient_id].ap_id for e in events)),
                  events_per_onset=dict(Counter(e.onset_us for e in events)))
    save(folder/"run.json", result)
    return sim, result


def contrasts(arms):
    values = {}
    for key in arms["A"]["metrics"]:
        a,b,c,d = (arms[i]["metrics"][key] for i in "ABCD")
        values[key] = dict(BA=b-a, CA=c-a, DC=d-c, DB=d-b, interaction=d-b-c+a)
    return values


def qualification(out):
    cfg = WardConfig.load("configs/synthetic_v0_stress.yaml")
    # Development fixtures only. All true events have identical declared SLA.
    conflict = trace([1,8],4)
    smoke = trace([1,8,14,30],6,{30:0.,8:.2})
    tables = {}
    for name,spec,pol,disjoint in [
        ("conflict",conflict,"followup",False),("disjoint",conflict,"followup",True),
        *((f"smoke_{p}",smoke,p,False) for p in ("four","eight","deadline"))]:
        arms = {}
        for arm in ARMS:
            _,arms[arm] = episode(cfg,spec,arm,pol,out/name/arm,disjoint)
        assert len({r["trace_hash"] for r in arms.values()})==1
        tables[name]=dict(arms=arms, contrasts=contrasts(arms))

    sweep = []
    ref = trace([8],4,{8:.2})
    for name,arm,active,codes in [
        ("off","A",(False,False),(0,0)),("off_commands","A",(False,False),(15,7)),
        ("ris2_only","C",(False,True),(0,0)),
        *((f"code{k:02}","C",(True,True),(k,0)) for k in range(16))]:
        sim,result = episode(cfg,ref,arm,"fixed_radio",out/"ris"/name,codes=codes,enabled=active)
        paths = {}
        for band in ("2.4GHz","5GHz"):
            fields = sim.radio.paths(2,8,band,sim.codes)
            power = (.5*sim.phys.eirp_linear_w(band) if band=="2.4GHz"
                     else sim.phys.eirp_linear_w(band,"gw"))
            paths[band] = dict(fields=[[h.real,h.imag] for h in fields],
                               path_w=[power*abs(h)**2 for h in fields], total_w=power*abs(sum(fields))**2)
        link = next(r for r in sim.ledger if r.get("purpose")=="announcement")
        energy = [r for r in sim.ledger if r["kind"]=="storage" and r["pid"]==8]
        event = sim.outcomes.first.get(1)
        sweep.append(dict(name=name,paths=paths,rx_w=link["rx_w"],decoded=link["decoded"],
                          probability=link["success_probability"],arrival_us=event,
                          incident_w=next(r["incident_w"] for r in reversed(sim.ledger) if r["kind"]=="rectenna" and r["pid"]==8),
                          stored_dc_j=sum(r["dc_j"]-r["overflow_j"] for r in energy),
                          physical_hash=result["physical_hash"],**result["metrics"]))
    a,p,r = sim.radio.aps[2],sim.radio.gateways[8],sim.radio.panels[0].centre
    hits = [bool(segment_hits_aabb(x,y,BLOCKER.lo,BLOCKER.hi)) for x,y in [(a,p),(a,r),(r,p)]]
    base = sweep[0]
    # Least nonzero modeled operation: one ACK listening period.
    usable_j = min(sim.sense_j,sim.listen_w*cfg.open["ack_airtime_us"]/1e6)
    qualifies = any(row["ontime"]!=base["ontime"] or abs(row["tx_airtime_us"]-base["tx_airtime_us"])>=1
                    or abs(row["stored_dc_j"]-base["stored_dc_j"])>=usable_j for row in sweep[3:])
    c = tables["conflict"]["arms"]
    neg = tables["disjoint"]["arms"]
    with gzip.open(out/"conflict"/"B"/"ledger.json.gz","rt") as f:
        ledger = json.load(f)
    moved = [r for r in ledger if r["kind"]=="decision" and r["actual"]!=r["intended"] and r["peer_senders"]]
    gates = dict(coord_positive=bool(moved) and sum(c["B"]["metrics"][k] for k in ("control_overlap_pairs","overlap_pairs")) < sum(c["A"]["metrics"][k] for k in ("control_overlap_pairs","overlap_pairs"))
                 and c["A"]["metrics"]["grants"]==c["B"]["metrics"]["grants"],
                 coord_negative=neg["A"]["physical_hash"]==neg["B"]["physical_hash"],
                 ris_geometry=hits==[True,False,False], ris_positive=qualifies,
                 ris_negative=base["physical_hash"]==sweep[1]["physical_hash"])
    margin = receiver_margin(cfg, out, ref, sweep, link["draw"])
    gates["ris_margin_positive"] = margin["verified"]
    import yaml
    splits = yaml.safe_load(Path("configs/splits.yaml").read_text())["splits"]
    split_counts = {}
    for name, patients in splits.items():
        active = [e["patient_id"] for e in smoke["events"] if e["patient_id"] in patients]
        split_counts[name] = {ap: sum(p in group for p in active)
                              for ap, group in sim.t["association"].items()}
    source_hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in Path(__file__).parent.glob("*.py")}
    report = dict(split_projection=split_counts,source_hashes=source_hashes, margin=margin,seed=SEED,config_hash=cfg.hash(), tables=tables,sweep=sweep,
                  usable_j=usable_j, geometry=hits, moved=moved,gates=gates)
    save(out/"report.json",report)
    return gates


def receiver_margin(cfg, out, reference, sweep, draw):
    """Fixed engineering sweep over input-referred broadband interference at AP2."""
    import csv
    from copy import deepcopy
    from ..physics_config import PhysicsConfig
    phys = PhysicsConfig.from_open(cfg.open)
    bw = phys.bandwidth_hz("5GHz")
    thermal = noise_power_w(bw,phys.noise_figure_db)
    witness = None
    changes = 0
    with (out/"receiver_margin.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["noise_dbm","case","rx_w","probability","draw","decoded"])
        for quarter_db in range(-95*4,-40*4+1):
            dbm = quarter_db/4
            watts = 10**((dbm-30)/10)
            for row in [sweep[0],*sweep[3:]]:
                eb_n0 = row["rx_w"]/(thermal+watts)*bw*IntegratedWard.data_us/(256e6)
                prob = bpsk_packet_success(eb_n0,256)
                decoded = draw < prob
                writer.writerow([dbm,row["name"],row["rx_w"],prob,draw,decoded])
                if row["name"]=="off":
                    direct = decoded
                elif direct!=decoded:
                    changes += 1
                    if witness is None:
                        witness = (dbm,watts,int(row["name"][4:]),direct,decoded)
    if witness is None:
        return dict(verified=False, differences=changes)
    dbm,watts,code,direct,decoded = witness
    spec = deepcopy(reference)
    spec["ap_noise_w"] = {2:watts}
    spec["events"][0]["deadline_us"] = 10000
    results=[]
    for name,arm in [("off","A"),("on","C")]:
        sim,result=episode(cfg,spec,arm,"fixed_radio",out/"margin"/name,codes=(code,0))
        link=next(r for r in sim.ledger if r.get("purpose")=="announcement")
        results.append(dict(ontime=result["metrics"]["ontime"],decoded=link["decoded"],
                            probability=link["success_probability"],draw=link["draw"],
                            arrival_us=sim.outcomes.first.get(1)))
    return dict(verified=[r["ontime"] for r in results]==[direct,decoded],
                differences=changes, noise_dbm=dbm,code=code,off=results[0],on=results[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root",type=Path,default=Path("outputs"))
    args = parser.parse_args()
    args.results_root.mkdir(exist_ok=True,parents=True)
    out=Path(tempfile.mkdtemp(prefix="qualification-",dir=args.results_root))
    print(out,flush=True)
    status="execution_failed"
    try:
        gates=qualification(out)
        from .qualification_plot import plot
        plot(out)
        status="passed" if all(gates.values()) else "scientific_gate_failed"
        print(gates)
    finally:
        save(out/"status.json",dict(status=status))
    return int(status!="passed")*2


if __name__=="__main__":
    raise SystemExit(main())
