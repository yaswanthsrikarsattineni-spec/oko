"""Patient-disjoint strata and matched synthetic development workloads."""
import random
from ..types import EventRef

STRATA = {"train":slice(0,6),"validation":slice(6,8),"test":slice(8,10)}


def patients(topology, split):
    return {ap:group[STRATA[split]] for ap,group in topology["association"].items()}


def workload(topology, split, seed):
    rng = random.Random(seed)
    groups = patients(topology,split)
    onset = rng.choice([50_000,100_000])
    events = []
    for ap,group in groups.items():
        pid = rng.choice(group)
        events.append(EventRef(ap,pid,pid*4,onset,onset+10000))
    return events


def study_sim(cfg, topology, split, seed, enabled):
    from ..channel import Blocker
    from .sim import IntegratedWard
    events = workload(topology,split,seed)
    ap2_patient = topology["patients"][events[1].patient_id-1]
    midpoint = [(a+b)/2 for a,b in zip(topology["aps"][1].position,ap2_patient.gateway)]
    half = (.20,.15,1.25)
    blocks = [Blocker(tuple(c-h for c,h in zip(midpoint,half)),
                      tuple(c+h for c,h in zip(midpoint,half)))] if seed//4%2 else []
    dbm = (None,-55,-53,-51)[seed%4]
    noise = {2:10**((dbm-30)/10)} if dbm is not None else {}
    batteries=dict.fromkeys(range(1,31),.2)
    if seed//8%4==0:
        batteries[events[2].patient_id]=.05003
    return IntegratedWard(cfg,events,blocks,seed,(enabled,enabled),batteries,noise,coexistence=True)
