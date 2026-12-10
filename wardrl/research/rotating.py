import json
import math
import tempfile
from pathlib import Path
from collections import Counter,defaultdict
from ..config import WardConfig
from ..types import EventRef
from ..topology import writer_rotation
from .development import BLOCKER,energy,write_csv
from .sim import Action,IntegratedWard
from .fixture import save


def run():
    design=json.loads(Path("configs/rotating_ris_control.json").read_text())
    cfg=WardConfig.load("configs/synthetic_v0_stress.yaml")
    out=Path(tempfile.mkdtemp(prefix="rotating-ris-",dir="outputs"))
    print(out,flush=True)
    save(out/"design.json",design)
    probe=IntegratedWard(cfg,blockers=[BLOCKER])
    group=probe.t["association"][2]
    power={p:[probe.radio.power(2,p,"5GHz",(k,0),1.) for k in range(16)] for p in group}
    best={p:max(range(16),key=lambda k:power[p][k]) for p in group}
    fixed=max(range(16),key=lambda k:sum(math.log(power[p][k]) for p in group))
    events=[EventRef(i+1,p,p*4,i*50000,i*50000+10000) for i,p in enumerate(group)]
    rows,stored=[],[]
    counts=defaultdict(Counter)
    for seed in range(3100,3132):
        for dbm in design["interference_dbm"]:
            outcomes={}
            for mode in design["modes"]:
                sim=IntegratedWard(cfg,events,[BLOCKER],seed,(mode!="off",)*2,
                                   dict.fromkeys(range(1,31),.2),{} if dbm is None else {2:10**((dbm-30)/10)})
                sim.radio=probe.radio
                for i,p in enumerate(group):
                    code={"off":0,"fixed0":0,"best_static":fixed,"adaptive":best[p]}[mode]
                    writer=writer_rotation(i)[1]
                    sim.step({a:Action(charge_fraction=.5,panel_code=code if a==writer else 0)
                              for a in (1,2,3)})
                outcomes[mode]=[]
                for e in sim.outcomes.summary(sim.engine.now_us,sim.t)["events"]:
                    rows.append(dict(seed=seed,noise_dbm=dbm,mode=mode,**e))
                    outcomes[mode].append(e["on_time"])
                stored.extend(dict(seed=seed,noise_dbm=dbm,mode=mode,pid=p,stored_dc_j=j)
                              for p,j in energy(sim).items())
            for ref in ("off","fixed0","best_static"):
                counts[ref].update(str(int(a)-int(b)) for a,b in zip(outcomes["adaptive"],outcomes[ref]))
    write_csv(out/"events.csv",rows)
    write_csv(out/"stored_dc.csv",stored)
    save(out/"summary.json",dict(adaptive_minus=counts,best=best,fixed=fixed))
    print(counts)


if __name__=="__main__":
    run()
