"""Evaluate a frozen checkpoint or baseline using the research transition kernel."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile

from wardrl.checkpointing import atomic_load
from wardrl.config import WardConfig
from wardrl.learning import MAPPOConfig
from wardrl.research.arms import Runtime, ARMS
from wardrl.research.development import energy
from wardrl.research.fixture import save
from wardrl.research.recurrent import RecurrentPPO
from wardrl.research.study import collect,PLAN
from wardrl.research.workload import study_sim
from wardrl.topology import build


def run(args):
    plan=json.loads(PLAN.read_text())
    cfg=WardConfig.load(plan["ward_profile"])
    root=Path(tempfile.mkdtemp(prefix="study-eval-",dir="outputs"))
    trainer=None
    if args.checkpoint:
        model=atomic_load(args.checkpoint)
        if model["arm"]!=args.arm:
            raise ValueError("checkpoint and evaluation arm differ")
        trainer=RecurrentPPO(MAPPOConfig(**model["architecture"]))
        trainer.load_state_dict(model["model"])
    seeds=plan[args.split+"_seeds"] if args.split!="diagnostic" else [7300,7300]
    split=args.split if args.split!="diagnostic" else "validation"
    save(root/"config.json",dict(arm=args.arm,checkpoint=str(args.checkpoint),
                                 policy=args.policy,split=split,seeds=seeds,profile=cfg.hash()))
    for seed in range(seeds[0],seeds[1]+1):
        if trainer:
            _,sim=collect(trainer,cfg,args.arm,seed,plan["epoch_count"],split,greedy=True)
        else:
            coord,ris=ARMS[args.arm]
            sim=study_sim(cfg,build(cfg),split,seed,ris)
            driver=Runtime(sim,coord)
            for _ in range(plan["epoch_count"]):
                driver.step(args.policy)
        outcome=sim.outcomes.summary(sim.engine.now_us,sim.t)
        save(root/f"{seed}.json",dict(outcome=outcome,stored_dc_by_gateway_j=energy(sim)))
        with gzip.open(root/f"{seed}-ledger.json.gz","wt") as f:
            json.dump(sim.ledger,f)
    print(root)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=("validation","test","diagnostic"),required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint",type=Path)
    g.add_argument("--policy",choices=("four","eight","deadline"))
    run(p.parse_args())
