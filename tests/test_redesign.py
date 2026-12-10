import torch
import pytest

from wardrl.learning import MAPPOConfig
from wardrl.research.recurrent import RecurrentPPO
from wardrl.research.sim import IntegratedWard,Action
from wardrl.research.study import DIMS,collect
from wardrl.types import EventRef


@pytest.mark.parametrize("shared,independent",[(True,False),(False,False),(False,True)])
def test_replay_across_chunk_and_episode_boundary(cfg_stress,shared,independent):
    trainer=RecurrentPPO(MAPPOConfig(obs_dim=52,action_dims=DIMS,shared_actor=shared,independent=independent))
    r,_=collect(trainer,cfg_stress,"D",5102,5)
    s,_=collect(trainer,cfg_stress,"D",5103,4)
    for k,v in vars(r).items():
        v.extend(vars(s)[k])
    assert trainer.replay_error(r,3)<1e-5
    losses=trainer.update(r,3,1)
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())


def test_patient_bandwidth_and_actual_airtime(cfg):
    sim=IntegratedWard(cfg,[EventRef(1,8,30,50000,60000)],coexistence=True)
    idle={ap:Action() for ap in (1,2,3)}
    sim.step({**idle,2:Action((8,),units=((8,0,1),))})
    sim.step(idle)
    assert sim.observe()[2][8]["alert"]
    sim.step({**idle,2:Action((8,8),units=((8,0,4),))})
    uplinks=[r for r in sim.ledger if r.get("purpose")=="scheduled"]
    assert [(r["bandwidth_hz"],r["airtime_us"]) for r in uplinks]==[(5e6,512),(20e6,512),(20e6,512)]


def test_disjoint_equal_bandwidth_does_not_interfere(cfg):
    sim=IntegratedWard(cfg,coexistence=True)
    sim.step({1:Action((1,),units=((1,0,1),)),2:Action((8,),units=((8,3,1),)),3:Action()})
    rows=[r for r in sim.ledger if r.get("purpose")=="scheduled"]
    assert len(rows)==2 and all(r["interference_w"]==0 for r in rows)
