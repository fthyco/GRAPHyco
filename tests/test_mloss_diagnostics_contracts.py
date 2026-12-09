"""Exercise public diagnostic health transitions and observation lifecycle."""
import pytest
import torch
from torch import nn
from graphyco.visualizer.diagnostics import LiveTrainingDiagnostics, GradientHealthStatus as H

class Identity(nn.Module):
    def forward(self,x):
        return x*1

@pytest.mark.parametrize("value,scale,status",[(1.,1.,H.HEALTHY),(1.,1e-8,H.WARNING_VANISHING),(1.,100.,H.WARNING_EXPLODING),(1.,float("nan"),H.CRITICAL_NAN_INF),(0.,1.,H.WARNING_DEAD_NEURONS)])
def test_health_states(value,scale,status):
    m=Identity()
    d=LiveTrainingDiagnostics(m,history_len=2)
    try:
        assert d.get_snapshot()["latest_loss"] is None
        for step in range(3):
            with d.observe_step(step,loss=float(step)):
                m(torch.full((4,),value,requires_grad=True)).sum().mul(scale).backward()
        s=d.get_snapshot()
        assert s["health_status"]==status
        assert s["step"]==2 and s["loss_history"]==[1.,2.]
        assert s["latest_loss"]==2.
        assert s["avg_step_time_ms"]>=0
        assert len(s["layers"])==1
        assert len(s["alerts"])==(0 if status==H.HEALTHY else 1)
        if status!=H.CRITICAL_NAN_INF:
            assert s["layers"][""]["latest_grad_rms"]==pytest.approx(abs(scale))
        assert s["layers"][""]["dead_neuron_ratio"]==(1. if value==0 else 0.)
    finally:
        d.close()
    assert not m._forward_hooks
    d.close()

class TupleOut(nn.Module):
    def forward(self,x):
        return ("meta",x*2)

class TextOut(nn.Module):
    def forward(self,x):
        return "meta"

@pytest.mark.parametrize("factory",[TupleOut,TextOut])
def test_forward_only_observation(factory):
    m=factory()
    d=LiveTrainingDiagnostics(m)
    try:
        with d.observe_step(1):
            with torch.no_grad():
                m(torch.ones(2))
        s=d.get_snapshot()
        assert s["step"]==1
        assert s["active_bottleneck_layer"] is None
        assert s["gmax"]==1.
        if factory is TupleOut:
            assert s["layers"][""]["latest_act_rms"]==2.
        else:
            assert s["layers"]=={}
        with pytest.raises(RuntimeError,match="caller failure"):
            with d.observe_step(2):
                m(torch.ones(2))
                raise RuntimeError("caller failure")
        assert d.get_snapshot()["step"]==1
    finally:
        d.close()

def test_invalid_history_and_alert_limit():
    with pytest.raises(ValueError,match="history_len"):
        LiveTrainingDiagnostics(Identity(),history_len=0)
    d=LiveTrainingDiagnostics(Identity(),history_len=1)
    try:
        for step in range(60):
            with d.observe_step(step):
                x=torch.ones(2,requires_grad=True)
                d.model(x).sum().mul(100. if step%2==0 else 1e-8).backward()
        s=d.get_snapshot()
        assert len(s["alerts"])==50
        assert s["alerts"][0]["step"]==10
    finally:
        d.close()


def test_unobserved_forward_and_backward_do_not_leak():
    m=Identity()
    d=LiveTrainingDiagnostics(m)
    try:
        m(torch.zeros(4,requires_grad=True)).sum().mul(1000.).backward()
        assert d.get_snapshot()["layers"]=={}
        with d.observe_step(1):
            with torch.no_grad():
                m(torch.ones(4))
        s=d.get_snapshot()
        assert s["health_status"]==H.HEALTHY
        assert s["active_bottleneck_layer"] is None
        assert s["layers"][""]["latest_grad_rms"]==0.
        assert s["layers"][""]["dead_neuron_ratio"]==0.
        assert not s["alerts"]
    finally:
        d.close()


def test_delayed_backward_and_failed_step_are_isolated():
    m=Identity()
    d=LiveTrainingDiagnostics(m)
    try:
        with d.observe_step(1):
            delayed=m(torch.ones(4,requires_grad=True)).sum()
        with d.observe_step(2):
            delayed.mul(1000.).backward()
            m(torch.ones(4,requires_grad=True)).sum().backward()
        s=d.get_snapshot()
        assert s["health_status"]==H.HEALTHY
        assert s["layers"][""]["latest_grad_rms"]==1.
        with pytest.raises(RuntimeError,match="caller failure"):
            with d.observe_step(3):
                m(torch.zeros(4,requires_grad=True)).sum().mul(1000.).backward()
                raise RuntimeError("caller failure")
        assert d.get_snapshot()==s
        with d.observe_step(4):
            with pytest.raises(RuntimeError,match="must not overlap"):
                with d.observe_step(5):
                    pass
            with torch.no_grad():
                m(torch.ones(4))
        final=d.get_snapshot()
        assert final["step"]==4
        assert final["active_bottleneck_layer"] is None
        assert final["health_status"]==H.HEALTHY
        assert not final["alerts"]
    finally:
        d.close()
