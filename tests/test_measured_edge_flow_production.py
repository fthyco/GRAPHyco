"""Independent tensor oracles for the opt-in measured replay contract."""
import copy
import math
import json
import pytest
import torch
from torch import nn

from graphyco.observer.measured_flow import measure_edge_flow, measured_flow_report, SCHEMA

class Fan(nn.Module):
    def forward(self,x):return x*2+x*3

class Repeat(nn.Module):
    def forward(self,x):return x+x

class Broadcast(nn.Module):
    def forward(self,x):
        a=x[:,0:1]
        b=x[:,1:]
        return a*b

def row(s,source,target):
    return s["edge_flow"][source+"->"+target]

def rms(x):
    return float(x.detach().double().square().mean().sqrt())

def test_fanout_exact_per_port_and_original_untouched():
    m=Fan().eval();x=torch.tensor([1.,-3.],requires_grad=True);x.grad=torch.ones_like(x)
    rng=torch.random.get_rng_state().clone()
    s=measure_edge_flow(m,x)
    for target,k in [("mul",2.),("mul_1",3.)]:
        r=row(s,"x",target)
        assert r["forward_rms"]==pytest.approx(rms(x))
        assert r["backward_rms"]==k
        assert r["contribution_rms"]==pytest.approx(rms(x*k))
        assert r["observed"]==dict(forward=True,backward=True,contribution=True)
    assert s["nodes"]["x"]["activation_gradient"]["rms"]==5
    assert torch.equal(x.grad,torch.ones_like(x))
    assert torch.equal(rng,torch.random.get_rng_state())
    assert s["flow_contract"]["native_live"] is False
    assert s["flow_contract"]["schema"]==SCHEMA
    assert not s["flow_contract"]["relu_replay_transformations"]

def test_repeated_arguments_preserve_occurrences():
    x=torch.tensor([2.,4.])
    s=measure_edge_flow(Repeat().eval(),x)
    r=row(s,"x","add")
    assert len(r["port_ids"])==2
    assert r["aggregation"]=="pooled_rms_all_ports"
    p=[s["edge_ports"][k] for k in r["port_ids"]]
    assert p[0]["argument_path"]!=p[1]["argument_path"]
    assert [v["backward_rms"] for v in p]==[1.,1.]
    assert r["backward_rms"]==1.
    assert s["nodes"]["x"]["activation_gradient"]["rms"]==2.
    assert all(len(g)>0 for g in s["port_events"]["backward"])

def test_broadcast_independent_tensor_oracle():
    x=torch.tensor([[1.,2.,3.],[4.,5.,6.]])
    s=measure_edge_flow(Broadcast().eval(),x)
    a=x[:,0:1].clone().requires_grad_();b=x[:,1:].clone().requires_grad_()
    ga,gb=torch.autograd.grad((a*b).sum(),(a,b))
    for key,t,g in [("getitem",a,ga),("getitem_1",b,gb)]:
        r=row(s,key,"mul")
        assert r["forward_rms"]==pytest.approx(rms(t))
        assert r["backward_rms"]==pytest.approx(rms(g))
        assert r["contribution_rms"]==pytest.approx(rms(t*g))

def test_zero_and_no_gradient_distinct():
    class Model(nn.Module):
        def forward(self,x):
            return x*0+x.detach()
    s=measure_edge_flow(Model().eval(),torch.ones(2))
    assert row(s,"x","mul")["backward_rms"]==0.
    assert row(s,"detach","add")["forward_rms"]==1.
    assert row(s,"detach","add")["backward_rms"] is None
    assert row(s,"detach","add")["observed"]["backward"] is False

def test_native_model_eval_replay_and_input_parameter_gradient_ownership():
    torch.manual_seed(42)
    model=nn.Sequential(nn.Linear(4,8),nn.BatchNorm1d(8),nn.ReLU(inplace=True),nn.Linear(8,2)).eval()
    x=torch.randn(3,4)
    before={k:v.clone() for k,v in model.state_dict().items()}
    for p in model.parameters():p.grad=torch.ones_like(p)
    prior=[p.grad for p in model.parameters()]
    with pytest.raises(ValueError,match="inplace"):measure_edge_flow(model,x)
    s=measure_edge_flow(model,x,lambda y:y.square().mean(),allow_relu_replay=True)
    assert model[2].inplace
    for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
    for p,g in zip(model.parameters(),prior):assert p.grad is g
    assert all(v<=2e-5 for v in s["flow_contract"]["parity_max_abs"].values())
    assert s["flow_contract"]["relu_replay_transformations"]
    model.train()
    with pytest.raises(ValueError,match="eval-mode"):measure_edge_flow(model,x)

def test_report_and_unsupported_mutation():
    class Mutation(nn.Module):
        def forward(self,x):return x.add_(1)
    with pytest.raises(ValueError,match="mutating"):measure_edge_flow(Mutation().eval(),torch.ones(2))
    m=Fan().eval()
    a=measure_edge_flow(m,torch.ones(2),step=3)
    b=measure_edge_flow(m,torch.ones(2)*2,step=9)
    d=measured_flow_report([a,b])
    assert d["flow_contract"]["schema"]==SCHEMA
    assert [v["step"] for v in d["step_trajectories"]["Measured diagnostic replay"]]==[3,9]
    json.dumps(d,allow_nan=False)
    with pytest.raises(ValueError,match="increase"):measured_flow_report([b,a])

def test_real_resnet_and_densenet_cpu_replay():
    models=pytest.importorskip("torchvision.models")
    torch.manual_seed(42);torch.set_num_threads(1)
    x=torch.randn(1,3,32,32)
    for factory in (models.resnet18,models.densenet121):
        m=factory(weights=None).eval()
        # torchvision ResNet uses += inside a traced BasicBlock, which FX
        # lowers to nonmutating operator.add. Any parity failure is blocking.
        s=measure_edge_flow(m,x,lambda y:y[:,0].sum(),allow_relu_replay=True)
        assert len(s["edge_flow"])==len(s["static_graph"]["edges"])
        assert s["flow_contract"]["coverage"]["forward"]>0
        assert s["flow_contract"]["coverage"]["backward"]>0
        assert all(math.isfinite(v) for v in s["flow_contract"]["parity_max_abs"].values())
