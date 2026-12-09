"""Regression checks for the optional finite CPU NumPy reduction backend."""
import copy
import pytest
import torch
from torch import nn
from graphyco.observer.grad_observer import compute_tensor_stats
from graphyco.bridge.grad_bridge import DynamicExecutionBridge, LiveTrainingMonitor

@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("kind",["empty","zero","singleton","random","transposed","nonfinite","extreme","rounding","tiny","large"])
def test_numpy_stats_parity(dtype,kind):
    g=torch.Generator().manual_seed(42)
    fixtures={
        "empty":torch.empty(0,dtype=dtype),
        "zero":torch.zeros(8,dtype=dtype),
        "singleton":torch.tensor([2.0],dtype=dtype),
        "random":torch.randn(1024,generator=g,dtype=dtype),
        "transposed":torch.randn(7,11,generator=g,dtype=dtype).t(),
        "nonfinite":torch.tensor([float("nan"),float("inf"),float("-inf"),0.0],dtype=dtype),
        "extreme":torch.tensor([1e9,-1e9,1.0],dtype=dtype),
        "rounding":torch.tensor([0.00005],dtype=dtype),
        "tiny":torch.tensor([1e-20,-1e-20],dtype=dtype),
        "large":torch.ones(65537,dtype=dtype),
    }
    x=fixtures[kind]
    a=compute_tensor_stats(x,backend="cpu").to_dict()
    b=compute_tensor_stats(x,backend="cpu_numpy").to_dict()
    for k,v in a.items():
        if isinstance(v,float):
            assert b[k]==pytest.approx(v,rel=1e-10,abs=1e-10),(kind,k)
        else:
            assert b[k]==v,(kind,k)

@pytest.mark.parametrize("mode",["trace","module"])
def test_numpy_bridge_training_parity(mode):
    torch.manual_seed(123)
    a=nn.Sequential(nn.Linear(4,8),nn.Tanh(),nn.Linear(8,2))
    b=copy.deepcopy(a)
    x=torch.randn(4,4)
    y=torch.randn(4,2)
    opt_a=torch.optim.SGD(a.parameters(),lr=.02)
    opt_b=torch.optim.SGD(b.parameters(),lr=.02)
    aa=DynamicExecutionBridge(a,mode=mode,stats_backend="cpu")
    bb=DynamicExecutionBridge(b,mode=mode,stats_backend="cpu_numpy")
    try:
        for _ in range(3):
            s=aa.step(x,target=y,loss_fn=nn.MSELoss(),optimizer=opt_a)
            t=bb.step(x,target=y,loss_fn=nn.MSELoss(),optimizer=opt_b)
            assert s.node_records.keys()==t.node_records.keys()
            assert s.edge_records.keys()==t.edge_records.keys()
            for n in s.node_records:
                for field in ("activation","activation_gradient","parameter_gradient"):
                    av,bv=getattr(s.node_records[n],field),getattr(t.node_records[n],field)
                    assert (av is None)==(bv is None)
                    if av is not None:
                        for k,v in av.to_dict().items():
                            assert bv.to_dict()[k]==pytest.approx(v,rel=1e-10,abs=1e-10) if isinstance(v,float) else bv.to_dict()[k]==v
            for n in s.edge_records:
                for k,v in s.edge_records[n].to_dict().items():
                    assert t.edge_records[n].to_dict()[k]==pytest.approx(v,rel=1e-10,abs=1e-10) if isinstance(v,float) else t.edge_records[n].to_dict()[k]==v
        for p,q in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(p,q,rtol=0,atol=0)
            torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
    finally:
        aa.close()
        bb.close()
