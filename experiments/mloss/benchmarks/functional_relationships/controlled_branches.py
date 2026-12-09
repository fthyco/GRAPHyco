"""Controlled trained-model branch interventions; all scores calibrated separately."""
import copy
import json
import math
import statistics
import sys
from pathlib import Path
from itertools import product

import torch
from torch import nn
from scipy.stats import spearmanr

from graphyco.bridge.grad_bridge import monitor_model
from graphyco.bridge.torch_bridge import trace_to_graph
from graphyco.core.structural_reference import directed_node_betweenness, pairwise_reachability_ablation_loss

SEEDS=(42,123,456,789,1000)
BRANCHES=("a","b","c","d")

class BranchNet(nn.Module):
    def __init__(self,layout):
        super().__init__()
        self.layout=layout
        for name in BRANCHES:
            setattr(self,name,nn.Sequential(nn.Linear(2,8),nn.Tanh()))
        self.head=nn.Linear(24,1)
    def forward(self,x):
        a=self.a(x[:,:2])
        b=self.b(x[:,2:])
        c=self.c(x[:,:2])
        d=self.d(x[:,2:])
        if self.layout==0:
            return self.head(torch.cat((a+b,a+c,d),dim=1))
        return self.head(torch.cat((d+c,d+b,a),dim=1))

def data(seed,task,n):
    g=torch.Generator().manual_seed(seed)
    x=torch.randn(n,4,generator=g)
    z=x[:,0:2] if task==0 else x[:,2:4]
    y=torch.sin(z[:,0:1])+0.5*z[:,1:2]
    return x,y

def mse(model,x,y):
    return nn.functional.mse_loss(model(x),y)

def rms(x):
    return float(x.detach().double().square().mean().sqrt())

# FX traces the Linear and Tanh children, not the Sequential wrapper.
# Each final activation call is the matching branch-output boundary.
def node_ids(model,state):
    from torch.fx import symbolic_trace
    traced=symbolic_trace(model)
    result={}
    for name in BRANCHES:
        matches=[n.name for n in traced.graph.nodes if n.op=="call_module" and str(n.target)==name+".1"]
        assert len(matches)==1 and matches[0] in state.nodes
        result[name]=matches[0]
    return result

def run(seed,layout,task):
    torch.manual_seed(seed)
    model=BranchNet(layout)
    train=data(seed*100+1,task,256)
    cal=data(seed*100+2,task,128)
    test=data(seed*100+3,task,256)
    opt=torch.optim.Adam(model.parameters(),lr=.02)
    for _ in range(240):
        opt.zero_grad(set_to_none=True)
        mse(model,*train).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        losses={name:float(mse(model,*xy)) for name,xy in (("train",train),("calibration",cal),("test",test))}
    state=trace_to_graph(model)
    ids=node_ids(model,state)
    bc=directed_node_betweenness(state)
    reach=pairwise_reachability_ablation_loss(state)
    native={}
    hooks=[]
    def hook(name):
        def f(mod,inputs,output):
            native[name]={"act":rms(output)}
            output.register_hook(lambda grad: native[name].update(grad=rms(grad)))
        return f
    try:
        for name in BRANCHES:
            hooks.append(getattr(model,name).register_forward_hook(hook(name)))
        # autograd.grad avoids modifying parameter .grad.
        loss=mse(model,*cal)
        torch.autograd.grad(loss,tuple(model.parameters()))
    finally:
        for h in hooks:
            h.remove()
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    grads=[(p.grad,None if p.grad is None else p.grad.clone()) for p in model.parameters()]
    observed=monitor_model(model,cal[0],loss_fn=lambda output:nn.functional.mse_loss(output,cal[1]),mode="trace")
    for k,v in model.state_dict().items():
        torch.testing.assert_close(v,before[k],rtol=0,atol=0)
    for p,(original,value) in zip(model.parameters(),grads):
        assert p.grad is original
        if value is not None:
            torch.testing.assert_close(p.grad,value,rtol=0,atol=0)
    rows={}
    for name in BRANCHES:
        nid=ids[name]
        rec=observed.node_records[nid]
        assert math.isclose(rec.activation.rms,native[name]["act"],rel_tol=1e-5,abs_tol=1e-7)
        assert math.isclose(rec.activation_gradient.rms,native[name]["grad"],rel_tol=1e-5,abs_tol=1e-7)
        h=getattr(model,name).register_forward_hook(lambda mod,args,out:torch.zeros_like(out))
        try:
            with torch.no_grad():
                masked=float(mse(model,*test))
        finally:
            h.remove()
        rows[name]={"node":nid,"masked_test_mse":masked,"delta":masked-losses["test"],
                   "scores":{"betweenness":bc[nid],"reachability":reach[nid],
                             "degree":sum(e.source==nid or e.target==nid for e in state.edges),
                             "gradient_rms":rec.activation_gradient.rms,
                             "magnitude_product":rec.activation.rms*rec.activation_gradient.rms}}
    deltas=[rows[k]["delta"] for k in BRANCHES]
    metrics={}
    for key in next(iter(rows.values()))["scores"]:
        scores=[rows[k]["scores"][key] for k in BRANCHES]
        assert all(math.isfinite(v) for v in scores+deltas)
        rho=None if len(set(scores))==1 or len(set(deltas))==1 else float(spearmanr(scores,deltas).statistic)
        top=max(scores)
        selected=[d for s,d in zip(scores,deltas) if math.isclose(s,top,rel_tol=1e-12,abs_tol=1e-12)]
        effect=statistics.mean(selected)
        metrics[key]={"spearman":rho,"top_delta":effect,"regret":max(deltas)-effect,"top_ties":len(selected)}
    metrics["random"]={"spearman":None,"top_delta":statistics.mean(deltas),"regret":max(deltas)-statistics.mean(deltas),"top_ties":4}
    assert all(math.isfinite(v) for v in losses.values())
    return {"seed":seed,"layout":layout,"task":task,"losses":losses,"branches":rows,"ranking":metrics}

def main():
    torch.set_num_threads(1)
    report={"torch":torch.__version__,"cases":[],"failures":[],"scope":"controlled synthetic functional association; exploratory"}
    for seed,layout,task in product(SEEDS,(0,1),(0,1)):
        try:
            report["cases"].append(run(seed,layout,task))
        except Exception as e:
            report["failures"].append({"seed":seed,"layout":layout,"task":task,"error":repr(e)})
    aggregate={}
    if report["cases"]:
        for name in report["cases"][0]["ranking"]:
            vals=[c["ranking"][name] for c in report["cases"]]
            rhos=[v["spearman"] for v in vals if v["spearman"] is not None]
            aggregate[name]={"defined_rho":len(rhos),"median_rho":statistics.median(rhos) if rhos else None,
                             "median_regret":statistics.median(v["regret"] for v in vals),
                             "median_top_delta":statistics.median(v["top_delta"] for v in vals)}
    report["aggregate"]=aggregate
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"cases":len(report["cases"]),"failures":report["failures"],"aggregate":aggregate},indent=2))
    if report["failures"] or len(report["cases"])!=20:
        raise SystemExit(1)

if __name__=="__main__":
    main()
