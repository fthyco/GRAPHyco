"""Matched-output integration benchmark against FX + NetworkX + native hooks."""
import json
import math
import statistics
import sys
import time
from pathlib import Path

import networkx as nx
import torch
from torch import nn
from torch.fx import symbolic_trace
from graphyco.bridge.grad_bridge import monitor_model
from graphyco.bridge.torch_bridge import trace_to_graph
from graphyco.core.structural_reference import directed_node_betweenness, pairwise_reachability_ablation_loss

class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Linear(8,8)
        self.b=nn.Tanh()
        self.c=nn.Linear(8,8)
    def forward(self,x):
        return self.c(self.b(self.a(x)))+x

class BranchCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Conv2d(3,4,3,padding=1)
        self.b=nn.Conv2d(3,4,1)
        self.c=nn.ReLU()
        self.d=nn.Conv2d(4,2,1)
    def forward(self,x):
        return self.d(self.c(self.a(x)+self.b(x)))

def cases():
    torch.manual_seed(42)
    for name,model,shape in [
        ("mlp",nn.Sequential(nn.Linear(8,16),nn.Tanh(),nn.Linear(16,8)),(4,8)),
        ("residual",Residual(),(4,8)),
        ("branch_cnn",BranchCNN(),(2,3,8,8)),
    ]:
        model.eval()
        x=torch.randn(*shape)
        with torch.no_grad():
            target=torch.randn_like(model(x))
        yield name,model,x,target

def rms(t):
    return float(t.detach().double().square().mean().sqrt())

def reference(model,x,y,joint):
    traced=symbolic_trace(model)
    g=nx.DiGraph()
    g.add_nodes_from(n.name for n in traced.graph.nodes)
    g.add_edges_from((a.name,b.name) for b in traced.graph.nodes for a in b.all_input_nodes)
    pairs={(a,b) for a in g for b in nx.descendants(g,a)}
    ablation={}
    for v in g:
        reduced=g.copy()
        reduced.remove_node(v)
        eligible={(a,b) for a,b in pairs if v not in (a,b)}
        surviving={(a,b) for a in reduced for b in nx.descendants(reduced,a)}
        ablation[v]=len(eligible-surviving)/len(eligible) if eligible else 0.0
    result={"nodes":sorted(g),"edges":sorted(g.edges),"bc":nx.betweenness_centrality(g,normalized=True),"ablation":ablation}
    if joint:
        records={}
        handles=[]
        call_nodes=[n for n in traced.graph.nodes if n.op=="call_module"]
        assert len({str(n.target) for n in call_nodes})==len(call_nodes)
        def hook(name):
            def f(mod,args,out):
                records[name]={"act":rms(out)}
                out.register_hook(lambda grad:records[name].update(grad=rms(grad)))
            return f
        try:
            for n in call_nodes:
                handles.append(model.get_submodule(str(n.target)).register_forward_hook(hook(n.name)))
            loss=nn.functional.mse_loss(model(x.clone().requires_grad_(True)),y)
            torch.autograd.grad(loss,tuple(model.parameters()))
        finally:
            for h in handles:
                h.remove()
        result["telemetry"]=records
    return result

def integrated(model,x,y,joint):
    if joint:
        obs=monitor_model(model,x,loss_fn=lambda out:nn.functional.mse_loss(out,y),mode="trace")
        s=obs.graph_state
    else:
        s=trace_to_graph(model)
    result={"nodes":sorted(s.nodes),"edges":sorted((e.source,e.target) for e in s.edges),
            "bc":directed_node_betweenness(s),"ablation":pairwise_reachability_ablation_loss(s)}
    if joint:
        result["telemetry"]={name:{"act":rec.activation.rms,"grad":rec.activation_gradient.rms}
                             for name,rec in obs.node_records.items() if rec.node_type=="call_module"}
    return result

def compare(a,b):
    assert a["nodes"]==b["nodes"] and a["edges"]==b["edges"]
    for key in ("bc","ablation"):
        assert a[key].keys()==b[key].keys()
        assert all(math.isclose(a[key][n],b[key][n],rel_tol=1e-12,abs_tol=1e-12) for n in a[key])
    if "telemetry" in a:
        assert a["telemetry"].keys()==b["telemetry"].keys()
        for n in a["telemetry"]:
            for key in ("act","grad"):
                assert math.isclose(a["telemetry"][n][key],b["telemetry"][n][key],rel_tol=1e-5,abs_tol=1e-7),(n,key,a["telemetry"][n],b["telemetry"][n])

def run(model,x,y,joint):
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    for p in model.parameters():
        p.grad=torch.full_like(p,0.125)
    grads=[(p.grad,p.grad.clone()) for p in model.parameters()]
    methods={"graphyco":integrated,"composite":reference}
    warm={k:f(model,x,y,joint) for k,f in methods.items()}
    compare(warm["graphyco"],warm["composite"])
    times={k:[] for k in methods}
    for trial in range(5):
        order=list(methods) if trial%2==0 else list(reversed(methods))
        for k in order:
            started=time.perf_counter()
            result=methods[k](model,x,y,joint)
            times[k].append(1000*(time.perf_counter()-started))
            compare(result,warm["graphyco"])
    for k,v in model.state_dict().items():
        torch.testing.assert_close(v,before[k],rtol=0,atol=0)
    for p,(obj,value) in zip(model.parameters(),grads):
        assert p.grad is obj
        torch.testing.assert_close(p.grad,value,rtol=0,atol=0)
    med={k:statistics.median(v) for k,v in times.items()}
    return {"nodes":len(warm["graphyco"]["nodes"]),"edges":len(warm["graphyco"]["edges"]),
            "leaf_records":len(warm["graphyco"].get("telemetry",{})),
            "raw_ms":times,"median_ms":med,"graphyco_to_composite_ratio":med["graphyco"]/med["composite"],
            "outputs_match":True}

def main():
    torch.set_num_threads(1)
    report={"torch":torch.__version__,"networkx":nx.__version__,"cases":{},"failures":[]}
    for name,model,x,y in cases():
        for joint in (False,True):
            key=name+("_joint" if joint else "_static")
            try:
                report["cases"][key]=run(model,x,y,joint)
            except Exception as exc:
                report["failures"].append({"case":key,"error":repr(exc)})
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    if report["failures"] or len(report["cases"])!=6:
        raise SystemExit(1)

if __name__=="__main__":
    main()
