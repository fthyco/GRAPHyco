"""Fixed-split trained Digits use cases; calibration scores and held-out interventions."""
import json
import math
import statistics
import sys
from pathlib import Path
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr
from torch.fx import symbolic_trace
from graphyco.bridge.grad_bridge import LiveTrainingMonitor, monitor_model
from graphyco.bridge.torch_bridge import trace_to_graph
from graphyco.core.structural_reference import directed_node_betweenness, pairwise_reachability_ablation_loss

SEEDS=(42,123,456,789,1000)
NAMES=("a","b","c","d")
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Sequential(nn.Linear(64,24),nn.Tanh())
        self.b=nn.Sequential(nn.Linear(64,24),nn.Tanh())
        self.c=nn.Sequential(nn.Linear(24,24),nn.Tanh())
        self.d=nn.Sequential(nn.Linear(24,24),nn.Tanh())
        self.head=nn.Linear(48,10)
    def forward(self,x):
        x=x.flatten(1)
        a,b=self.a(x),self.b(x)
        c,d=self.c(a+b),self.d(b)
        return self.head(torch.cat((a+c,d),1))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Sequential(nn.Conv2d(1,12,3,padding=1),nn.ReLU())
        self.b=nn.Sequential(nn.Conv2d(12,12,3,padding=1),nn.ReLU())
        self.c=nn.Sequential(nn.Conv2d(12,12,3,padding=1),nn.ReLU())
        self.d=nn.Sequential(nn.Conv2d(12,12,1),nn.ReLU())
        self.head=nn.Linear(24*4*4,10)
        self.pool=nn.AvgPool2d(2)
    def forward(self,x):
        a=self.a(x)
        b=self.b(a)
        c=self.c(a+b)
        d=self.d(b)
        return self.head(self.pool(torch.cat((a+c,d),1)).flatten(1))

def dataset():
    d=load_digits()
    x=torch.tensor(d.images[:,None]/16,dtype=torch.float32)
    y=torch.tensor(d.target,dtype=torch.long)
    train,remaining=train_test_split(list(range(len(y))),test_size=.4,random_state=2026,stratify=d.target)
    cal,test=train_test_split(remaining,test_size=.5,random_state=2026,stratify=d.target[remaining])
    assert not(set(train)&set(cal) or set(train)&set(test) or set(cal)&set(test))
    return {k:(x[v],y[v]) for k,v in (("train",train),("cal",cal),("test",test))}, {"train":len(train),"calibration":len(cal),"test":len(test)}

def evaluate(m,xy):
    with torch.no_grad():
        x,y=xy
        z=m(x)
        return {"loss":float(nn.functional.cross_entropy(z,y)),"accuracy":float((z.argmax(1)==y).float().mean())}

def rms(x):
    return float(x.detach().double().square().mean().sqrt())

def run(factory,seed,sets):
    torch.manual_seed(seed)
    m=factory()
    opt=torch.optim.Adam(m.parameters(),lr=.003)
    monitor=LiveTrainingMonitor(m,mode="module",log_interval=1,max_history_steps=4)
    train_x,train_y=sets["train"]
    trajectory=[]
    step=0
    try:
        for epoch in range(1,31):
            for batch,idx in enumerate(torch.randperm(len(train_y)).split(64)):
                def update():
                    opt.zero_grad(set_to_none=True)
                    loss=nn.functional.cross_entropy(m(train_x[idx]),train_y[idx])
                    loss.backward()
                    opt.step()
                if epoch in (1,10,20,30) and batch==0:
                    with monitor.observe(step):
                        update()
                    s=monitor.get_latest_state()
                    trajectory.append({"epoch":epoch,"step":step,"train_batch":evaluate(m,(train_x[idx],train_y[idx])),"snapshot":s.to_dict()})
                else:
                    update()
                step+=1
    finally:
        monitor.close()
    m.eval()
    losses={k:evaluate(m,v) for k,v in sets.items()}
    graph=trace_to_graph(m)
    fx=symbolic_trace(m)
    ids={name:next(n.name for n in fx.graph.nodes if n.op=="call_module" and str(n.target)==name+".1") for name in NAMES}
    depth={}
    for n in fx.graph.nodes:
        depth[n.name]=max((depth[p.name]+1 for p in n.all_input_nodes),default=0)
    bc=directed_node_betweenness(graph)
    ab=pairwise_reachability_ablation_loss(graph)
    x,y=sets["cal"]
    native={}
    handles=[]
    def hook(name):
        def record(mod,args,out):
            native[name]={"act":rms(out)}
            out.register_hook(lambda grad:native[name].update(grad=rms(grad)))
        return record
    try:
        for name in NAMES:
            handles.append(getattr(m,name).register_forward_hook(hook(name)))
        torch.autograd.grad(nn.functional.cross_entropy(m(x),y),tuple(m.parameters()))
    finally:
        for h in handles:h.remove()
    s=monitor_model(m,x,mode="trace",loss_fn=lambda out:nn.functional.cross_entropy(out,y))
    rows={}
    for name,nid in ids.items():
        rec=s.node_records[nid]
        a,g=rec.activation.rms,rec.activation_gradient.rms
        assert math.isclose(a,native[name]["act"],rel_tol=1e-5,abs_tol=1e-7)
        assert math.isclose(g,native[name]["grad"],rel_tol=1e-5,abs_tol=1e-7)
        h=getattr(m,name).register_forward_hook(lambda mod,args,out:torch.zeros_like(out))
        try:
            masked=evaluate(m,sets["test"])
        finally:h.remove()
        rows[name]={"delta_loss":masked["loss"]-losses["test"]["loss"],"delta_accuracy":masked["accuracy"]-losses["test"]["accuracy"],"scores":{
            "betweenness":bc[nid],"reachability":ab[nid],"degree":sum(e.source==nid or e.target==nid for e in graph.edges),"gradient_rms":g,"magnitude_product":a*g,"parameters":sum(p.numel() for p in getattr(m,name).parameters()),"depth":depth[nid]}}
    d=[rows[n]["delta_loss"] for n in NAMES]
    ranks={}
    for key in rows["a"]["scores"]:
        vals=[rows[n]["scores"][key] for n in NAMES]
        assert all(math.isfinite(z) for z in d+vals)
        rho=float(spearmanr(vals,d).statistic) if len(set(vals))>1 and len(set(d))>1 else None
        top=statistics.mean(v for z,v in zip(vals,d) if math.isclose(z,max(vals),rel_tol=1e-12,abs_tol=1e-12))
        ranks[key]={"rho":rho,"regret":max(d)-top,"top_delta":top}
    ranks["random"]={"rho":None,"regret":max(d)-statistics.mean(d),"top_delta":statistics.mean(d)}
    return {"seed":seed,"losses":losses,"branches":rows,"rankings":ranks,"trajectory":trajectory}

def main():
    torch.set_num_threads(1)
    sets,counts=dataset()
    report={"dataset":"sklearn Digits","split":counts,"cases":{},"failures":[]}
    for family,factory in (("mlp",MLP),("cnn",CNN)):
        for seed in SEEDS:
            name=f"{family}_{seed}"
            try:report["cases"][name]=run(factory,seed,sets)
            except Exception as e:report["failures"].append({"case":name,"error":repr(e)})
    compact={k:{x:v[x] for x in ("seed","losses","branches","rankings")} for k,v in report["cases"].items()}
    report["aggregate"]={}
    for family in ("mlp","cnn"):
        cases=[v for k,v in report["cases"].items() if k.startswith(family+"_")]
        if cases:
            ranks={}
            for key in cases[0]["rankings"]:
                rs=[c["rankings"][key] for c in cases]
                rhos=[r["rho"] for r in rs if r["rho"] is not None]
                ranks[key]={"median_rho":statistics.median(rhos) if rhos else None,"defined":len(rhos),"median_regret":statistics.median(r["regret"] for r in rs)}
            report["aggregate"][family]={"count":len(cases),"median_test_accuracy":statistics.median(c["losses"]["test"]["accuracy"] for c in cases),"rankings":ranks}
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"split":counts,"cases":compact,"aggregate":report["aggregate"],"failures":report["failures"]},indent=2))
    if report["failures"] or len(report["cases"])!=10:raise SystemExit(1)
if __name__=="__main__":main()
