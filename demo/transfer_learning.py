"""Native pretrained DenseNet121 transfer learning and paired FX flow probes."""
import argparse, copy, hashlib, json, math, time
from pathlib import Path
import torch
from torch import nn
from torch.fx import symbolic_trace
import torchvision
from torchvision import transforms
from graphyco.observer.grad_observer import FXGradObserver
from graphyco.bridge.torch_bridge import _fx_to_graph
from graphyco.core.evaluation import evaluate, perturbation_profile
from graphyco.observer.grad_eval import evaluate_dynamic_flow
from graphyco.observer.analysis_policy import AnalysisPolicy
from graphyco.visualizer.renderer import Renderer, _json_safe
from graphyco.visualizer.query import compute_ablation_map

SEED=42
SAMPLES={1,10,25,50,51,75,100,101,125,150,175,200}
CHECKPOINTS={0,10,25,50,75,100,125,150,175,200}
def rms(x):
    if not isinstance(x,torch.Tensor) or not x.numel() or not x.is_floating_point(): return None
    x=x.detach().double()
    v=float(torch.linalg.vector_norm(x)/math.sqrt(x.numel()))
    return v if math.isfinite(v) else None
def key(e): return e[0]+"->"+e[1]
class Sink(dict):
    def __init__(self,events): super().__init__();self.events=events
    def __setitem__(self,k,v): super().__setitem__(k,v);self.events.append(key(k))
class Observer(FXGradObserver):
    def reset(self):
        super().reset();self.forward=[];self.backward=[];self.inputs={};self.status={};self.raw_edge_grads=Sink(self.backward)
    def run_node(self,n):
        occurrences=[]
        def visit(a):
            if isinstance(a,torch.fx.Node):occurrences.append(a.name)
            return a
        torch.fx.map_arg((n.args,n.kwargs),visit)
        group=[]
        for src in n.all_input_nodes:
            e=(src.name,n.name);v=self.env[src]
            if occurrences.count(src.name)!=1:self.status[e]="multiple_occurrences_unsupported"
            elif isinstance(v,torch.Tensor) and v.is_floating_point() and v.numel():
                self.inputs[e]=v.detach().clone();self.status[e]="direct_tensor";group.append(key(e))
            else:self.status[e]="unsupported_value"
        out=super().run_node(n)
        if group:self.forward.append(group)
        return out
    def flow(self,edges):
        rows={}
        for e in edges:
            a=self.inputs.get(e);g=self.raw_edge_grads.get(e) if self.status.get(e)=="direct_tensor" else None
            f,b=rms(a),rms(g);c=rms(a.double()*g.double()) if f is not None and b is not None and a.shape==g.shape else None
            rows[key(e)]={"forward_rms":f,"backward_rms":b,"contribution_rms":c,"shape":list(a.shape) if a is not None else None,"numel":a.numel() if a is not None else None,"status":self.status.get(e,"unobserved"),"observed":{"forward":f is not None,"backward":b is not None,"contribution":c is not None}}
        return rows,{"forward":[[k for k in group if rows[k]["observed"]["forward"]] for group in self.forward],"backward":[[k] for k in self.backward if rows[k]["observed"]["backward"]]}
def compare(a,b):
    torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
    return float((a.detach().double()-b.detach().double()).abs().max()) if a.numel() else 0.
def compare_named(a,b):
    assert set(a)==set(b)
    errs=[]
    for k in a:
        if a[k] is None or b[k] is None:assert a[k] is None and b[k] is None,k
        else:errs.append(compare(a[k],b[k]))
    return max(errs,default=0.)
def instrument(model,x,y,step,stage,graph):
    m=copy.deepcopy(model);m.zero_grad(set_to_none=True)
    for mod in m.modules():
        if isinstance(mod,nn.ReLU):mod.inplace=False
    tr=symbolic_trace(m)
    for n in tr.graph.nodes:
        if n.kwargs.get("inplace") is True:n.kwargs={**n.kwargs,"inplace":False}
    tr.recompile()
    actual=_fx_to_graph(m,tr)
    assert actual.to_dict()["nodes"]==graph.to_dict()["nodes"]
    assert actual.to_dict()["edges"]==graph.to_dict()["edges"]
    assert {id(p) for p in tr.parameters()}=={id(p) for p in m.parameters()}
    o=Observer(tr,record_edges=True);a=x.detach().clone().requires_grad_(True)
    start=time.perf_counter();logits=o.run(a);loss=nn.functional.cross_entropy(logits,y);loss.backward()
    o.capture_parameter_gradients();nodes,edge_stats=o.extract_records()
    flow,events=o.flow([(e.source,e.target) for e in graph.edges])
    elapsed=time.perf_counter()-start
    flat={}
    for nid,r in nodes.items():
        act,grad,param=(rms(o.raw_activations.get(nid)),rms(o.raw_activation_grads.get(nid)),rms(o.raw_param_grads.get(nid)))
        ratio=grad/act if act is not None and act>0 and grad is not None else None
        flat[nid]={"act_rms":act,"grad_rms":grad,"param_grad_rms":param,"ratio_grad_act":ratio,"observed":{"act_rms":act is not None,"grad_rms":grad is not None,"param_grad_rms":param is not None,"ratio_grad_act":ratio is not None}}
    row={"step":step,"stage":stage,"loss":float(loss.detach()),"batch_accuracy":float((logits.argmax(1)==y).float().mean()),"nodes":flat,"edges":{k:v["backward_rms"] for k,v in flow.items() if v["observed"]["backward"]},"edge_flow":flow,"flow_events":events}
    assert len(flow)==len(graph.edges)
    row["coverage"]={k:sum(v["observed"][k] for v in flow.values()) for k in ("forward","backward","contribution")}
    assert all(v==len(graph.edges) for v in row["coverage"].values()),row["coverage"]
    output=(logits.detach(),loss.detach(),a.grad.detach(),{k:p.grad for k,p in m.named_parameters()},{k:b.detach() for k,b in m.named_buffers()})
    o.reset()
    return row,nodes,edge_stats,output,elapsed
def stage_model(m,step):
    phase="Head adaptation" if step<=50 else "Partial fine-tune" if step<=100 else "Full fine-tune"
    m.train()
    for name,p in m.named_parameters():
        p.requires_grad_(name.startswith("classifier.") or (step>50 and name.startswith(("features.denseblock4.","features.norm5."))) or step>100)
    if step<=100:
        m.features.eval()
        if step>50:m.features.denseblock4.train();m.features.norm5.train()
    return phase
def batch(dataset,ids):
    pairs=[dataset[int(i)] for i in ids]
    return torch.stack([a for a,b in pairs]),torch.tensor([b for a,b in pairs],dtype=torch.long)
def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--data",type=Path,default=Path("data"));a=p.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=True);(out/"checkpoints").mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True)
    weights=torchvision.models.DenseNet121_Weights.IMAGENET1K_V1
    model=torchvision.models.densenet121(weights=weights)
    original_checkpoint=Path(torch.hub.get_dir())/"checkpoints"/weights.url.rsplit("/",1)[-1]
    sha=hashlib.sha256(original_checkpoint.read_bytes()).hexdigest()
    assert sha.startswith("a639ec97"),sha
    model.classifier=nn.Linear(model.classifier.in_features,10)
    graph=_fx_to_graph(model,symbolic_trace(model))
    assert len(graph.nodes)==433 and len(graph.edges)==967
    static=evaluate(graph);profile=perturbation_profile(graph)
    transform=transforms.Compose([transforms.Resize((64,64)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    train=torchvision.datasets.CIFAR10(str(a.data),train=True,download=True,transform=transform)
    test=torchvision.datasets.CIFAR10(str(a.data),train=False,download=True,transform=transform)
    # A fixed, balanced held-out diagnostic panel; not an accuracy benchmark.
    probe_ids=[test.targets.index(c) for c in range(10)]
    px,py=batch(test,probe_ids)
    order=torch.randperm(len(train),generator=torch.Generator().manual_seed(SEED))[:1600].tolist()
    opt=torch.optim.SGD([{"params":model.features.parameters(),"lr":.001},{"params":model.classifier.parameters(),"lr":.01}],momentum=.9)
    history={"Training batches":[],"Fixed held-out probe":[]};records={k:[] for k in history};last={};parity=[];losses=[]
    def append(name,row,nodes,edges):
        history[name].append(row);records[name].append(nodes)
        dyn=evaluate_dynamic_flow(graph_state=graph,node_records=nodes,edge_records=edges,static_perturbation_profile=profile,trajectory=records[name],analysis_policy=AnalysisPolicy())
        last[name]={"static_graph":graph.to_dict(),"static_evaluation":{**static,"perturbation_profile":profile},"dynamic_evaluation":dyn,"summary":dyn.get("summary",{}),"nodes":{k:v.to_dict() for k,v in nodes.items()},"edges":{key(k):v.to_dict() for k,v in edges.items()}}
    def probe(t,phase):
        # Eval mode, all gradients enabled, no optimizer: same test inputs
        # and measurement conditions at every checkpoint, independent of train freezing.
        m=copy.deepcopy(model).eval()
        for param in m.parameters():param.requires_grad_(True)
        row,nodes,edges,_,_=instrument(m,px,py,t,phase,graph)
        append("Fixed held-out probe",row,nodes,edges)
    def save(t):
        torch.save({"step":t,"model":model.state_dict(),"optimizer":opt.state_dict(),"weights_source":weights.url,"weights_sha256":sha},out/"checkpoints"/("step_%03d.pt"%t))
    provenance={"weights":weights.url,"weights_sha256":sha,"dataset":"CIFAR-10 official train/test","resize":[64,64],"seed":SEED,"batch":8,"training_indices":order,"probe_test_indices":probe_ids,"optimizer":"SGD momentum .9; head .01; backbone .001","schedule":"1-50 head; 51-100 denseblock4+norm5+head; 101-200 all","training_observations":"pre-update batch at sampled steps; original in-place native model trains; paired out-of-place copy records telemetry and must match native logits, loss, input/parameter gradients and buffers","probe_observations":"post-update eval-mode fixed test panel; all parameters require grad for comparable diagnostic sensitivity; no optimizer update","probe0":"ImageNet backbone with newly initialized CIFAR head, not a trained CIFAR classifier","timing":"event order, not physical duration","torch":torch.__version__,"torchvision":torchvision.__version__}
    (out/"provenance.json").write_text(json.dumps(provenance,indent=2))
    save(0);probe(0,"ImageNet backbone / new head")
    for t in range(1,201):
        phase=stage_model(model,t);x,y=batch(train,order[(t-1)*8:t*8])
        if t in SAMPLES:row,nodes,edges,ref,elapsed=instrument(model,x,y,t,phase,graph)
        a=x.detach().clone().requires_grad_(t in SAMPLES);opt.zero_grad(set_to_none=True);start=time.perf_counter()
        logits=model(a);loss=nn.functional.cross_entropy(logits,y);loss.backward()
        if t in SAMPLES:
            err={"step":t,"logits":compare(logits,ref[0]),"loss":compare(loss,ref[1]),"input_gradient":compare(a.grad,ref[2]),"parameter_gradient":compare_named({k:p.grad for k,p in model.named_parameters()},ref[3]),"buffer":compare_named(dict(model.named_buffers()),ref[4]),"instrument_seconds":elapsed,"native_seconds_before_update":time.perf_counter()-start}
            parity.append(err);append("Training batches",row,nodes,edges)
        opt.step()
        losses.append({"step":t,"stage":phase,"loss":float(loss.detach()),"batch_accuracy":float((logits.argmax(1)==y).float().mean())})
        if t in CHECKPOINTS:probe(t,phase)
        if t in (50,100,200):save(t)
        if t%10==0:print("step",t,phase,losses[-1]["loss"],flush=True)
    payload={"architectures":last,"step_trajectories":history,"ablation_validation":{k:compute_ablation_map(graph) for k in history},"flow_contract":provenance}
    (out/"flow.json").write_text(json.dumps(_json_safe(payload),allow_nan=False,separators=(",",":")))
    (out/"training_metrics.json").write_text(json.dumps(losses,indent=2))
    (out/"parity.json").write_text(json.dumps(parity,indent=2))
    (out/"summary.json").write_text(json.dumps({"updates":200,"training_observations":len(history["Training batches"]),"fixed_probe_checkpoints":len(history["Fixed held-out probe"]),"nodes":len(graph.nodes),"edges":len(graph.edges),"parameters":sum(p.numel() for p in model.parameters()),"max_parity_error":{k:max(r[k] for r in parity) for k in ("logits","loss","input_gradient","parameter_gradient","buffer")}},indent=2))
    # Reuse the installed production renderer and add the experimental measured-flow presentation.
    html=Renderer().assemble(payload)
    extra=Path(__file__).with_name("transfer_flow.js").read_text()
    assert "</body></html>" in html
    html=html.replace("</body></html>","<script>\n"+extra+"\n</script></body></html>",1)
    (out/"DenseNet121_transfer.html").write_text(html)
if __name__=="__main__":main()
