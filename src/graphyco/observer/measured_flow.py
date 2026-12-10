"""Opt-in CPU FX diagnostic replay with per-occurrence measured edge telemetry.

The caller's live model is never instrumented. This is an isolated, eval-mode
probe, not native training telemetry. Unsupported configurations fail closed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import defaultdict
from typing import Any, Callable, Iterable, Optional

import torch
from torch import nn
from torch.fx import Interpreter, Node, symbolic_trace

from ..bridge.torch_bridge import _fx_to_graph
from ..core.evaluation import evaluate
from .grad_observer import DynamicNodeRecord, compute_tensor_stats
from .grad_eval import evaluate_dynamic_flow
from .analysis_policy import AnalysisPolicy

SCHEMA = "graphyco.measured-edge-flow.v1"
SUPPORTED_DTYPES = (torch.float32, torch.float64)

def _valid_tensor(t):
    return isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.layout == torch.strided and t.dtype in SUPPORTED_DTYPES

def _rms(t):
    if not _valid_tensor(t) or not t.numel():
        return None
    x=t.detach().double()
    if not bool(torch.isfinite(x).all()):
        return None
    # Scale before squaring to avoid spurious overflow in finite inputs.
    scale=float(x.abs().max())
    if scale==0:
        return 0.0
    value=scale*float((x/scale).square().mean().sqrt())
    return value if math.isfinite(value) else None

def _status(t):
    if not isinstance(t,torch.Tensor):return "not_tensor"
    if not _valid_tensor(t):return "unsupported_dtype_device_layout"
    if not t.numel():return "empty"
    if not bool(torch.isfinite(t).all()):return "nonfinite"
    return "observed"

def _id(source,target,arg_path,output_path):
    return json.dumps([source,target,arg_path,output_path],separators=(",",":"),ensure_ascii=True)

def _walk(value,fn,path=()):
    """Preserve supported container structure and record paths."""
    if isinstance(value,tuple):
        vals=[_walk(v,fn,path+(i,)) for i,v in enumerate(value)]
        return type(value)(*vals) if hasattr(value,"_fields") else tuple(vals)
    if isinstance(value,list):
        return [_walk(v,fn,path+(i,)) for i,v in enumerate(value)]
    if isinstance(value,dict):
        if any(not isinstance(k,(str,int)) for k in value):
            raise ValueError("Unsupported dictionary key in FX port path")
        return {k:_walk(v,fn,path+(k,)) for k,v in value.items()}
    if isinstance(value,slice):
        return slice(*[_walk(v,fn,path+(k,)) for k,v in zip(("start","stop","step"),(value.start,value.stop,value.step))])
    return fn(value,path)

class _PortObserver(Interpreter):
    def __init__(self,gm):
        super().__init__(gm)
        self.ports={}
        self.activations={}
        self.node_gradients={}
        self.events={"forward":[],"backward":[]}
        self.node_modules={}
    def run_node(self,n):
        current=[]
        def replace(ref,argpath):
            if not isinstance(ref,Node):return ref
            def tap(v,outpath):
                pid=_id(ref.name,n.name,argpath,outpath)
                status=_status(v)
                row={"id":pid,"source":ref.name,"target":n.name,"argument_path":list(argpath),"output_path":list(outpath),
                     "shape":list(v.shape) if isinstance(v,torch.Tensor) else None,
                     "numel":v.numel() if isinstance(v,torch.Tensor) else None,
                     "dtype":str(v.dtype) if isinstance(v,torch.Tensor) else None,
                     "forward_rms":_rms(v),"backward_rms":None,"contribution_rms":None,
                     "status":{"forward":status,"backward":"not_observed","contribution":"not_observed"}}
                self.ports[pid]=row
                if row["forward_rms"] is not None:
                    current.append(pid)
                if not _valid_tensor(v) or not v.numel() or not v.requires_grad:
                    row["status"]["backward"]="no_gradient_path" if _valid_tensor(v) and not v.requires_grad else status
                    return v
                # Distinct autograd view per occurrence; do not clone to hide
                # aliasing/mutation. Mutating operations are excluded below.
                a=v.detach().clone()
                port=v.view_as(v)
                def observe(g):
                    row["backward_rms"]=_rms(g)
                    row["status"]["backward"]=_status(g)
                    if row["forward_rms"] is not None and row["backward_rms"] is not None and a.shape==g.shape:
                        row["contribution_rms"]=_rms(a.double()*g.detach().double())
                        row["status"]["contribution"]="observed" if row["contribution_rms"] is not None else "nonfinite_product"
                    self.events["backward"].append([pid])
                    return None
                port.register_hook(observe)
                return port
            return _walk(self.env[ref],tap)
        args=_walk(n.args,replace,("args",));kwargs=_walk(n.kwargs,replace,("kwargs",))
        if current:self.events["forward"].append(current)
        out=getattr(self,n.op)(n.target,args,kwargs)
        # Preserve the historical first-tensor node-record semantics.
        t=out if isinstance(out,torch.Tensor) else next((v for v in out if isinstance(v,torch.Tensor)),None) if isinstance(out,(list,tuple)) else None
        if _valid_tensor(t):
            self.activations[n.name]=t.detach().clone()
            if t.requires_grad:
                t.register_hook(lambda g,name=n.name:self.node_gradients.__setitem__(name,g.detach().clone()))
        if n.op=="call_module":
            self.node_modules[n.name]=self.module.get_submodule(str(n.target))
        return out
    def records(self,grads):
        result={}
        for n in self.module.graph.nodes:
            act=compute_tensor_stats(self.activations.get(n.name))
            grad=compute_tensor_stats(self.node_gradients.get(n.name))
            p=self.node_modules.get(n.name)
            pg=[grads[id(v)].detach().flatten().double() for v in p.parameters(recurse=False) if grads.get(id(v)) is not None] if p is not None else []
            param=compute_tensor_stats(torch.cat(pg)) if pg else None
            ratio=grad.rms/(act.rms+1e-8) if act is not None and grad is not None else None
            result[n.name]=DynamicNodeRecord(n.name,n.op,act,grad,param,ratio,bool(p is not None and list(p.parameters(recurse=False))))
        return result
    def edge_rows(self,graph):
        by_edge=defaultdict(list)
        for row in self.ports.values():
            row["observed"]={m:row[m+"_rms"] is not None for m in ("forward","backward","contribution")}
            by_edge[(row["source"],row["target"])].append(row)
        out={}
        for e in graph.edges:
            ports=by_edge[(e.source,e.target)]
            key=e.source+"->"+e.target
            row={"source":e.source,"target":e.target,"port_ids":[p["id"] for p in ports],
                 "aggregation":"single_port" if len(ports)==1 else "pooled_rms_all_ports",
                 "shape":ports[0]["shape"] if len(ports)==1 else None,"numel":sum(p["numel"] or 0 for p in ports),
                 "status":{},"observed":{}}
            for mode in ("forward","backward","contribution"):
                eligible=[p for p in ports if p["observed"][mode]]
                # No partial aggregate presented as complete edge magnitude.
                v=None
                if ports and len(eligible)==len(ports) and row["numel"]:
                    scale=max(p[mode+"_rms"] for p in eligible)
                    v=scale*math.sqrt(sum(p["numel"]*(p[mode+"_rms"]/scale)**2 for p in eligible)/row["numel"]) if scale else 0.0
                row[mode+"_rms"]=v;row["observed"][mode]=v is not None
                row["status"][mode]="observed" if v is not None else "incomplete_or_unsupported_ports"
            out[key]=row
        events={mode:[[self.ports[p]["source"]+"->"+self.ports[p]["target"] for p in group] for group in groups] for mode,groups in self.events.items()}
        events={m:[list(dict.fromkeys(g)) for g in groups] for m,groups in events.items()}
        return out,events

def _check_model(model,inputs):
    if not _valid_tensor(inputs) or not inputs.numel():
        raise ValueError("Measured replay requires a nonempty strided CPU float32/float64 input")
    if model.training or any(m.training for m in model.modules()):
        raise ValueError("Measured replay is eval-mode only; call model.eval() explicitly")
    if any(not _valid_tensor(t) for t in model.parameters()):
        raise ValueError("Measured replay supports CPU float32/float64 parameters")
    if any(t.device.type!="cpu" for t in model.buffers()):
        raise ValueError("Measured replay supports CPU buffers only")
    if any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks for m in model.modules()):
        raise ValueError("User module hooks are unsupported in isolated measured replay")

def _prepare_trace(model,allow_relu_replay):
    changed=[]
    for name,m in model.named_modules():
        if getattr(m,"inplace",False):
            if type(m) is nn.ReLU and allow_relu_replay:
                m.inplace=False;changed.append("module:"+name)
            else:raise ValueError("Unsupported inplace module: "+name)
    gm=symbolic_trace(model)
    for n in gm.graph.nodes:
        target=str(n.target) if n.op=="call_method" else getattr(n.target,"__name__","")
        if n.kwargs.get("inplace") is True:
            if n.target is nn.functional.relu and allow_relu_replay:
                n.kwargs={**n.kwargs,"inplace":False};changed.append("function:"+n.name)
            else:raise ValueError("Unsupported inplace function: "+n.name)
        if n.op in ("call_method","call_function") and (target.endswith("_") and not target.startswith("__") or target in ("__setitem__","setitem","iadd","isub","imul","itruediv")):
            raise ValueError("Unsupported mutating operation: "+target)
        if n.op=="call_function" and n.kwargs.get("out") is not None:
            raise ValueError("Unsupported out= mutation")
    gm.recompile()
    return gm,changed

def _run(model,inputs,loss_fn,observer=None):
    x=inputs.detach().clone().requires_grad_(True)
    output=observer.run(x) if observer else model(x)
    if not isinstance(output,torch.Tensor):raise ValueError("Diagnostic replay requires a tensor model output")
    loss=loss_fn(output) if loss_fn else output.sum()
    if not isinstance(loss,torch.Tensor) or loss.ndim!=0:raise ValueError("loss_fn must return scalar tensor")
    named=dict(model.named_parameters());trainable=[(k,p) for k,p in named.items() if p.requires_grad]
    grads=torch.autograd.grad(loss,[x]+[p for _,p in trainable],allow_unused=True) if loss.requires_grad else (None,)*(1+len(trainable))
    by_name={k:None for k in named};by_name.update({k:v for (k,_),v in zip(trainable,grads[1:])})
    return output.detach(),loss.detach(),grads[0],by_name,{k:v.detach().clone() for k,v in model.named_buffers()}

def _parity(a,b):
    if a is None or b is None:
        if a is not None or b is not None:raise RuntimeError("Native/replay gradient availability mismatch")
        return 0.
    torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6,equal_nan=True)
    diff=(a.detach().double()-b.detach().double()).abs()
    finite=diff[torch.isfinite(diff)]
    return float(finite.max()) if finite.numel() else 0.

def _named_parity(a,b):
    if a.keys()!=b.keys():raise RuntimeError("Native/replay named tensor mismatch")
    return max((_parity(v,b[k]) for k,v in a.items()),default=0.)

def measure_edge_flow(model:nn.Module,inputs:torch.Tensor,loss_fn:Optional[Callable]=None,*,step:int=0,allow_relu_replay:bool=False,comparison_id:Optional[str]=None):
    """Return one verified diagnostic snapshot; never update caller weights.

    Explicitly supports isolated CPU eval FX replay, a single tensor input/output,
    one backward, ordinary nonmutating operations. Optional ReLU conversion
    occurs only in a copy and is named in the provenance. Native/replay parity
    is checked for the supplied input, not claimed for arbitrary execution.
    """
    _check_model(model,inputs)
    with torch.random.fork_rng(devices=[]),torch.enable_grad():
        state=torch.random.get_rng_state()
        native=copy.deepcopy(model)
        probe=copy.deepcopy(model)
        original=copy.deepcopy(probe.state_dict())
        gm,changed=_prepare_trace(probe,allow_relu_replay)
        graph=_fx_to_graph(probe,gm)
        observer=_PortObserver(gm)
        torch.random.set_rng_state(state)
        a=_run(native,inputs,loss_fn)
        rng_after=torch.random.get_rng_state()
        torch.random.set_rng_state(state)
        b=_run(probe,inputs,loss_fn,observer)
        if not torch.equal(rng_after,torch.random.get_rng_state()):raise RuntimeError("Native/replay RNG mismatch")
        parity={"logits":_parity(a[0],b[0]),"loss":_parity(a[1],b[1]),"input_gradient":_parity(a[2],b[2]),
                "parameter_gradient":_named_parity(a[3],b[3]),"buffers":_named_parity(a[4],b[4]),
                "parameters":_named_parity(dict(native.named_parameters()),dict(probe.named_parameters()))}
        # An eval diagnostic must not mutate copied model state either.
        for k,v in probe.state_dict().items():_parity(v,original[k])
        grad_by_id={id(p):b[3][k] for k,p in probe.named_parameters()}
        records=observer.records(grad_by_id)
        edge_flow,events=observer.edge_rows(graph)
        static=evaluate(graph)
        dynamic=evaluate_dynamic_flow(graph,records,static_perturbation_profile=static["perturbation_profile"],analysis_policy=AnalysisPolicy(gradient_policy="observed_only"))
        return {"step":step,"loss":float(b[1]),"static_graph":graph.to_dict(),"static_evaluation":static,"dynamic_evaluation":dynamic,
                "nodes":{k:v.to_dict() for k,v in records.items()},"edges":{},"edge_flow":edge_flow,
                "edge_ports":observer.ports,"flow_events":events,"port_events":observer.events,
                "flow_contract":{"schema":SCHEMA,"capture_mode":"isolated_eval_fx_replay","native_live":False,
                    "device":"cpu","dtype":str(inputs.dtype),"observation_kind":"diagnostic_probe","backward":"single_scalar_loss",
                    "input_sha256":hashlib.sha256(inputs.detach().contiguous().numpy().tobytes()).hexdigest(),"input_shape":list(inputs.shape),
                    "comparison_id":comparison_id if comparison_id is not None else "default_output_sum" if loss_fn is None else None,
                    "relu_replay_transformations":changed,"event_semantics":"consumer boundary / autograd callback order, not physical time",
                    "ratio_formula":"g/(a+1e-8)","parity_max_abs":parity,
                    "coverage":{m:sum(r["observed"][m] for r in edge_flow.values()) for m in ("forward","backward","contribution")}}}

def measured_flow_report(observations:Iterable[dict],name="Measured diagnostic replay"):
    """Package comparable observations in the existing visualizer envelope."""
    from ..visualizer.renderer import _json_safe
    rows=list(observations)
    if not rows:raise ValueError("At least one measured snapshot is required")
    if any(r.get("flow_contract",{}).get("schema")!=SCHEMA for r in rows):raise ValueError("Expected measured replay snapshots")
    signature=lambda r:(r["static_graph"]["nodes"],r["static_graph"]["edges"],r["flow_contract"]["capture_mode"],r["flow_contract"]["dtype"])
    if any(signature(r)!=signature(rows[0]) for r in rows):raise ValueError("Snapshots have incompatible topology or measurement mode")
    if any(a["step"]>=b["step"] for a,b in zip(rows,rows[1:])):raise ValueError("Steps must strictly increase")
    return _json_safe({"architectures":{name:rows[-1]},"step_trajectories":{name:rows},"ablation_validation":{},
                       "flow_contract":{"schema":SCHEMA,"capture_mode":"isolated_eval_fx_replay","native_live":False,
                                        "comparison_semantics":"delta requires identical input shape/hash, dtype and declared objective identity; does not establish equal model parameters"}})
