"""Matched forward activation RMS, with independent native-hook reference."""
import json
import math
import sys
from pathlib import Path
import importlib.metadata

import torch
from torch import nn
import torchlens as tl
from graphyco.bridge.grad_bridge import monitor_model
from graphyco.bridge.torch_bridge import evaluate_model

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"comparisons"))
from native_composite import cases

class Dynamic(nn.Module):
    def __init__(self):
        super().__init__()
        self.positive=nn.Linear(4,4)
        self.negative=nn.Linear(4,4)
    def forward(self,x):
        return self.positive(x) if x.sum()>0 else self.negative(x)

def rms(x):
    return float(x.detach().double().square().mean().sqrt())

def measure(model,x,dynamic=False):
    reference={}
    handles=[]
    leaves={name:module for name,module in model.named_modules() if name and not list(module.children())}
    def hook(name):
        def record(mod,args,out):
            reference[name]=rms(out)
        return record
    try:
        for name,module in leaves.items():
            handles.append(module.register_forward_hook(hook(name)))
        with torch.no_grad():
            model(x)
    finally:
        for h in handles:
            h.remove()
    history=tl.log_forward_pass(model,x.clone(),layers_to_save="all")
    obs=monitor_model(model,x.clone(),mode="module")
    rows={}
    for name in sorted(reference):
        layer=history[name]
        activation=layer.activation
        assert isinstance(activation,torch.Tensor),(name,type(activation))
        g=obs.node_records[name].activation
        assert g is not None,name
        values={"native":reference[name],"torchlens":rms(activation),"graphyco":g.rms}
        for key in ("torchlens","graphyco"):
            assert math.isclose(values[key],values["native"],rel_tol=1e-5,abs_tol=1e-7),(name,key,values)
        rows[name]=values
    inactive={}
    for name in sorted(set(leaves)-set(reference)):
        record=obs.node_records.get(name)
        assert record is None or record.activation is None
        try:
            layer=history[name]
            captured=isinstance(layer.activation,torch.Tensor)
        except (KeyError,IndexError,ValueError):
            captured=False
        inactive[name]={"graphyco_activation_missing":True,"torchlens_activation_present":captured}
    provenance=None
    if dynamic:
        try:
            evaluate_model(model,strict_trace=True)
        except Exception as exc:
            strict_error=type(exc).__name__
        else:
            raise AssertionError("unexpected strict trace success")
        state=evaluate_model(model)["graph_state"]
        assert state.provenance["edge_semantics"]=="containment_only"
        assert state.provenance["trace_status"]=="failed"
        provenance={"strict_error":strict_error,"fallback":state.provenance}
    return {"active":rows,"inactive":inactive,"fallback":provenance}

def main():
    torch.set_num_threads(1)
    report={"torch":torch.__version__,"torchlens":importlib.metadata.version("torchlens"),"cases":{},"failures":[]}
    fixtures=[(name,model,x,False) for name,model,x,_ in cases()]
    torch.manual_seed(42)
    model=Dynamic().eval()
    fixtures.extend((name,model,torch.full((2,4),sign),True) for name,sign in (("dynamic_positive",1.),("dynamic_negative",-1.)))
    for name,model,x,dynamic in fixtures:
        try:
            report["cases"][name]=measure(model,x,dynamic)
        except Exception as e:
            report["failures"].append({"case":name,"error":repr(e)})
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    if report["failures"] or len(report["cases"])!=5:
        raise SystemExit(1)

if __name__=="__main__":
    main()
