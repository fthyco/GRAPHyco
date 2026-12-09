"""Phase 2B: structural profiles of real untrained torchvision architectures."""
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import networkx as nx
import torch
from torch import nn
from torch.fx import symbolic_trace
import torchvision
from torchvision import models

from graphyco.bridge.torch_bridge import trace_to_graph, evaluate_model
from graphyco.core.invariants import validate_invariants
from graphyco.core.evaluation import evaluate
from graphyco.core.structural_reference import (
    directed_node_betweenness, pairwise_reachability_ablation_loss,
)

SEED = 42
MAX_EXACT = 128
FACTORIES = {
    "resnet18": models.resnet18,
    "mobilenet_v3_small": models.mobilenet_v3_small,
    "efficientnet_b0": models.efficientnet_b0,
    "densenet121": models.densenet121,
    "squeezenet1_1": models.squeezenet1_1,
    "shufflenet_v2_x0_5": models.shufflenet_v2_x0_5,
}

def pairs(g):
    return {(a,b) for a in g for b in nx.descendants(g,a)}

def profile(factory):
    torch.manual_seed(SEED)
    model = factory(weights=None).eval()
    x = torch.randn(1,3,64,64)
    fx = symbolic_trace(model)
    started = time.perf_counter()
    state = trace_to_graph(model)
    elapsed = time.perf_counter()-started
    validate_invariants(state)
    expected = {(a.name,b.name) for b in fx.graph.nodes for a in b.all_input_nodes}
    assert set(state.nodes) == {n.name for n in fx.graph.nodes}
    assert {(e.source,e.target) for e in state.edges} == expected
    assert len(state.edges) == len(expected)
    for v,n in state.nodes.items():
        assert set(n.in_ports) == {a for a,b in expected if b==v}
        assert set(n.out_ports) == {b for a,b in expected if a==v}
    assert state.provenance["graph_kind"]=="fx_symbolic_trace"
    assert state.provenance["dataflow_verified"]=="symbolic_only"
    assert state.provenance["execution_verified"] is False
    assert state.capacity_vector.axes["parameters"]==sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        eager, traced=model(x),fx(x)
    torch.testing.assert_close(eager,traced,rtol=1e-5,atol=1e-6)
    g=nx.DiGraph()
    g.add_nodes_from(state.nodes)
    g.add_edges_from(expected)
    assert nx.is_directed_acyclic_graph(g)
    reachable=pairs(g)
    legacy=evaluate(state)
    result={"nodes":len(g),"edges":g.number_of_edges(),
            "parameters":sum(p.numel() for p in model.parameters()),
            "node_types":dict(Counter(n.purpose for n in state.nodes.values())),
            "longest_path_edges":nx.dag_longest_path_length(g),
            "weak_components":nx.number_weakly_connected_components(g),
            "reachable_pairs":len(reachable),"directed_density":nx.density(g),
            "extraction_wall_seconds":elapsed,
            "max_eager_fx_abs_diff":float((eager-traced).abs().max()),
            "graph_provenance":state.provenance,
            "legacy":{k:v for k,v in legacy.items() if isinstance(v,(int,float))}}
    if len(g)<=MAX_EXACT:
        bc=directed_node_betweenness(state)
        loss=pairwise_reachability_ablation_loss(state)
        ref=nx.betweenness_centrality(g,normalized=True)
        assert all(math.isclose(bc[v],ref[v],rel_tol=1e-12,abs_tol=1e-12) for v in g)
        for v in g:
            h=g.copy()
            h.remove_node(v)
            eligible={(a,b) for a,b in reachable if v not in (a,b)}
            expected_loss=len(eligible-pairs(h))/len(eligible) if eligible else 0
            assert math.isclose(loss[v],expected_loss,rel_tol=1e-12,abs_tol=1e-12)
        result["exact"]={"status":"verified","betweenness":bc,"reachability_ablation":loss}
    else:
        result["exact"]={"status":"not_measured","reason":"registered node limit","node_limit":MAX_EXACT}
    return result

class DynamicBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos=nn.Linear(4,4)
        self.neg=nn.Linear(4,4)
    def forward(self,x):
        return self.pos(x) if x.sum()>0 else self.neg(x)

class DynamicLoop(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer=nn.Linear(4,4)
    def forward(self,x):
        if x.sum()<0:
            return self.layer(x)
        return self.layer(self.layer(x))

def fallback(factory):
    model=factory().eval()
    with torch.no_grad():
        for sign in (-1,1):
            assert model(torch.full((2,4),float(sign))).shape==(2,4)
    try:
        evaluate_model(model,strict_trace=True)
    except Exception as exc:
        reason=type(exc).__name__
    else:
        raise AssertionError("expected strict tracing to fail")
    state=evaluate_model(model)["graph_state"]
    validate_invariants(state)
    assert state.provenance["graph_kind"]=="module_hierarchy"
    assert state.provenance["edge_semantics"]=="containment_only"
    assert state.provenance["trace_status"]=="failed"
    assert state.provenance["execution_verified"] is False
    assert all(e.edge_type=="contains" and not e.critical for e in state.edges)
    return {"strict_error_type":reason,"provenance":state.provenance,
            "nodes":len(state.nodes),"edges":len(state.edges)}

def main():
    torch.set_num_threads(1)
    report={"torch":torch.__version__,"torchvision":torchvision.__version__,
            "networkx":nx.__version__,"seed":SEED,"architectures":{},"fallback":{},"failures":[]}
    for name,factory in FACTORIES.items():
        try:
            report["architectures"][name]=profile(factory)
        except Exception as exc:
            report["failures"].append({"case":name,"error":repr(exc)})
    for factory in (DynamicBranch,DynamicLoop):
        try:
            report["fallback"][factory.__name__]=fallback(factory)
        except Exception as exc:
            report["failures"].append({"case":factory.__name__,"error":repr(exc)})
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({**report,"architectures":{k:{**v,"exact":{"status":v["exact"]["status"]}} for k,v in report["architectures"].items()}},indent=2))
    if report["failures"]:
        raise SystemExit(1)

if __name__=="__main__":
    main()
