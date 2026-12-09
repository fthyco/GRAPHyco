"""MLOSS audit: graph contract boundaries and symbolic identity.

The two strict xfails register proposed invariant requirements not enforced by
v0.2.0. They must be resolved or explicitly rejected before release, not counted
as passed tests. Production code is deliberately unchanged in this audit.
"""
import pytest
import torch
from torch import nn
from torch.fx import symbolic_trace

from graphyco.bridge.torch_bridge import trace_to_graph, evaluate_model
from graphyco.core.invariants import validate_invariants, InvariantViolationError
from graphyco.core.primitives import (
    Node, Edge, GraphState, CapacityVector, checked_add, checked_mul, validate_node_id,
)
from graphyco.core.evaluation import evaluate

def node(name, **kwargs):
    return Node(id=name, name=name, purpose="audit", attributes=["audit"], **kwargs)

def state():
    return GraphState(nodes={"a":node("a"), "b":node("b")})

@pytest.mark.parametrize("rule", [
    "node_id_format","missing_source","missing_target","inactive","empty_attributes",
    "critical_cycle","unknown_consumer","unknown_producer",
])
def test_invalid_graph_contract(rule):
    s = state()
    if rule == "node_id_format":
        s.nodes["bad id"] = node("bad id")
    elif rule == "missing_source":
        s.edges = [Edge("ghost","a")]
    elif rule == "missing_target":
        s.edges = [Edge("a","ghost")]
    elif rule == "inactive":
        for n in s.nodes.values():
            n.active = False
    elif rule == "empty_attributes":
        s.nodes["a"].attributes = []
    elif rule == "critical_cycle":
        s.edges = [Edge("a","b",critical=True),Edge("b","a",critical=True)]
    elif rule == "unknown_consumer":
        s.nodes["a"].out_ports = ["ghost"]
    elif rule == "unknown_producer":
        s.nodes["a"].in_ports = ["ghost"]
    expected = {"missing_source":"edge_integrity","missing_target":"edge_integrity",
                "inactive":"graph_liveness","empty_attributes":"attributes_nonempty",
                "critical_cycle":"acyclic_critical_subgraph","unknown_consumer":"port_connectivity",
                "unknown_producer":"port_connectivity"}.get(rule,rule)
    with pytest.raises(InvariantViolationError) as caught:
        validate_invariants(s)
    assert caught.value.rule == expected

def test_valid_empty_and_noncritical_cycle():
    validate_invariants(GraphState())
    s = state()
    s.edges = [Edge("a","b"),Edge("b","a")]
    validate_invariants(s)
    assert evaluate(s)["cycle_pressure"] == 0

@pytest.mark.parametrize("operation,args",[
    (checked_add,(2**63-1,1)),(checked_add,(-2**63,-1)),
    (checked_mul,(2**62,2)),(checked_mul,(-2**63, -1)),
])
def test_checked_arithmetic_rejects_overflow(operation,args):
    with pytest.raises(OverflowError):
        operation(*args)

def test_capacity_and_copy_contract():
    assert CapacityVector().capacity_index() == 0
    assert CapacityVector({"b":4,"a":1}).capacity_index() == 2
    with pytest.raises(ValueError):
        validate_node_id("invalid id")
    s = state()
    s.provenance = {"nested":{"x":1}}
    c = s.copy()
    c.nodes["a"].attributes.append("changed")
    c.provenance["nested"]["x"] = 2
    assert s.nodes["a"].attributes == ["audit"]
    assert s.provenance["nested"]["x"] == 1
    serialized = s.to_dict()
    serialized["provenance"]["nested"]["x"] = 3
    assert s.provenance["nested"]["x"] == 1

@pytest.mark.xfail(strict=True, reason="baseline regex uses dollar anchor and accepts a terminal newline")
def test_proposed_full_node_id_match():
    with pytest.raises(ValueError):
        validate_node_id("valid\n")

@pytest.mark.xfail(strict=True, reason="baseline validates dictionary keys but not Node.id/key consistency")
def test_proposed_node_identity_consistency():
    s = GraphState(nodes={"a":node("b"),"b":node("b")})
    with pytest.raises(InvariantViolationError):
        validate_invariants(s)

class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4,4)
    def forward(self,x):
        a = self.linear(x)
        b = self.linear(a)
        return torch.add(input=b,other=b) + a

class NestedOperands(nn.Module):
    def forward(self,x):
        return torch.cat([x,x+1,x],dim=1)

@pytest.mark.parametrize("factory",[Shared,NestedOperands])
def test_fx_shared_calls_and_repeated_operands(factory):
    model = factory().eval()
    fx = symbolic_trace(model)
    s = trace_to_graph(model)
    expected = {(a.name,b.name) for b in fx.graph.nodes for a in b.all_input_nodes}
    assert set(s.nodes) == {n.name for n in fx.graph.nodes}
    assert {(e.source,e.target) for e in s.edges} == expected
    assert len(s.edges) == len(expected)
    for n in s.nodes.values():
        assert set(n.in_ports) == {a for a,b in expected if b == n.id}
        assert set(n.out_ports) == {b for a,b in expected if a == n.id}
    validate_invariants(s)
    x = torch.ones(2,4)
    torch.testing.assert_close(fx(x),model(x))
    assert s.capacity_vector.axes["parameters"] == sum(p.numel() for p in model.parameters())
    assert s.provenance["execution_verified"] is False
    if factory is Shared:
        assert len([n for n in fx.graph.nodes if n.op=="call_module"]) == 2

class Conditional(nn.Module):
    def forward(self,x,flag=True):
        return x+1 if flag else x-1

def test_fx_specialization_contract():
    model = Conditional()
    result = evaluate_model(model,concrete_args={"flag":True},strict_trace=True)
    s = result["graph_state"]
    assert s.provenance["graph_kind"] == "fx_symbolic_trace"
    assert s.provenance["execution_verified"] is False
    validate_invariants(s)
