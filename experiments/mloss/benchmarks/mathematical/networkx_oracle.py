"""Independent directed-graph oracle audit for MLOSS Phase 1.
Run on frozen baseline with NetworkX 3.4.2. No production code changes.
"""
import itertools
import json
import math
import random
from pathlib import Path
import sys

import networkx as nx
from graphyco.core.primitives import Edge, GraphState, Node
from graphyco.core.structural_reference import (
    directed_node_betweenness, pairwise_reachability_ablation_loss,
)

def audit(nodes, arcs):
    state = GraphState(
        nodes={v: Node(id=v, name=v, purpose="oracle", attributes=["oracle"]) for v in nodes},
        edges=[Edge(source=a, target=b, critical=False) for a,b in arcs],
    )
    oracle = nx.DiGraph()
    oracle.add_nodes_from(nodes)
    oracle.add_edges_from((a,b) for a,b in arcs if a != b)
    expected = [nx.betweenness_centrality(oracle, normalized=n, endpoints=False) for n in (False,True)]
    actual = [directed_node_betweenness(state, normalized=n) for n in (False,True)]
    errors = []
    for a,e in zip(actual,expected):
        assert a.keys() == e.keys()
        errors.append(max((abs(a[v]-e[v]) for v in nodes),default=0.0))
        assert all(math.isclose(a[v],e[v],rel_tol=1e-12,abs_tol=1e-12) for v in nodes)
    observed = pairwise_reachability_ablation_loss(state)
    assert set(observed) == set(oracle)
    pairs = {(a,b) for a in nodes for b in nx.descendants(oracle,a)}
    reach_error = 0.0
    for v in nodes:
        base = {(a,b) for a,b in pairs if a != v and b != v}
        reduced = oracle.copy()
        reduced.remove_node(v)
        surviving = {(a,b) for a in reduced for b in nx.descendants(reduced,a)}
        expected_loss = len(base-surviving)/len(base) if base else 0.0
        reach_error = max(reach_error,abs(observed[v]-expected_loss))
        assert math.isclose(observed[v], expected_loss, rel_tol=1e-12,abs_tol=1e-12)
    return errors+[reach_error]

def cases():
    for n in range(5):
        vertices = [f"v{i}" for i in range(n)]
        possible = list(itertools.permutations(vertices,2))
        for mask in range(1<<len(possible)):
            yield "exhaustive", vertices, [e for i,e in enumerate(possible) if mask & (1<<i)]
    for seed in (42,123,456,789,1000):
        rng = random.Random(seed)
        for n in (5,10,20,40):
            vertices = [f"v{i}" for i in range(n)]
            for p in (.05,.2,.5,.9):
                arcs = [e for e in itertools.permutations(vertices,2) if rng.random()<p]
                yield "random_directed", vertices, arcs
                yield "random_dag", vertices, [(a,b) for a,b in arcs if int(a[1:])<int(b[1:])]
                yield "duplicate_self_loop", vertices, arcs+arcs[:3]+[(v,v) for v in vertices]

def main():
    counts = {}
    errors = [0.0]*3
    failures = []
    for index,(family,vertices,arcs) in enumerate(cases()):
        counts[family] = counts.get(family,0)+1
        try:
            result = audit(vertices,arcs)
            errors = [max(a,b) for a,b in zip(errors,result)]
        except Exception as exc:
            failures.append({"index":index,"family":family,"nodes":vertices,"arcs":arcs,"error":repr(exc)})
    report = {"networkx":nx.__version__,"case_counts":counts,"total":sum(counts.values()),
              "failures":failures,"max_abs_error_passing_cases":dict(zip(("unnormalized_betweenness","normalized_betweenness","reachability_ablation"),errors)),
              "tolerance":{"absolute":1e-12,"relative":1e-12},
              "scope":"directed unweighted simple-graph projection; not legacy proxies or functional interventions"}
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({**report,"failures":len(failures)},indent=2))
    if failures:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
