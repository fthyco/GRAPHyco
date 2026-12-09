"""Registered degree-matched structural discrimination and intervention study."""
import itertools
import json
import math
import random
import sys
from pathlib import Path

import networkx as nx
from graphyco.core.primitives import Edge, GraphState, Node
from graphyco.core.evaluation import evaluate
from graphyco.core.structural_reference import (
    directed_node_betweenness, pairwise_reachability_ablation_loss,
)

SEEDS = (42, 123, 456, 789, 1000)
LEGACY = ("graph_density","connectivity_coherence","topological_bottleneck_ratio",
          "structural_perturbation_resilience","fan_balance","perturbation_profile")

def close(a,b):
    return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)

def make_state(g):
    return GraphState(
        nodes={v:Node(id=v,name=v,purpose="controlled",attributes=["controlled"]) for v in g},
        edges=[Edge(a,b,critical=True) for a,b in g.edges],
    )

def pairs(g):
    return {(a,b) for a in g for b in nx.descendants(g,a)}

def metrics(g):
    s=make_state(g)
    b=directed_node_betweenness(s,normalized=False)
    loss=pairwise_reachability_ablation_loss(s)
    ref=nx.betweenness_centrality(g,normalized=False)
    base=pairs(g)
    for v in g:
        h=g.copy()
        h.remove_node(v)
        eligible={(a,c) for a,c in base if v not in (a,c)}
        expected=len(eligible-pairs(h))/len(eligible) if eligible else 0
        assert close(b[v],ref[v]), ("betweenness",v)
        assert close(loss[v],expected), ("ablation",v)
    legacy=evaluate(s)
    return {"nodes":len(g),"edges":g.number_of_edges(),
            "reachable_pairs":len(base),"weak_components":nx.number_weakly_connected_components(g),
            "betweenness":b,"ablation":loss,"legacy":{k:legacy[k] for k in LEGACY}}

def motif(r,crossed):
    g=nx.DiGraph()
    middle=[]
    for i in range(r):
        s=[f"g{i}_s{j}" for j in range(2)]
        m=[f"g{i}_m{j}" for j in range(4)]
        t=[f"g{i}_t{j}" for j in range(2)]
        g.add_nodes_from(s+m+t)
        g.add_edges_from((s[j//2],m[j]) for j in range(4))
        g.add_edges_from((m[j],t[j%2 if crossed else j//2]) for j in range(4))
        middle.extend(m)
    return g,middle

def check_permutation(g, original, seed):
    old=sorted(g)
    ids=[f"perm_{i}" for i in range(len(old))]
    random.Random(seed).shuffle(ids)
    mapping=dict(zip(old,ids))
    other=metrics(nx.relabel_nodes(g,mapping))
    for k in ("betweenness","ablation"):
        assert all(close(original[k][v],other[k][mapping[v]]) for v in old), (seed,k)
    assert original["reachable_pairs"]==other["reachable_pairs"]
    return other

def main():
    report={"motifs":[],"random_controls":[],"failures":[],"networkx":nx.__version__,
            "scope":"graph-only controlled construction; no neural causal or predictive conclusions"}
    for r in (1,2,3,5,8):
        try:
            a,mid=motif(r,False)
            b,_=motif(r,True)
            ma,mb=metrics(a),metrics(b)
            assert dict(a.in_degree())==dict(b.in_degree())
            assert dict(a.out_degree())==dict(b.out_degree())
            assert ma["legacy"]==mb["legacy"]
            assert ma["weak_components"]==2*r and mb["weak_components"]==r
            assert ma["reachable_pairs"]==10*r and mb["reachable_pairs"]==12*r
            for v in mid:
                assert close(ma["betweenness"][v],.5)
                assert close(mb["betweenness"][v],1.)
                assert close(ma["ablation"][v],0.)
                assert close(mb["ablation"][v],1/(12*r-2))
            # For the crossed motif a direct source/sink skip restores one
            # otherwise unique source-sink route after a middle deletion.
            skip=b.copy()
            skip.add_edge("g0_s0","g0_t0")
            ms=metrics(skip)
            assert ms["reachable_pairs"]==mb["reachable_pairs"]
            assert close(ms["ablation"]["g0_m0"],0)
            deleted=b.copy()
            deleted.remove_edge("g0_s0","g0_m0")
            md=metrics(deleted)
            assert md["reachable_pairs"]==mb["reachable_pairs"]-2
            permutation_count=0
            for seed in SEEDS:
                check_permutation(a,ma,seed)
                check_permutation(b,mb,seed)
                permutation_count+=2
            report["motifs"].append({"r":r,"split":"development" if r<=2 else "confirmation",
                "redundant":ma,"crossed":mb,"skip":ms,"edge_deleted":md,
                "permutation_checks":permutation_count})
        except Exception as exc:
            report["failures"].append({"motif_r":r,"error":repr(exc)})
    for seed,n,p in itertools.product(SEEDS,(12,24,48),(.1,.3,.6)):
        try:
            rng=random.Random(seed)
            g=nx.DiGraph()
            vertices=[f"v{i}" for i in range(n)]
            g.add_nodes_from(vertices)
            g.add_edges_from((a,b) for a,b in itertools.combinations(vertices,2) if rng.random()<p)
            m=metrics(g)
            check_permutation(g,m,seed)
            report["random_controls"].append({"seed":seed,"n":n,"p":p,"metrics":m})
        except Exception as exc:
            report["failures"].append({"seed":seed,"n":n,"p":p,"error":repr(exc)})
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"motifs":len(report["motifs"]),"confirmation_motifs":sum(x["split"]=="confirmation" for x in report["motifs"]),
                      "random_controls":len(report["random_controls"]),"failures":report["failures"]},indent=2))
    if report["failures"]:
        raise SystemExit(1)

if __name__=="__main__":
    main()
