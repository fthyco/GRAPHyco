"""Inspect symbolic dependencies and exact structural metrics."""
from torch import nn
from graphyco import evaluate_model
from graphyco.core import directed_node_betweenness, pairwise_reachability_ablation_loss

model=nn.Sequential(nn.Linear(4,8),nn.ReLU(),nn.Linear(8,2))
report=evaluate_model(model,mode="trace",strict_trace=True)
graph=report["graph_state"]
print(report["graph_provenance"])
print("Betweenness:",directed_node_betweenness(graph))
print("Pairwise reachability deletion:",pairwise_reachability_ablation_loss(graph))
assert len(graph.nodes)>0
