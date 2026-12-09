"""Executable installation and documentation example. Run from outside checkout."""
import json
import tempfile
from pathlib import Path
import torch
from torch import nn
from graphyco.bridge.torch_bridge import trace_to_graph
from graphyco.core.structural_reference import directed_node_betweenness, pairwise_reachability_ablation_loss
from graphyco.bridge.grad_bridge import LiveTrainingMonitor

torch.manual_seed(42)
model=nn.Sequential(nn.Linear(4,8),nn.Tanh(),nn.Linear(8,2))
x,y=torch.randn(8,4),torch.randn(8,2)
graph=trace_to_graph(model)
assert graph.provenance["dataflow_verified"]=="symbolic_only"
assert len(directed_node_betweenness(graph))==len(graph.nodes)
assert len(pairwise_reachability_ablation_loss(graph))==len(graph.nodes)
monitor=LiveTrainingMonitor(model,mode="trace",stats_backend="cpu_numpy",max_history_steps=4)
opt=torch.optim.SGD(model.parameters(),lr=.01)
try:
    for step in range(5):
        with monitor.observe(step):
            opt.zero_grad(set_to_none=True)
            nn.functional.mse_loss(model(x),y).backward()
            opt.step()
    assert len(monitor.trajectory)==4
    with tempfile.TemporaryDirectory() as tmp:
        output=Path(tmp)/"telemetry.json"
        monitor.export_live_json(str(output))
        assert json.loads(output.read_text())["latest_step"]==4
finally:
    monitor.close()
print("Installed quickstart passed")
