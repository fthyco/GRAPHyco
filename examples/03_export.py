"""Create a portable JSON and self-contained HTML report without desktop Qt."""
import torch
from torch import nn
from graphyco import QueryEngine, extract_benchmark_json
from graphyco.visualizer import Renderer

torch.manual_seed(42)
model=nn.Sequential(nn.Linear(4,8),nn.ReLU(),nn.Linear(8,2))
data=extract_benchmark_json(model,inputs=torch.ones(4,4),steps=3,arch_name="Example",export_path="benchmark.json")
q=QueryEngine(data)
print(q.get_summary())
Renderer().export(data,"report.html")
