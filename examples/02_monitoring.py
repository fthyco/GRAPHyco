"""Observe actual optimizer steps without changing the training algorithm."""
import torch
from torch import nn
from graphyco import LiveTrainingMonitor

torch.manual_seed(42)
model=nn.Sequential(nn.Linear(4,8),nn.Tanh(),nn.Linear(8,2))
x,y=torch.randn(8,4),torch.randn(8,2)
opt=torch.optim.SGD(model.parameters(),lr=.02)
monitor=LiveTrainingMonitor(model,mode="module",max_history_steps=4)
try:
    for step in range(8):
        with monitor.observe(step):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.mse_loss(model(x),y)
            loss.backward()
            opt.step()
    print(monitor.get_latest_bottleneck())
    assert len(monitor.trajectory)==4
    monitor.export_live_json("trajectory.json")
finally:
    monitor.close()
