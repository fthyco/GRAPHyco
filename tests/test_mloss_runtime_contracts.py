"""Public runtime, serialization and lifecycle contract tests for MLOSS."""
import csv
import io
import json

import pytest
import torch
from torch import nn

from graphyco.bridge.grad_bridge import DynamicExecutionBridge, LiveTrainingMonitor, monitor_model
from graphyco.observer.grad_observer import compute_tensor_stats, ModuleGradObserver, FXGradObserver
from torch.fx import symbolic_trace


@pytest.mark.parametrize("bridge", [DynamicExecutionBridge, LiveTrainingMonitor])
@pytest.mark.parametrize("kwargs", [{"mode":"invalid"}, {"stats_backend":"invalid"}, {"max_history_steps":0}])
def test_reject_invalid_configuration(bridge, kwargs):
    with pytest.raises(ValueError):
        bridge(nn.Linear(2, 2), **kwargs)


@pytest.mark.parametrize("mode", ["trace", "module"])
def test_export_snapshot_and_trajectory(mode, tmp_path):
    torch.manual_seed(42)
    model = nn.Linear(2, 2)
    x = torch.ones(3, 2)
    bridge = DynamicExecutionBridge(model, mode=mode, max_history_steps=None)
    try:
        states = bridge.run_training_trajectory([x, x, x], steps=2)
        assert [s.step for s in states] == [1, 2]
        state = states[-1]
        json_path = tmp_path / "snapshot.json"
        csv_path = tmp_path / "nodes.csv"
        assert json.loads(state.to_json(str(json_path))) == json.loads(json_path.read_text())
        assert json.loads(json_path.read_text())["step"] == 2
        rows = list(csv.DictReader(io.StringIO(state.to_csv_nodes(str(csv_path)))))
        assert csv_path.read_text().splitlines() == state.to_csv_nodes().splitlines()
        assert {row["node_id"] for row in rows} == set(state.node_records)
        assert any(float(row["act_rms"]) > 0 for row in rows if row["act_rms"])
    finally:
        bridge.close()
    bridge.close()
    with pytest.raises(RuntimeError, match="closed"):
        bridge.step(x)


class AddModel(nn.Module):
    def forward(self, x, y):
        return x + y


@pytest.mark.parametrize("as_dict", [False, True])
def test_multiple_model_inputs(as_dict):
    model = AddModel()
    x = torch.ones(2, 2, requires_grad=True)
    y = torch.full((2,2), 2.0, requires_grad=True)
    bridge = DynamicExecutionBridge(model, mode="module")
    try:
        s = bridge.step({"x": x, "y": y} if as_dict else (x, y))
        assert s.node_records["root"].activation.rms == pytest.approx(3)
        assert s.node_records["root"].activation_gradient.rms == pytest.approx(1)
    finally:
        bridge.close()


class TupleModel(nn.Module):
    def forward(self, x):
        return x * 2, x * 3


def test_default_tuple_loss_and_no_edges():
    x = torch.ones(2, 2, requires_grad=True)
    bridge = DynamicExecutionBridge(TupleModel(), mode="trace", record_edges=False)
    try:
        state = bridge.step(x)
        assert state.edge_records == {}
        torch.testing.assert_close(x.grad, torch.full_like(x, 2))
    finally:
        bridge.close()


class NonTensorModel(nn.Module):
    def forward(self, x):
        return {"value": x * 2}


def test_default_loss_rejects_mapping_output():
    bridge = DynamicExecutionBridge(NonTensorModel(), mode="module")
    try:
        with pytest.raises(ValueError, match="default loss"):
            bridge.step(torch.ones(2, 2))
        assert bridge.trajectory == []
    finally:
        bridge.close()


def test_trajectory_optimizer_matches_plain_training():
    torch.manual_seed(42)
    model = nn.Linear(2, 2)
    plain = nn.Linear(2, 2)
    plain.load_state_dict(model.state_dict())
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    plain_opt = torch.optim.SGD(plain.parameters(), lr=.1)
    x, y = torch.ones(2,2), torch.zeros(2,2)
    batches = [(x, y)] * 3
    bridge = DynamicExecutionBridge(model, mode="module", max_history_steps=1)
    try:
        history = bridge.run_training_trajectory(batches, loss_fn=nn.MSELoss(), optimizer=opt)
        assert [s.step for s in history] == [3]
    finally:
        bridge.close()
    for a, b in batches:
        plain_opt.zero_grad()
        nn.functional.mse_loss(plain(a), b).backward()
        plain_opt.step()
    for a, b in zip(model.parameters(), plain.parameters()):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("mode", ["module","trace"])
def test_live_lifecycle_and_exports(mode, tmp_path):
    model = nn.Linear(2, 2)
    monitor = LiveTrainingMonitor(model, mode=mode, log_interval=2, max_history_steps=None)
    path = tmp_path / "trajectory.json"
    try:
        assert monitor.get_latest_state() is None
        assert monitor.get_latest_bottleneck() == monitor.get_live_anomalies() == monitor.get_temporal_stability() == {}
        monitor.export_live_json(str(path))
        assert json.loads(path.read_text()) == {"steps": [], "latest_step": 0}
        for step in range(3):
            with monitor.observe(step):
                model.zero_grad()
                model(torch.ones(2,2)).sum().backward()
            assert monitor.has_new_data() == (step % 2 == 0)
        state = monitor.get_latest_state()
        assert state.step == 2
        assert monitor.get_latest_bottleneck() == state.dynamic_evaluation.get("bottleneck", {})
        assert monitor.get_live_anomalies() == state.dynamic_evaluation.get("anomalies", {})
        assert monitor.get_temporal_stability() == state.dynamic_evaluation.get("temporal", {})
        monitor.export_live_json(str(path))
        assert [s["step"] for s in json.loads(path.read_text())["steps"]] == [0,2]
        with monitor.observe(4):
            with pytest.raises(RuntimeError, match="while observing"):
                monitor.close()
            with pytest.raises(RuntimeError, match="already active"):
                with monitor.observe(4):
                    pass
    finally:
        monitor.close()
    with pytest.raises(RuntimeError, match="closed"):
        with monitor.observe(6):
            pass


class Conditional(nn.Module):
    def forward(self, x):
        if x.sum() > 0:
            return x * 2
        return x - 1


def test_live_fallback_and_strict_trace():
    with pytest.raises(Exception):
        LiveTrainingMonitor(Conditional(), strict_trace=True)
    monitor = LiveTrainingMonitor(Conditional())
    try:
        assert monitor.mode == "module"
        assert monitor.static_state.provenance["trace_status"] == "failed"
        with monitor.observe(0):
            monitor.model(torch.ones(2,2,requires_grad=True)).sum().backward()
        assert monitor.has_new_data()
    finally:
        monitor.close()


def test_monitor_model_one_shot():
    model = nn.Linear(2,2)
    state = monitor_model(model, torch.ones(2,2), mode="module")
    assert state.step == 1
    assert not model._forward_hooks


def test_tensor_stats_invalid_and_empty():
    assert compute_tensor_stats(None) is None
    assert compute_tensor_stats("not a tensor") is None
    with pytest.raises(ValueError):
        compute_tensor_stats(torch.ones(1), backend="invalid")
    for backend in ("cpu","device"):
        s = compute_tensor_stats(torch.empty(0), backend=backend)
        assert s.numel == 0 and s.rms == 0
        s = compute_tensor_stats(torch.tensor([2.0]), backend=backend)
        assert s.std == 0 and s.rms == 2
    with pytest.raises(ValueError):
        ModuleGradObserver(nn.Linear(2,2), stats_backend="invalid")
    with pytest.raises(ValueError):
        FXGradObserver(symbolic_trace(nn.Linear(2,2)), stats_backend="invalid")
