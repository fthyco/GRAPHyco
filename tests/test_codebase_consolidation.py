"""Regression contracts for behavior-preserving internal consolidation."""
from pathlib import Path
import random

import pytest
from torch import nn

from graphyco.bridge import grad_bridge
from graphyco.bridge.grad_bridge import DynamicExecutionBridge, LiveTrainingMonitor
from graphyco.visualizer.query import QueryEngine
from graphyco.visualizer.renderer import Renderer


def test_neighbor_queries_share_directed_semantics():
    rng = random.Random(42)
    nodes = [str(i) for i in range(12)]
    for _ in range(20):
        pairs = {(a, b) for a in nodes for b in nodes if rng.random() < 0.15}
        edges = {f"{a}->{b}": {} for a, b in pairs}
        edges["ignored legacy key"] = {}
        q = QueryEngine({"architectures": {"Example": {"edges": edges}}})
        for n in nodes + ["absent"]:
            predecessors = {a for a, b in pairs if b == n}
            successors = {b for a, b in pairs if a == n}
            siblings = {b for a, b in pairs if a in predecessors and b != n}
            assert q.get_neighbors(n, "example") == {
                "node_id": n,
                "predecessors": sorted(predecessors),
                "successors": sorted(successors),
                "siblings": sorted(siblings),
            }
            assert q.get_siblings(n) == sorted(siblings)


@pytest.mark.parametrize("mode", ["trace", "module", "fallback"])
def test_shared_observer_initialization_preserves_modes(mode, monkeypatch):
    def model():
        return nn.Sequential(nn.Linear(2, 3), nn.ReLU())

    if mode == "fallback":
        def fail(*args, **kwargs):
            raise RuntimeError("forced trace failure")
        monkeypatch.setattr(grad_bridge, "symbolic_trace", fail)
        for cls in (DynamicExecutionBridge, LiveTrainingMonitor):
            with pytest.raises(RuntimeError, match="forced trace failure"):
                cls(model(), mode="trace", strict_trace=True)

    selected = "trace" if mode == "fallback" else mode
    bridge = DynamicExecutionBridge(model(), mode=selected)
    monitor = LiveTrainingMonitor(model(), mode=selected)
    try:
        assert bridge.mode == monitor.mode == ("module" if mode == "fallback" else mode)
        assert bridge.static_state.to_dict() == monitor.static_state.to_dict()
        assert bridge.static_evaluation == monitor.static_evaluation
        assert bridge.static_profile == monitor.static_profile
        if mode == "fallback":
            assert bridge.static_state.provenance["fallback_reason"] == "forced trace failure"
    finally:
        bridge.close()
        monitor.close()


def test_renderer_script_order_and_self_contained_assets():
    renderer = Renderer()
    static = Path(renderer.static_dir)
    scripts = ("scene_math.js", "cinema_gl.js", "visualizer.js")
    expected = "\n".join((static / name).read_text(encoding="utf-8") for name in scripts)
    html = renderer.assemble({"architectures": {}})
    assert f"<script>\n{expected}\n</script>" in html
    assert all(f'<script src="{name}">' not in html for name in scripts)


@pytest.mark.parametrize("mode", ["trace", "module"])
@pytest.mark.parametrize("history", [1, 2, None])
def test_snapshot_history_contract_for_both_monitors(mode, history, monkeypatch):
    import torch

    windows = []
    original = grad_bridge.evaluate_dynamic_flow

    def capture(*args, **kwargs):
        windows.append(len(kwargs["trajectory"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(grad_bridge, "evaluate_dynamic_flow", capture)
    bridge = DynamicExecutionBridge(nn.Linear(2, 2), mode=mode, max_history_steps=history)
    monitor = LiveTrainingMonitor(nn.Linear(2, 2), mode=mode, max_history_steps=history)
    expected = [min(i, history) if history is not None else i for i in (1, 2, 3)]
    try:
        for step in (1, 2, 3):
            state = bridge.step(torch.ones(2, 2))
            assert state.step == step
            assert state is bridge.trajectory[-1]
        assert windows == expected
        windows.clear()
        for step in (1, 2, 3):
            monitor.model.zero_grad()
            with monitor.observe(step):
                monitor.model(torch.ones(2, 2)).sum().backward()
            assert monitor.get_latest_state().step == step
            assert monitor.get_latest_state() is monitor.trajectory[-1]
            assert monitor.has_new_data()
        assert windows == expected
        retained = [1, 2, 3][-expected[-1]:]
        assert [s.step for s in bridge.trajectory] == retained
        assert [s.step for s in monitor.trajectory] == retained
    finally:
        bridge.close()
        monitor.close()


def test_report_assembly_shared_for_identical_observations(tmp_path):
    import json
    import torch
    from graphyco.visualizer.query import extract_benchmark_json

    bridge = DynamicExecutionBridge(nn.Linear(2, 2), mode="module")
    monitor = LiveTrainingMonitor(nn.Linear(2, 2), mode="module")
    try:
        bridge.step(torch.ones(2, 2))
        bridge.step(torch.ones(2, 2))
        # Supply the exact same recorded snapshots to both public export routes.
        monitor.trajectory = list(bridge.trajectory)
        monitor.latest_state = monitor.trajectory[-1]
        live_path = tmp_path / "live.json"
        bridge_path = tmp_path / "bridge.json"
        live = extract_benchmark_json(monitor, arch_name="Same", export_path=str(live_path))
        archived = extract_benchmark_json(
            bridge, inputs=torch.ones(2, 2), steps=0, arch_name="Same",
            export_path=str(bridge_path),
        )
        assert live == archived
        assert live_path.read_bytes() == bridge_path.read_bytes()
        assert json.loads(live_path.read_text()) == live
        assert len(bridge.trajectory) == 2
    finally:
        monitor.close()
        bridge.close()
