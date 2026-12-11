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
