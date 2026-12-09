"""Optional real Qt contract for the displayed metric descriptions."""
import pytest
pytest.importorskip("PySide6.QtWebEngineWidgets")
from PySide6.QtWidgets import QApplication  # noqa: E402
from graphyco.visualizer.gui import VisualizerDesktopApp  # noqa: E402

def test_gui_describes_legacy_metrics_without_exact_or_causal_claims():
    app=QApplication.instance() or QApplication([])
    assert app is not None
    window=VisualizerDesktopApp()
    try:
        window.load_data({"architectures":{"Example":{"summary":{"coherence":.7,"topological_bottleneck":2.,"resilience":.3,"grad_bottleneck_gmax":None}}}})
        table=window.invariants_table
        descriptions={table.item(i,0).text():table.item(i,2).text() for i in range(table.rowCount())}
        assert "Degree-share uniformity" in descriptions["Connectivity Coherence (C)"]
        assert "not shortest-path betweenness" in descriptions["Topological Bottleneck"]
        assert "Inverse aggregate structural cost" in descriptions["Structural Resilience (R)"]
        assert table.item(5,1).text()=="N/A"
    finally:
        window.close()
