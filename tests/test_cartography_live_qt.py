"""Actual QtWebEngine load and live module telemetry mapping."""
import pytest
pytest.importorskip("PySide6.QtWebEngineWidgets")
import torch
from torch import nn
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
from graphyco.visualizer.gui import VisualizerDesktopApp
from graphyco.visualizer.diagnostics import LiveTrainingDiagnostics


def evaluate(page, script):
    loop = QEventLoop()
    result = []
    def callback(value):
        result.append(value)
        loop.quit()
    page.runJavaScript(script, callback)
    QTimer.singleShot(10000, loop.quit)
    loop.exec()
    assert result
    return result[0]


def test_live_cartography_actual_webengine():
    app = QApplication.instance() or QApplication([])
    model = nn.Sequential(nn.Linear(2, 2), nn.ReLU())
    diag = LiveTrainingDiagnostics(model, dummy_input=torch.ones(2, 2))
    window = VisualizerDesktopApp(diagnostics=diag)
    window.live_timer.stop()
    try:
        page = window.web_view.page()
        for _ in range(60):
            if evaluate(page, "typeof window.cartography === 'object'"):
                break
            loop = QEventLoop()
            QTimer.singleShot(100, loop.quit)
            loop.exec()
        assert evaluate(page, "window.cartography.graph().kind") == "module_hierarchy"
        with diag.observe_step(4, loss=0.5):
            model.zero_grad()
            model(torch.ones(2, 2)).sum().backward()
        window._poll_live_diagnostics()
        node_id = window._live_graph_ids["0"]
        import json
        script = "window.cartography.metric(" + json.dumps(node_id) + ",'gradient')"
        assert evaluate(page, script) == pytest.approx(diag.get_snapshot()["observed_gradient_rms"]["0"])
        with diag.observe_step(5):
            with torch.no_grad():
                model(torch.ones(2, 2))
        window._poll_live_diagnostics()
        assert evaluate(page, script + ' === null') is True
        evaluate(page, "document.querySelector('#metric').value='gradient'; cartography.draw(false); true")
        assert evaluate(page, "document.querySelector('[data-node=\"' + " + json.dumps(node_id) + " + '\"]').getAttribute('data-metric') === null") is True
    finally:
        window.close()
        diag.close()
