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


def test_live_panel_and_file_dialog(tmp_path, monkeypatch):
    import json
    import torch
    from torch import nn
    from graphyco.visualizer import gui
    from graphyco.visualizer.diagnostics import LiveTrainingDiagnostics
    from graphyco.visualizer.query import QueryEngine
    app=QApplication.instance() or QApplication([])
    assert app is not None
    model=nn.Sequential(nn.Linear(2,2),nn.ReLU())
    with torch.no_grad():
        model[0].weight.fill_(1.)
        model[0].bias.zero_()
    diag=LiveTrainingDiagnostics(model)
    window=VisualizerDesktopApp(diagnostics=diag)
    window.live_timer.stop()
    try:
        import gc
        from shiboken6 import isValid
        gc.collect()
        assert isValid(window.web_view)
        assert window.tabs.count()==1
        window._poll_live_diagnostics()
        for step,scale in enumerate((1.0,100.0,float("nan")),1):
            with diag.observe_step(step,loss=0.5):
                model.zero_grad(set_to_none=True)
                model(torch.ones(2,2)).sum().mul(scale).backward()
            window._poll_live_diagnostics()
            snapshot=diag.get_snapshot()
            assert window.card_step.text()==f"Step: {step}"
            assert window.card_loss.text()=="Loss: 0.5000"
            assert snapshot["health_status"] in window.card_health.text()
            assert window.live_layer_table.rowCount()==len(snapshot["layers"])
            assert snapshot["active_bottleneck_layer"] in window.card_bneck.text()
            window._poll_live_diagnostics()
        assert "NaN or Inf" in window.alert_feed.toPlainText()
        payload={"architectures":{"Example":{"summary":{"name":"Example"}}}}
        p=tmp_path/"valid.json"
        p.write_text(json.dumps(payload))
        monkeypatch.setattr(gui.QFileDialog,"getOpenFileName",lambda *a,**kw:(str(p),""))
        window._open_json_dialog()
        assert window.query_engine.get_summary()["name"]=="Example"
        assert window.tabs.count()==3
        assert window.tabs.indexOf(window._tab_graph)>=0
        assert window.tabs.indexOf(window._tab_inv)>=0
        assert "valid.json" in window.status_bar.currentMessage()
        window.load_data(QueryEngine(payload))
        assert window.tabs.count()==3
        monkeypatch.setattr(gui.QFileDialog,"getOpenFileName",lambda *a,**kw:("",""))
        window._open_json_dialog()
        bad=tmp_path/"invalid.json"
        bad.write_text("not json")
        errors=[]
        monkeypatch.setattr(gui.QFileDialog,"getOpenFileName",lambda *a,**kw:(str(bad),""))
        monkeypatch.setattr(gui.QMessageBox,"critical",lambda *a:errors.append(a[-1]))
        window._open_json_dialog()
        assert errors and "Failed to load JSON" in errors[0]
    finally:
        window.close()
        diag.close()


def test_desktop_export_and_public_entrypoints(tmp_path):
    import json
    import graphyco
    from graphyco.visualizer import launch_app, launch_desktop_app, visualize
    app=QApplication.instance() or QApplication([])
    assert app is not None
    assert graphyco.VisualizerDesktopApp is VisualizerDesktopApp
    payload={"architectures":{"Example":{"summary":{"name":"Example"}}}}
    window=launch_desktop_app(data=payload)
    try:
        assert window.query_engine.default_arch=="Example"
    finally:
        window.close()
    p=tmp_path/"benchmark.json"
    p.write_text(json.dumps(payload))
    for target,name in ((payload,"dict"),(str(p),"file")):
        dest=tmp_path/(name+".html")
        visualize(target,open_browser=False,export_html=str(dest))
        assert 'id="embedded-data"' in dest.read_text()
    launch_app(data=payload,open_browser=False)
    with pytest.raises(AttributeError):
        getattr(graphyco,"nonexistent_export")
