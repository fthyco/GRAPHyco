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


def test_visualize_model_and_default_file(tmp_path,monkeypatch):
    import json
    import torch
    from torch import nn
    from graphyco import bridge
    from graphyco.visualizer import gui
    monkeypatch.chdir(tmp_path)
    model=nn.Sequential(nn.Linear(2,3),nn.Tanh(),nn.Linear(3,1))
    bridge.visualize(model,inputs=torch.ones(2,2),steps=1,open_browser=False,export_json="benchmark.json",export_html="model.html")
    payload=json.loads((tmp_path/"benchmark.json").read_text())
    assert len(payload["architectures"])==1
    assert (tmp_path/"model.html").is_file()
    assert bridge.extract_benchmark_json(payload) is payload
    (tmp_path/"dynamic_flow_benchmark.json").write_text(json.dumps(payload))
    bridge.launch_app(open_browser=False)
    gui.visualize(open_browser=False)
    monkeypatch.setattr(gui,"HAS_WEBENGINE",False)
    app=QApplication.instance() or QApplication([])
    assert app is not None
    window=VisualizerDesktopApp(data=payload)
    try:
        assert window.web_view is None
        assert window.invariants_table.rowCount()>0
        window._render_graph_view()
        window.load_data({"architectures":{}})
    finally:
        window.close()

def test_gui_cli_launches_existing_application(tmp_path,monkeypatch,capsys):
    import json
    import sys
    import pytest
    from graphyco.visualizer import gui
    from graphyco.visualizer.__main__ import main
    app=QApplication.instance() or QApplication([])
    assert app is not None
    # Only the event-loop boundary is replaced; real windows are constructed.
    actual=gui.launch_desktop_app
    windows=[]
    def launch(**kw):
        window=actual(**kw)
        windows.append(window)
        return window
    monkeypatch.setattr(gui,"launch_desktop_app",launch)
    monkeypatch.setattr(QApplication,"exec",lambda self:0)
    p=tmp_path/"model.json"
    p.write_text(json.dumps({"architectures":{"Example":{"summary":{"name":"Example"}}}}))
    try:
        for argv,expected in ((["graphyco","--json",str(p)],"Example"),(["graphyco","--model","mlp","--steps","1"],"Sequential MLP")):
            monkeypatch.setattr(sys,"argv",argv)
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code==0
            assert windows[-1].query_engine.default_arch==expected
        assert "[Visualizer]" in capsys.readouterr().out
    finally:
        for window in windows:
            window.close()

def test_live_window_with_dummy_input():
    import torch
    from torch import nn
    from graphyco.visualizer.diagnostics import LiveTrainingDiagnostics
    app=QApplication.instance() or QApplication([])
    assert app is not None
    model=nn.Sequential(nn.Linear(2,2),nn.Tanh())
    diag=LiveTrainingDiagnostics(model,dummy_input=torch.ones(2,2))
    window=VisualizerDesktopApp(diagnostics=diag)
    try:
        window.live_timer.stop()
        assert window.tabs.count()==3
        assert window.query_engine is not None
        with diag.observe_step(1):
            with torch.no_grad():
                model(torch.ones(2,2))
        window._poll_live_diagnostics()
        assert window.card_loss.text()=="Loss: N/A"
        assert window.card_bneck.text()=="Bottleneck: None"
    finally:
        window.close()
        diag.close()


@pytest.mark.parametrize("kind",["file","dict","engine"])
def test_browser_fallback_exports_real_report(tmp_path,monkeypatch,kind):
    import builtins
    import json
    import webbrowser
    from pathlib import Path
    from graphyco.visualizer import gui
    from graphyco.visualizer.query import QueryEngine
    payload={"architectures":{"Example":{"summary":{"name":"Example"}}}}
    path=tmp_path/"benchmark.json"
    path.write_text(json.dumps(payload))
    target={"file":str(path),"dict":payload,"engine":QueryEngine(payload)}[kind]
    original=builtins.__import__
    def without_qt(name,*args,**kwargs):
        if name=="PySide6.QtWidgets":
            raise ImportError("simulated optional backend unavailable")
        return original(name,*args,**kwargs)
    opened=[]
    monkeypatch.setattr(builtins,"__import__",without_qt)
    monkeypatch.setattr(webbrowser,"open",lambda url:opened.append(url))
    try:
        gui.launch_app(data=target)
        assert len(opened)==1
        report=Path(opened[0].removeprefix("file://"))
        assert 'id="embedded-data"' in report.read_text()
        assert '"Example"' in report.read_text()
    finally:
        for url in opened:
            Path(url.removeprefix("file://")).unlink(missing_ok=True)


def test_inline_missing_ipython_reports_actionable_message(monkeypatch,capsys):
    import sys
    from graphyco.visualizer import visualize_inline
    monkeypatch.setitem(sys.modules,"IPython.display",None)
    visualize_inline({"architectures":{}},steps=1)
    assert "IPython is not available" in capsys.readouterr().out
