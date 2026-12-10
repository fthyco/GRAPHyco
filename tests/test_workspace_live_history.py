"""P5: actual native training history plus browser bounded live observations."""
import pytest
import torch
from torch import nn
from graphyco.bridge.grad_bridge import LiveTrainingMonitor
from graphyco.visualizer.renderer import Renderer

def test_1000_native_observations_bounded_and_no_stale_gradients():
    torch.manual_seed(42);torch.set_num_threads(1)
    m=nn.Sequential(nn.Linear(2,2),nn.Tanh())
    opt=torch.optim.SGD(m.parameters(),lr=.001)
    mon=LiveTrainingMonitor(m,mode="module",max_history_steps=8)
    try:
        for i in range(1000):
            with mon.observe(i):
                opt.zero_grad(set_to_none=True)
                y=m(torch.ones(2,2));y.square().mean().backward();opt.step()
            assert len(mon.trajectory)<=8
        assert [s.step for s in mon.trajectory]==list(range(992,1000))
        with mon.observe(1001):
            with torch.no_grad():m(torch.ones(2,2))
        assert all(r.activation_gradient is None for r in mon.latest_state.node_records.values())
    finally:mon.close()
    assert not any(mod._forward_hooks or mod._backward_hooks for mod in m.modules())

def test_browser_1000_live_observations_bounded_and_no_stale_values(tmp_path):
    pw=pytest.importorskip("playwright.sync_api")
    g={"nodes":{"a":{"purpose":"Linear"},"b":{"purpose":"ReLU"}},"edges":[{"source":"a","target":"b","edge_type":"contains"}],"provenance":{"graph_kind":"module_hierarchy"}}
    h=tmp_path/"live.html";Renderer().export({"architectures":{"live":{"static_graph":g}}},str(h))
    with pw.sync_playwright() as p:
        browser=p.chromium.launch(args=["--no-sandbox"]);page=browser.new_page()
        errors=[];page.on("pageerror",lambda e:errors.append(str(e)));page.goto(h.as_uri())
        page.evaluate("""()=>{for(let i=0;i<1000;i++)window.injectLiveTelemetry(i,null,{a:{grad_rms:i,observed:{grad_rms:true}}},{})}""")
        assert page.locator("#step-slider").get_attribute("max")=="255"
        assert page.evaluate("cartography.metric('a','gradient')")==999
        page.evaluate("window.injectLiveTelemetry(1001,null,{b:{grad_rms:0,observed:{grad_rms:true}}},{})")
        assert page.evaluate("cartography.metric('a','gradient')") is None
        assert page.evaluate("cartography.metric('b','gradient')")==0
        page.select_option("#flow-mode","backward")
        assert page.locator("[data-flow-edge]").count()==0
        assert not errors,errors;browser.close()
