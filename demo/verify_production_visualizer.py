"""Integration gates for the shipped cartography UI, not the demo."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from graphyco.visualizer.query import QueryEngine, extract_benchmark_json
from graphyco.visualizer.renderer import Renderer
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--demo-source", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    payload = extract_benchmark_json(model, inputs=torch.randn(3, 4), steps=3, arch_name="Actual model")
    renderer = Renderer()
    renderer.export(payload, str(out / "model.html"))
    # Archived topology from the previously verified 25-graph demo.
    graphs = sorted((args.demo_source / "graphs").glob("*.json"))
    assert len(graphs) == 25
    atlas = {"architectures": {}}
    for path in graphs:
        raw = json.loads(path.read_text())
        atlas["architectures"][raw["name"]] = {"static_graph": raw}
    renderer.export(atlas, str(out / "atlas.html"))
    # A controlled input for missing/zero/step-specific data and cycles.
    graph = {"nodes": {"a": {"purpose": "call_module"}, "b": {"purpose": "call_module"}}, "edges": [{"source": "a", "target": "b"}], "provenance": {"graph_kind": "fx_symbolic_trace"}}
    cyclic = {**graph, "edges": graph["edges"] + [{"source": "b", "target": "a"}, {"source": "a", "target": "a"}]}
    contract = {"architectures": {"Contract": {"static_graph": graph, "nodes": {"a": {"activation_gradient": {"rms": 77}}}, "static_evaluation": {"perturbation_profile": {"a": 0}}, "dynamic_evaluation": {"temporal": {"a": {"cv": .2}}, "correspondence": {"node_categories": {"a": "Type I"}}}}}, "step_trajectories": {"Contract": [
        {"step": 3, "nodes": {"a": {"grad_rms": 0, "observed": {"grad_rms": True}}, "b": {"grad_rms": 0, "observed": {"grad_rms": False}}}},
        {"step": 9, "static_graph": cyclic, "nodes": {"a": {"grad_rms": 2}, "b": {"grad_rms": 0}}},
    ]}, "ablation_validation": {"Contract": {"a": .25}}}
    renderer.export(contract, str(out / "contract.html"))
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((out / "model.html").as_uri())
        assert page.locator("#layout").input_value() == "Layered"
        assert page.locator("#step-slider").get_attribute("max") == "2"
        assert page.locator("[data-node]").count() == len(payload["architectures"]["Actual model"]["static_graph"]["nodes"])
        for i, observation in enumerate(payload["step_trajectories"]["Actual model"]):
            page.locator("#step-slider").evaluate("(e,i)=>{e.value=i;e.dispatchEvent(new Event('input'))}", i)
            for nid, rec in observation["nodes"].items():
                expected = rec["grad_rms"] if rec["observed"]["grad_rms"] else None
                actual = page.evaluate("id=>cartography.metric(id,'gradient')", nid)
                assert actual == expected, (nid, actual, expected)
        page.select_option("#metric", "gradient")
        page.select_option("#theme", "dark")
        page.screenshot(path=str(out / "model-dark.png"))
        page.goto((out / "contract.html").as_uri())
        page.select_option("#metric", "gradient")
        assert page.locator('[data-node="a"]').get_attribute("data-metric") == "0"
        assert page.locator('[data-node="b"]').get_attribute("data-metric") is None
        assert page.locator('[data-node="b"]').get_attribute("stroke-dasharray") == "2 2"
        page.click("#btn-next")
        assert page.locator("#step-display").inner_text() == "t=9"
        assert page.locator("[data-edge]").count() == 3
        assert page.evaluate("cartography.graph().cyclic")
        assert page.evaluate("cartography.metric('b','gradient')") is None
        page.click("#btn-prev")
        assert page.locator("[data-edge]").count() == 1
        page.locator('[data-node="a"]').dispatch_event("click")
        assert "0.25" in page.locator("#inspect").inner_text()
        page.click("#close")
        page.evaluate("window.injectLiveTelemetry(100,0.5,{a:{grad_rms:0,observed:{grad_rms:true}}},{grad_bottleneck_gmax:1})")
        assert page.locator("#step-display").inner_text() == "t=100 · L=0.5"
        assert page.evaluate("cartography.metric('a','gradient')") == 0
        assert page.evaluate("cartography.metric('b','gradient')") is None
        page.evaluate("window.injectLiveTelemetry(101,null,{a:{grad_rms:4}},{});window.injectLiveTelemetry(101,null,{a:{grad_rms:5}},{})")
        assert page.locator("#step-slider").get_attribute("max") == "1"
        assert page.evaluate("cartography.metric('a','gradient')") == 5
        page.goto((out / "atlas.html").as_uri())
        for i, (_, a) in enumerate(atlas["architectures"].items()):
            page.select_option("#model", str(i))
            for mode in ("Layered", "Force-directed", "Hybrid", "Radial Atlas"):
                page.select_option("#layout", mode)
                actual = page.evaluate("""()=>{const d=cartography.graph(),m=document.querySelector('#layout').value;return {nodes:[...document.querySelectorAll('[data-node]')].map(x=>x.dataset.node).sort(),edges:[...document.querySelectorAll('[data-edge]')].map(x=>[x.dataset.source,x.dataset.target]),finite:cartography.positions(d,m).every(p=>p.every(Number.isFinite)),repeat:JSON.stringify(cartography.positions(d,m))===JSON.stringify(cartography.positions(d,m))}}""")
                assert actual["nodes"] == sorted(a["static_graph"]["nodes"])
                assert sorted(actual["edges"]) == sorted([[e["source"], e["target"]] for e in a["static_graph"]["edges"]])
                assert actual["finite"] and actual["repeat"]
                for theme, paper in (("light", "#faf9f6"), ("dark", "#151515")):
                    page.select_option("#theme", theme)
                    assert page.locator("#atlas > rect").get_attribute("fill") == paper
                    assert page.locator("[data-node]").count() == len(actual["nodes"])
                if mode == "Layered" and i < 6:
                    page.screenshot(path=str(out / f"architecture-{i}-dark.png"))
            page.select_option("#layout", "Layered")
        # Actual browser wheel event at a visible off-center node.
        page.select_option("#model", "0")
        page.select_option("#layout", "Layered")
        err = page.evaluate("""()=>{const svg=document.querySelector('#atlas'),p=svg.querySelector('[data-node]'),id=p.dataset.node;const center=()=>{const e=[...svg.querySelectorAll('[data-node]')].find(x=>x.dataset.node===id),b=e.getBBox();return new DOMPoint(b.x+b.width/2,b.y+b.height/2).matrixTransform(e.getScreenCTM())};const a=center();svg.dispatchEvent(new WheelEvent('wheel',{clientX:a.x,clientY:a.y,deltaY:-400,cancelable:true}));const b=center();return Math.hypot(a.x-b.x,a.y-b.y)}""")
        assert err < 2, err
        # Import the same exported JSON from disk; no embedded demo is required.
        p = out / "model.json"
        p.write_text(json.dumps(payload))
        page.locator("#json-input").set_input_files(str(p))
        page.wait_for_function("cartography.graph().name === 'Actual model'")
        assert not errors, errors
        browser.close()
    (out / "integration.json").write_text(json.dumps({"graph_views": 100, "theme_views": 200, "actual_model_playback": True, "missing_zero_contract": True, "cycle_and_step_topology": True, "live_injection": True, "json_import": True, "cursor_zoom": True}, indent=2))
    print("Integrated browser gates passed")


if __name__ == "__main__":
    main()
