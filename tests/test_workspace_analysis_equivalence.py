"""P2: verify the actual shipped renderer against Python-computed report values."""
import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from graphyco.visualizer.query import extract_benchmark_json, QueryEngine
from graphyco.visualizer.renderer import Renderer, _json_safe
from graphyco.bridge.torch_bridge import trace_to_graph
from graphyco.core.evaluation import evaluate
from graphyco.observer.grad_observer import DynamicNodeRecord, compute_tensor_stats
from graphyco.observer.grad_eval import evaluate_dynamic_flow
from graphyco.observer.analysis_policy import AnalysisPolicy, NodeIdentityRegistry, NodeIdentity

def safe(x):
    return json.loads(json.dumps(_json_safe(x),allow_nan=False))

@pytest.fixture
def browser():
    playwright=pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as pw:
        b=pw.chromium.launch(args=["--no-sandbox"])
        try:yield b
        finally:b.close()

def page_for(browser,tmp_path,payload):
    p=tmp_path/"workspace.html"
    Renderer().export(payload,str(p))
    page=browser.new_page(viewport={"width":1440,"height":900})
    errors=[]
    page.on("pageerror",lambda error:errors.append(str(error)))
    page.goto(p.as_uri())
    page.wait_for_function("window.cartography && cartography.analysisRows")
    return page,errors

def groups(page):
    return {r["label"]:r for r in page.evaluate("cartography.analysisRows()")}

def test_real_model_original_analysis_and_overlay_equivalence(browser,tmp_path):
    torch.manual_seed(42);torch.set_num_threads(1)
    m=nn.Sequential(nn.Linear(4,8),nn.Tanh(),nn.Linear(8,2))
    data=safe(extract_benchmark_json(m,inputs=torch.randn(3,4),steps=4,arch_name="Measured model"))
    a=data["architectures"]["Measured model"];dyn=a["dynamic_evaluation"]
    q=QueryEngine(data)
    page,errors=page_for(browser,tmp_path,data)
    actual=groups(page)
    expected={
        "Structure":a["static_evaluation"],
        "Summary aliases":q.get_summary("Measured model"),
        "Gradient concentration":dyn["bottleneck"],
        "Activation-gradient alignment":dyn["alignment"],
        "Topology-gradient correspondence":dyn["correspondence"],
        "Gradient anomalies":q.get_anomalies("Measured model"),
        "Edge attenuation":q.get_attenuation("Measured model"),
        "Temporal stability":dyn["temporal"],
        "Structural ablation (legacy single-root reachability loss)":q.get_ablation("Measured model"),
    }
    # QueryEngine summary contract differs for aggregate queries: use per-architecture result.
    for label,expected_value in expected.items():
        assert actual[label]["value"]==expected_value,label
        assert "Report-level" in actual[label]["scope"]
    assert page.locator("#summary").get_by_text("Gradient anomalies",exact=True).count()==1
    assert page.locator("#summary").get_by_text("Edge attenuation",exact=True).count()==1
    for j,row in enumerate(data["step_trajectories"]["Measured model"]):
        page.locator("#step-slider").evaluate("(e,j)=>{e.value=j;e.dispatchEvent(new Event('input'))}",j)
        for mode,field in [("gradient","grad_rms"),("activation","act_rms"),("param","param_grad_rms"),("sensitivity","ratio_grad_act")]:
            page.select_option("#metric",mode)
            for nid,r in row["nodes"].items():
                expected_value=r[field] if r["observed"][field] else None
                actual_value=page.evaluate("([n,m])=>cartography.metric(n,m)",[nid,mode])
                assert actual_value==expected_value,(mode,nid,j)
                locator=page.locator("[data-node]").filter(has=page.locator("title")).all()
            for nid,r in row["nodes"].items():
                marker=page.locator('[data-node="'+nid+'"]')
                assert marker.get_attribute("data-metric")== (None if not r["observed"][field] else page.evaluate("x=>String(x)",r[field]))
        for mode,key in [("topology","perturbation_profile"),("stability","temporal"),("type","node_categories")]:
            page.select_option("#metric",mode)
            values=a["static_evaluation"].get(key,{}) if mode=="topology" else dyn.get(key,{}) if mode=="stability" else dyn["correspondence"].get(key,{})
            for nid in a["static_graph"]["nodes"]:
                value=values.get(nid)
                if mode=="stability" and isinstance(value,dict):value=value.get("cv")
                assert page.evaluate("([n,m])=>cartography.metric(n,m)",[nid,mode])==value,(mode,nid)
    assert not errors,errors
    page.close()

def test_explicit_policy_scopes_missing_and_categorical_markers(browser,tmp_path):
    class Fan(nn.Module):
        def forward(self,x):return x*2+x*3
    graph=trace_to_graph(Fan());ids=list(graph.nodes)
    z=compute_tensor_stats(torch.zeros(2));o=compute_tensor_stats(torch.ones(2))
    records={ids[0]:DynamicNodeRecord(ids[0],"placeholder",activation=o,activation_gradient=z,ratio_grad_act=0.),ids[1]:DynamicNodeRecord(ids[1],"call_function",activation=o)}
    registry=NodeIdentityRegistry();registry.register(NodeIdentity(ids[0],"fixture",0,execution="executed"));registry.register(NodeIdentity(ids[1],"fixture",1,execution="not_executed"))
    static=evaluate(graph)
    dyn=evaluate_dynamic_flow(graph,records,static_perturbation_profile=static["perturbation_profile"],trajectory=[records,records],analysis_policy=AnalysisPolicy(gradient_policy="observed_only"),identity_registry=registry)
    # Controlled schema fixture for categorical rendering, independent of classification thresholds.
    categories={nid:f"Type {roman}" for nid,roman in zip(ids,["I","II","III","IV"])}
    final=dict(dyn);final["correspondence"]={**dyn["correspondence"],"node_categories":categories}
    name="Scope fixture"
    payload=safe({"architectures":{name:{"static_graph":graph.to_dict(),"static_evaluation":static,"dynamic_evaluation":final,"nodes":{k:r.to_dict() for k,r in records.items()}}},"step_trajectories":{name:[
        {"step":3,"nodes":{ids[0]:{"act_rms":1.,"grad_rms":0.,"observed":{"act_rms":True,"grad_rms":True}},ids[1]:{"grad_rms":0.,"observed":{"grad_rms":False}}},"dynamic_evaluation":dyn},
        {"step":9,"nodes":{ids[0]:{"grad_rms":2.,"observed":{"grad_rms":True}}}},
        {"step":21,"nodes":{ids[0]:{"grad_rms":4.,"observed":{"grad_rms":True}}}},
    ]}})
    page,errors=page_for(browser,tmp_path,payload)
    a=groups(page);assert a["Observation policy"]["value"]==dyn["policy"]
    assert a["Coverage"]["value"]==safe(dyn["coverage"])
    assert a["Metric populations"]["value"]==safe(dyn["metric_populations"])
    assert a["Node identities"]["value"]==safe(dyn["observations"])
    assert a["Coverage"]["scope"]=="Observation 3"
    page.select_option("#metric","gradient")
    assert page.locator('[data-node="'+ids[0]+'"]').get_attribute("data-metric")=="0"
    assert page.locator('[data-node="'+ids[1]+'"]').get_attribute("stroke-dasharray")=="2 2"
    page.locator('[data-node="'+ids[0]+'"]').dispatch_event("click")
    series=page.locator('[data-series="grad_rms"] circle')
    assert series.count()==3
    cx=[float(x) for x in series.evaluate_all("es=>es.map(e=>e.getAttribute('cx'))")]
    assert math.isclose((cx[2]-cx[1])/(cx[1]-cx[0]),2.0,rel_tol=1e-9)
    page.click("#btn-next")
    assert groups(page)["Coverage"]["scope"]=="Report-level (not current observation)"
    page.select_option("#metric","type")
    strokes=[page.locator('[data-node="'+nid+'"]').get_attribute("stroke-dasharray") for nid in categories]
    assert len(set(strokes))==4
    for nid,category in categories.items():assert page.locator('[data-node="'+nid+'"]').get_attribute("data-category")==category
    page.evaluate("cartography.loadData({architectures:{static:{static_graph:{nodes:{a:{}},edges:[]}}}})")
    assert groups(page)["Observation policy"]["value"] is None
    assert groups(page)["Edge attenuation"]["value"] is None
    assert not errors,errors
    page.close()
