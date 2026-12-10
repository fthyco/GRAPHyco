"""P4 browser gate on actual measured snapshots from the production API."""
import argparse,json,math
from pathlib import Path
import torch
from torch import nn
from playwright.sync_api import sync_playwright
from graphyco.observer.measured_flow import measure_edge_flow,measured_flow_report
from graphyco.visualizer.renderer import Renderer

def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    class Fan(nn.Module):
        def __init__(self):
            super().__init__();self.a=nn.Linear(2,2,bias=False);self.b=nn.Linear(2,2,bias=False)
        def forward(self,x):return self.a(x)+self.b(x)+x*0
    torch.manual_seed(42);torch.set_num_threads(1);m=Fan().eval();x=torch.tensor([[1.,2.],[3.,4.]])
    rows=[measure_edge_flow(m,x,step=3)]
    with torch.no_grad():m.a.weight.mul_(.25);m.b.weight.mul_(2)
    rows.append(measure_edge_flow(m,x,step=9))
    rows.append(measure_edge_flow(m,x*2,step=21)) # deliberately incomparable
    data=measured_flow_report(rows,"Fixed probe with incomparable last observation")
    (out/"flow.json").write_text(json.dumps(data,allow_nan=False))
    html=out/"workspace.html";Renderer().export(data,str(html))
    checked=0
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--no-sandbox"]);page=browser.new_page(viewport={"width":1440,"height":900},reduced_motion="reduce")
        errors=[];page.on("pageerror",lambda e:errors.append(str(e)));page.goto(html.as_uri())
        assert page.locator("#flow-mode").input_value()=="structure"
        assert page.locator("[data-flow-edge]").count()==0
        edge_count=len(rows[0]["edge_flow"]);assert page.locator("[data-edge]").count()==edge_count
        def seek(i):
            page.locator("#step-slider").evaluate("(e,i)=>{e.value=i;e.dispatchEvent(new Event('input'))}",i)
        def inspect_values():
            return page.evaluate("""()=>Object.fromEntries([...document.querySelectorAll('[data-edge]')].map(e=>[e.dataset.source+'->'+e.dataset.target,{value:e.hasAttribute('data-flow-value')?Number(e.dataset.flowValue):null,available:e.dataset.flowAvailable,dash:e.getAttribute('stroke-dasharray')}]))""")
        for mode in ("forward","backward","contribution"):
            page.select_option("#flow-mode",mode);domain=page.evaluate("(m)=>cartography.flowDomain(m,'absolute')",mode)
            for i,row in enumerate(rows):
                seek(i);actual=inspect_values()
                assert len(actual)==edge_count
                for key,r in row["edge_flow"].items():
                    expected=r[mode+"_rms"]
                    assert actual[key]["value"]==expected,(mode,key,i)
                    assert actual[key]["available"]==str(expected is not None).lower()
                    if expected is None:assert actual[key]["dash"]=="2 4"
                    checked+=1
                assert page.evaluate("(m)=>cartography.flowDomain(m,'absolute')",mode)==domain
                assert page.evaluate("""()=>[...document.querySelectorAll('[data-flow-edge]')].every(e=>{const k=e.dataset.flowEdge,b=[...document.querySelectorAll('[data-edge]')].find(p=>p.dataset.source+'->'+p.dataset.target===k);return b&&e.getAttribute('d')===b.getAttribute('d')})""")
                if mode in ("forward","backward"):
                    assert page.evaluate("""m=>[...document.querySelectorAll('[data-flow-edge]')].every(e=>{const id=e.getAttribute('stroke').slice(5,-1),g=document.getElementById(id),p=e.getPointAtLength(m==='backward'?e.getTotalLength():0);return g&&Math.abs(Number(g.getAttribute('x1'))-p.x)<.001&&Math.abs(Number(g.getAttribute('y1'))-p.y)<.001})""",mode)
                else:assert page.locator("#flow-scope").is_hidden()
            seek(1)
            page.select_option("#flow-delta","first")
            actual=inspect_values()
            for key,r in rows[1]["edge_flow"].items():
                v,b=r[mode+"_rms"],rows[0]["edge_flow"][key][mode+"_rms"]
                expected=None if v is None or b is None else v-b
                if expected is None:assert actual[key]["value"] is None
                else:assert math.isclose(actual[key]["value"],expected,rel_tol=1e-12,abs_tol=1e-15)
                checked+=1
            seek(2);assert all(x["value"] is None for x in inspect_values().values())
            page.select_option("#flow-delta","absolute");seek(1)
            if mode in ("forward","backward"):
                page.select_option("#flow-scope","event")
                for j,group in enumerate(rows[1]["flow_events"][mode]):
                    page.locator("#flow-event").evaluate("(e,j)=>{e.value=j;e.dispatchEvent(new Event('input'))}",j)
                    expected={k for k in group if rows[1]["edge_flow"][k][mode+"_rms"] not in (0,None)}
                    assert set(page.locator('[data-flow-edge][data-current="true"]').evaluate_all("es=>es.map(e=>e.dataset.flowEdge)"))==expected
                page.select_option("#flow-scope","sweep")
                events=rows[1]["flow_events"][mode]
                for j in range(len(events)):
                    page.locator("#flow-event").evaluate("(e,j)=>{e.value=j;e.dispatchEvent(new Event('input'))}",j)
                    weights={}
                    for lag,w in enumerate((1,.48,.22,.10,.045)):
                        if j>=lag:
                            for key in events[j-lag]:weights.setdefault(key,w)
                    actual=page.locator("[data-flow-edge]").evaluate_all("""es=>es.map(e=>({key:e.dataset.flowEdge,ratio:Number(e.getAttribute('opacity'))/Number(e.dataset.fullOpacity)}))""")
                    assert actual and all(math.isclose(r["ratio"],weights.get(r["key"],.018),rel_tol=1e-9) for r in actual)
                    assert page.evaluate("""()=>{const nodes=[...document.querySelectorAll('[data-node]')],strength=new Map(nodes.map(e=>[Number(e.dataset.nodeIndex),0]));for(const e of document.querySelectorAll('[data-flow-edge]')){const z=Number(e.dataset.strength)*Number(e.getAttribute('opacity'))/Number(e.dataset.fullOpacity);for(const i of [Number(e.dataset.sourceIndex),Number(e.dataset.targetIndex)])strength.set(i,Math.max(strength.get(i),z))}return nodes.every(e=>Math.abs(Number(e.dataset.incidentEmphasis)-strength.get(Number(e.dataset.nodeIndex)))<1e-9)}""")
                page.select_option("#flow-scope","all")
            page.select_option("#theme","dark" if mode=="backward" else "light");page.screenshot(path=str(out/(mode+".png")))
        # Changing a visual metric must reuse topology and geometry.
        page.select_option("#flow-mode","forward")
        assert page.evaluate("""()=>{const e=document.querySelector('[data-edge]'),n=document.querySelector('[data-node]'),d=e.getAttribute('d');document.querySelector('#flow-mode').value='backward';cartography.draw(false);return e===document.querySelector('[data-edge]')&&n===document.querySelector('[data-node]')&&d===e.getAttribute('d')}""")
        assert page.evaluate("""()=>{const d=cartography.flowDomain('backward','absolute');return d.cap<=d.max&&d.k>0&&flowFraction(0,d)===0&&flowFraction(d.max,d)===1}""")
        # V0 regression: toolbar wrapping is a real resize, not a mode change.
        viewport_checks=[]
        for width in (390,1024,1440,1500,1600,1920):
            page.set_viewport_size({"width":width,"height":900})
            page.select_option("#flow-mode","contribution")
            page.select_option("#flow-mode","forward")
            assert page.evaluate("()=>viewportWidth()===W"),width
            assert page.evaluate("""()=>{const e=document.querySelector('[data-edge]'),n=document.querySelector('[data-node]'),d=e.getAttribute('d');document.querySelector('#flow-mode').value='backward';cartography.draw(false);return e===document.querySelector('[data-edge]')&&n===document.querySelector('[data-node]')&&d===e.getAttribute('d')}"""),width
            for scope in ("sweep","all"):
                page.select_option("#flow-scope",scope)
                assert page.evaluate("()=>viewportWidth()===W"),(width,scope)
            viewport_checks.append(width)
        # Equal topology in distinct raw checkpoint objects should keep scene
        # identity; the raw measurement must still advance to the new step.
        page.select_option("#flow-mode","forward")
        seek(0)
        page.wait_for_function("()=>viewportWidth()===W")
        result=page.evaluate("""()=>{const e=document.querySelector('[data-edge]'),n=document.querySelector('[data-node]'),g=graph(),d=e.getAttribute('d'),raw=currentRaw();const input=document.querySelector('#step-slider');input.value=1;input.dispatchEvent(new Event('input'));return {retained:e===document.querySelector('[data-edge]')&&n===document.querySelector('[data-node]'),geometry:d===e.getAttribute('d'),changedRaw:raw!==currentRaw(),graph:g===graph(),step:step().step}}""")
        assert result=={"retained":True,"geometry":True,"changedRaw":True,"graph":True,"step":9},result
        for key,r in rows[1]["edge_flow"].items():
            assert inspect_values()[key]["value"]==r["forward_rms"],key
        # Actual viewport resize legitimately invalidates projected geometry.
        page.evaluate("""()=>{window.v0Edge=document.querySelector('[data-edge]');window.v0Path=v0Edge.getAttribute('d');window.v0Width=W}""")
        page.set_viewport_size({"width":900,"height":700})
        page.wait_for_function("()=>viewportWidth()===W&&W!==v0Width")
        assert page.evaluate("""()=>v0Edge!==document.querySelector('[data-edge]')&&v0Path!==document.querySelector('[data-edge]').getAttribute('d')""")
        assert page.locator("[data-edge]").count()==edge_count
        assert page.locator("[data-node]").count()==len(rows[1]["static_graph"]["nodes"])
        for key,r in rows[1]["edge_flow"].items():
            assert inspect_values()[key]["value"]==r["forward_rms"],key
        page.set_viewport_size({"width":1440,"height":900})
        page.wait_for_function("()=>viewportWidth()===W")
        # V1: independent order-statistic oracle, raw values preserved, stable domain.
        page.select_option("#flow-mode","backward");seek(1)
        actual_before=inspect_values()
        page.click("#info") if page.locator("#panel").is_hidden() else None
        positive=sorted(abs(r["backward_rms"]) for row in rows for r in row["edge_flow"].values() if r["backward_rms"] is not None and r["backward_rms"]!=0)
        q=lambda p:positive[math.floor((len(positive)-1)*p)]
        contrast={}
        for scale in ("robust","full"):
            page.select_option("#flow-scale",scale)
            d=page.evaluate("()=>cartography.flowDomain('backward','absolute')")
            cap=q(.98) if scale=="robust" else q(1)
            assert d["cap"]==cap and d["max"]==q(1) and d["k"]==q(.1)
            assert d["positiveCount"]==len(positive)
            assert d["clippedCount"]==sum(v>cap for v in positive)
            assert math.isclose(d["clippedFraction"],sum(v>cap for v in positive)/len(positive))
            assert inspect_values()==actual_before
            visual=page.locator("[data-flow-edge]").evaluate_all("""es=>es.map(e=>({value:Number(e.dataset.flowValue),alpha:Number(e.dataset.fullOpacity),width:Number(e.getAttribute('stroke-width')),saturated:e.dataset.visualSaturated==='true'}))""")
            visual.sort(key=lambda r:abs(r["value"]))
            assert visual
            for r in visual:assert r["saturated"]==(abs(r["value"])>cap)
            assert all(a["alpha"]<=b["alpha"]+1e-12 and a["width"]<=b["width"]+1e-12 for a,b in zip(visual,visual[1:]))
            if abs(visual[0]["value"])<min(abs(visual[-1]["value"]),cap):
                assert visual[-1]["alpha"]>visual[0]["alpha"] and visual[-1]["width"]>visual[0]["width"]
            contrast[scale]={"domain":d,"lowest":visual[0],"highest":visual[-1],"eligible_current":len(visual)}
            seek(0);assert page.evaluate("()=>cartography.flowDomain('backward','absolute')")==d
            seek(1);assert inspect_values()==actual_before
        assert page.evaluate("""()=>{const fixtures=[[],[0,0],[1],[Number.MIN_VALUE,1e-100,1,1e100,Number.MAX_VALUE],[1,1,1]];return fixtures.every(xs=>['robust','full'].every(s=>{const d=buildFlowDomain(xs,s),vs=[0,...xs].sort((a,b)=>a-b).map(v=>flowFraction(v,d));return vs.every((v,i)=>Number.isFinite(v)&&v>=0&&v<=1&&(i===0||v>=vs[i-1]))&&flowFraction(null,d)===0&&flowFraction(Infinity,d)===0&&(d.cap===0||flowFraction(d.cap,d)===1)}))}""")
        page.select_option("#flow-scale","robust")
        page.click("#close")
        page.screenshot(path=str(out/"v1-contrast.png"))
        (out/"v1-contrast.json").write_text(json.dumps(contrast,indent=2))
        # Real missing/zero edge values and null aggregate shape must not crash.
        page.select_option("#flow-mode","backward");seek(0);page.locator("[data-edge]").first.dispatch_event("click")
        assert "Measured shape" in page.locator("#inspect").inner_text()
        # Containment graphs cannot display tensor flow even with fabricated-looking fields.
        graph={"nodes":{"a":{},"b":{}},"edges":[{"source":"a","target":"b","edge_type":"contains"}],"provenance":{"graph_kind":"module_hierarchy"}}
        page.evaluate("(g)=>cartography.loadData({architectures:{hierarchy:{static_graph:g,edges:{'a->b':1}}}})",graph)
        page.select_option("#flow-mode","backward");assert page.locator("[data-flow-edge]").count()==0
        assert not errors,errors;browser.close()
    (out/"p4.json").write_text(json.dumps({"checked_scalars":checked,"geometry":True,"direction":True,"fixed_domain":True,"event_order":True,"sweep_and_incident_emphasis":True,"retained_geometry":True,"v0_viewport_widths":viewport_checks,"v0_checkpoint_retention":True,"v0_resize_invalidation":True,"incomparable_delta":True,"containment_exclusion":True,"browser_errors":errors},indent=2))
if __name__=="__main__":main()
