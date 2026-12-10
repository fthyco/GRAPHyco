"""Validate the transfer report against measured data; export real screenshots."""
import argparse,json,math
from pathlib import Path
from playwright.sync_api import sync_playwright
def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);a=p.parse_args();o=a.output.resolve()
    payload=json.loads((o/"flow.json").read_text());summary=json.loads((o/"summary.json").read_text())
    assert summary["updates"]==200 and summary["fixed_probe_checkpoints"]==10 and summary["training_observations"]==12
    count=0
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--no-sandbox"]);page=browser.new_page(viewport={"width":1440,"height":900},reduced_motion="reduce")
        errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto((o/"DenseNet121_transfer.html").as_uri());assert page.locator("#flow-mode").input_value()=="structure"
        assert page.locator("[data-node]").count()==433 and page.locator("[data-edge]").count()==967
        assert page.locator("[data-flow-edge]").count()==0
        for i,(name,rows) in enumerate(payload["step_trajectories"].items()):
            page.select_option("#model",str(list(payload["architectures"]).index(name)))
            for m in ("forward","backward","contribution"):
                page.select_option("#flow-mode",m);domain=page.evaluate("(m)=>cartography.flowDomain(m,'absolute')",m)
                for j,row in enumerate(rows):
                    page.locator("#step-slider").evaluate("(e,i)=>{e.value=i;e.dispatchEvent(new Event('input'))}",j)
                    actual=page.evaluate("()=>Object.fromEntries([...document.querySelectorAll('[data-edge]')].map(e=>[e.dataset.source+'->'+e.dataset.target,Number(e.dataset.edgeValue)]))")
                    assert len(actual)==967 and all(math.isclose(v,row["edge_flow"][k][m+"_rms"],rel_tol=1e-12,abs_tol=1e-15) for k,v in actual.items())
                    assert page.evaluate("(m)=>cartography.flowDomain(m,'absolute')",m)==domain
                    count+=len(actual)
                if m=="forward":
                    page.select_option("#theme","light");page.screenshot(path=str(o/(str(i)+"-forward.png")))
                    page.select_option("#flow-scope","event");page.locator("#flow-event").evaluate("(e)=>{e.value=0;e.dispatchEvent(new Event('input'))}")
                    expected={k for k in rows[-1]["flow_events"]["forward"][0] if rows[-1]["edge_flow"][k]["forward_rms"]>0}
                    assert set(page.locator('[data-flow-edge][data-current="true"]').evaluate_all("es=>es.map(e=>e.dataset.flowEdge)"))==expected
                    page.select_option("#flow-scope","all")
                if m=="backward":
                    page.select_option("#theme","dark");page.screenshot(path=str(o/(str(i)+"-backward.png")))
                    page.select_option("#flow-comparison","baseline")
                    delta=page.evaluate("()=>Object.fromEntries([...document.querySelectorAll('[data-edge]')].map(e=>[e.dataset.source+'->'+e.dataset.target,Number(e.dataset.edgeValue)]))")
                    assert all(math.isclose(v,rows[-1]["edge_flow"][k]["backward_rms"]-rows[0]["edge_flow"][k]["backward_rms"],rel_tol=1e-12,abs_tol=1e-15) for k,v in delta.items())
                    page.screenshot(path=str(o/(str(i)+"-delta.png")));page.select_option("#flow-comparison","absolute")
            assert page.locator("#flow-scope").is_hidden()
        for w,h in ((1920,1080),(1440,900),(1024,768),(390,844)):
            page.set_viewport_size({"width":w,"height":h});page.wait_for_timeout(100);assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors,errors;browser.close()
    (o/"browser_verification.json").write_text(json.dumps({"scalar_comparisons":count,"fixed_domains":True,"event_identity":True,"delta_values":True,"viewports":4,"errors":errors},indent=2))
    print("Verified",count,"edge scalar values")
if __name__=="__main__":main()
