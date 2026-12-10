"""Exercise all 75 views in a real browser and save canonical plate exports."""
import argparse,json
from pathlib import Path
from playwright.sync_api import sync_playwright
def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--chromium");a=p.parse_args()
    out=a.output.resolve();plates=out/"plates";plates.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        opts={"args":["--no-sandbox"]}
        if a.chromium:opts["executable_path"]=a.chromium
        browser=pw.chromium.launch(**opts);page=browser.new_page(viewport={"width":1440,"height":1060},device_scale_factor=1)
        errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto((out/"index.html").as_uri());assert page.locator("#layout").input_value()=="Layered"
        for i in range(25):
            page.select_option("#model",str(i))
            for m in ["Layered","Force-directed","Hybrid"]:
                page.select_option("#layout",m)
                check=page.evaluate("""()=>{const d=cartography.graph(),m=document.querySelector('#layout').value,a=cartography.positions(d,m),b=cartography.positions(d,m);return {id:d.id,n:d.nodes.length,e:d.edges.length,actualN:document.querySelectorAll('[data-node]').length,actualE:document.querySelectorAll('[data-edge]').length,identity:[...document.querySelectorAll('[data-node]')].every(x=>d.nodes.includes(x.dataset.node)),endpoints:[...document.querySelectorAll('[data-edge]')].every(x=>{const e=d.edges[+x.dataset.edge];return x.dataset.source===d.nodes[e[0]]&&x.dataset.target===d.nodes[e[1]]}),repeat:JSON.stringify(a)===JSON.stringify(b),finite:a.every(p=>p.every(Number.isFinite)),depth:m!=='Layered'||d.edges.every(([u,v])=>a[u][2]>a[v][2])}}""")
                assert check["n"]==check["actualN"] and check["e"]==check["actualE"] and all(check[k] for k in ("identity","endpoints","repeat","finite","depth")),check
                if m=="Layered":
                    page.screenshot(path=str(plates/(check["id"]+".png")),full_page=True)
                    (plates/(check["id"]+".svg")).write_text(page.locator("#atlas").evaluate("el=>new XMLSerializer().serializeToString(el)"))
            page.select_option("#layout","Layered")
        page.select_option("#model","0");page.locator("[data-node]").first.dispatch_event("click");assert "incoming" in page.locator("#inspect").inner_text()
        page.locator("#arrows").uncheck();assert page.locator("[data-edge]").first.get_attribute("marker-end")=="none"
        assert not errors,errors
        browser.close()
    report=json.loads((out/"verification.json").read_text());report["browser_views_verified"]=75;report["browser_checks"]=["node/edge counts and identities","directed endpoints","finite repeated coordinates","monotonic Layered depth","inspector","arrow toggle","no page errors"];(out/"verification.json").write_text(json.dumps(report,indent=2))
    print("75 browser views verified; 25 canonical PNG and SVG plates")
if __name__=="__main__":main()
