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
        assert page.locator("#panel").is_hidden() and not page.locator("#labels").is_checked()
        page.select_option("#theme","light")
        for i in range(25):
            page.select_option("#model",str(i))
            for m in ["Layered","Force-directed","Hybrid"]:
                page.select_option("#layout",m)
                check=page.evaluate("""()=>{const d=cartography.graph(),m=document.querySelector('#layout').value,a=cartography.positions(d,m),b=cartography.positions(d,m);return {id:d.id,n:d.nodes.length,e:d.edges.length,actualN:document.querySelectorAll('[data-node]').length,actualE:document.querySelectorAll('[data-edge]').length,identity:[...document.querySelectorAll('[data-node]')].every(x=>d.nodes.includes(x.dataset.node)),endpoints:[...document.querySelectorAll('[data-edge]')].every(x=>{const e=d.edges[+x.dataset.edge];return x.dataset.source===d.nodes[e[0]]&&x.dataset.target===d.nodes[e[1]]}),repeat:JSON.stringify(a)===JSON.stringify(b),finite:a.every(p=>p.every(Number.isFinite)),depth:m!=='Layered'||d.edges.every(([u,v])=>a[u][2]>a[v][2])}}""")
                assert check["n"]==check["actualN"] and check["e"]==check["actualE"] and all(check[k] for k in ("identity","endpoints","repeat","finite","depth")),check
                for theme,background,ink in [("light","#faf9f6","#252525"),("dark","#151515","#e2e2e2")]:
                    page.select_option("#theme",theme)
                    assert page.locator("html").get_attribute("data-theme")==theme
                    assert page.locator("#atlas > rect").get_attribute("fill")==background
                    assert page.locator("[data-node]").first.get_attribute("stroke")==ink
                    assert page.locator("[data-node]").count()==check["n"] and page.locator("[data-edge]").count()==check["e"]
                    assert page.locator("#panel").is_hidden()
                    if m=="Layered":
                        name=check["id"]+"-"+theme
                        page.screenshot(path=str(plates/(name+".png")),full_page=True)
                        (plates/(name+".svg")).write_text(page.locator("#atlas").evaluate("el=>new XMLSerializer().serializeToString(el)"))
                page.select_option("#theme","light")
                # Anchor both zoom directions at an off-center cursor and verify
                # actual screen coordinates of every node, not just camera state.
                zoom_check=page.evaluate("""()=> {
                    const svg=document.querySelector('#atlas');
                    const centers=()=>Object.fromEntries([...svg.querySelectorAll('[data-node]')].map(el=>{
                        const b=el.getBBox(),p=new DOMPoint(b.x+b.width/2,b.y+b.height/2).matrixTransform(el.getScreenCTM());
                        return [el.dataset.node,[p.x,p.y]]
                    }));
                    const box=svg.getBoundingClientRect(),x=Math.round(box.left+box.width*.71),y=Math.round(box.top+box.height*.29);
                    const wheel=dy=>svg.dispatchEvent(new WheelEvent('wheel',{clientX:x,clientY:y,deltaY:dy,bubbles:true,cancelable:true}));
                    const a=centers();wheel(-400);const b=centers();wheel(400);const c=centers();
                    const r=Math.exp(.4),errs=Object.keys(a).flatMap(k=>[
                        Math.abs(b[k][0]-(x+(a[k][0]-x)*r)),Math.abs(b[k][1]-(y+(a[k][1]-y)*r)),
                        Math.abs(c[k][0]-a[k][0]),Math.abs(c[k][1]-a[k][1])
                    ]);
                    wheel(-100000);const max=centers();wheel(-100000);const maxAgain=centers();
                    wheel(100000);const min=centers();wheel(100000);const minAgain=centers();
                    document.querySelector('#reset').click();
                    const reset=centers();
                    return {maxError:Math.max(...errs),clamp:JSON.stringify(max)===JSON.stringify(maxAgain)&&JSON.stringify(min)===JSON.stringify(minAgain),reset:JSON.stringify(a)===JSON.stringify(reset)};
                }""")
                assert zoom_check["maxError"]<0.01 and zoom_check["clamp"] and zoom_check["reset"],(check["id"],m,zoom_check)
            page.select_option("#layout","Layered")
        page.select_option("#model","0");page.locator("[data-node]").first.dispatch_event("click");assert "incoming" in page.locator("#inspect").inner_text()
        page.locator("#arrows").uncheck();assert page.locator("[data-edge]").first.get_attribute("marker-end")=="none"
        assert page.locator("#panel").is_visible()
        page.locator("#labels").check();assert page.locator('[aria-label="Node annotations"] text').count()>0
        page.locator("#close").click();assert page.locator("#panel").is_hidden()
        page.emulate_media(color_scheme="dark");page.select_option("#theme","system");assert page.locator("html").get_attribute("data-theme")=="dark"
        page.emulate_media(color_scheme="light");page.wait_for_function("document.documentElement.dataset.theme === 'light'")
        assert not errors,errors
        browser.close()
    report=json.loads((out/"verification.json").read_text());report["browser_views_verified"]=75;report["theme_views_verified"]=150;report["cursor_zoom_views_verified"]=75;report["browser_checks"]=["node/edge counts and identities","directed endpoints","finite repeated coordinates","monotonic Layered depth","inspector","arrow toggle","no page errors","light and dark SVG palette","system color scheme","hidden details and optional labels","cursor anchored wheel zoom: screen-coordinate scaling and roundtrip across 75 layouts, clamp and reset"];(out/"verification.json").write_text(json.dumps(report,indent=2))
    print("75 layouts, 150 theme views verified; 50 canonical PNG and SVG plates")
if __name__=="__main__":main()
