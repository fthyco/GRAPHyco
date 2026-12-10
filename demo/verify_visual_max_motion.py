"""Retained scene, deterministic presentation, and actual rAF intervals.
This is CPU/headless evidence, not physical display FPS certification."""
import argparse,json,math,statistics
from pathlib import Path
from playwright.sync_api import sync_playwright
def main():
    p=argparse.ArgumentParser();p.add_argument("html",type=Path);p.add_argument("output",type=Path);a=p.parse_args();o=a.output.resolve();o.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--no-sandbox"]);page=browser.new_page(viewport={"width":1920,"height":1080},reduced_motion="reduce")
        errors=[];page.on("pageerror",lambda e:errors.append(str(e)));page.goto(a.html.resolve().as_uri());page.wait_for_selector("[data-node]")
        page.select_option("#theme","dark");page.select_option("#flow-mode","forward")
        page.evaluate("()=>cartography.setCinema(true)")
        first=page.evaluate("""()=>{const state=cartography.seekCinema(0),e=document.querySelector('[data-edge]'),n=document.querySelector('[data-node]');window.originalEdge=e;window.originalNode=n;return {state,path:e.getAttribute('d'),nodes:cartography.graph().nodes.length,edges:cartography.graph().edges.length}}""")
        second=page.evaluate("""()=>{const state=cartography.seekCinema(3.25),e=document.querySelector('[data-edge]');return {state,path:e.getAttribute('d'),retained:e===originalEdge&&document.querySelector('[data-node]')===originalNode}}""")
        assert second["retained"] and first["path"]!=second["path"],second
        assert page.evaluate("""()=>[...document.querySelectorAll('[data-flow-edge]')].every(e=>{const i=Number(e.dataset.sourceIndex),j=Number(e.dataset.targetIndex),b=[...document.querySelectorAll('[data-edge]')].find(p=>p.dataset.source+'->'+p.dataset.target===e.dataset.flowEdge);if(!b||b.getAttribute('d')!==e.getAttribute('d'))return false;const g=document.getElementById(e.getAttribute('stroke').slice(5,-1)),p=e.getPointAtLength(0);return g&&Math.abs(Number(g.getAttribute('x1'))-p.x)<.001&&Math.abs(Number(g.getAttribute('y1'))-p.y)<.001})""")
        page.screenshot(path=str(o/"cinema.png"),animations="disabled")
        a0=page.evaluate("()=>{const state=cartography.seekCinema(1.25);return [state,document.querySelector('#atlas').innerHTML]}")
        page.evaluate("()=>cartography.seekCinema(7.5)")
        a1=page.evaluate("()=>{const state=cartography.seekCinema(1.25);return [state,document.querySelector('#atlas').innerHTML]}")
        assert a0==a1,"Non-deterministic frame seek"
        # Measure actual callback intervals and synchronous work separately.
        timings=page.evaluate("""()=>new Promise(resolve=>{const intervals=[],work=[];let start,last;const tick=now=>{if(start===undefined){start=last=now} else {intervals.push(now-last);last=now}const t=performance.now();cartography.seekCinema((now-start)/1000);work.push(performance.now()-t);if(now-start<10000)requestAnimationFrame(tick);else resolve({intervals,work})};requestAnimationFrame(tick)})""")
        def stats(x):
            y=sorted(x);return {"samples":len(y),"median":statistics.median(y),"p95":y[math.ceil(.95*len(y))-1],"p99":y[math.ceil(.99*len(y))-1]}
        interval=stats(timings["intervals"]);work=stats(timings["work"]);late=sum(x>25 for x in timings["intervals"])/len(timings["intervals"])
        result={"scope":"headless CPU SVG; not actual accelerated display certification","retained_camera":True,"same_renderer":True,"deterministic_seek":True,"nodes":first["nodes"],"edges":first["edges"],"rAF_interval_ms":interval,"CPU_work_ms":work,"late_fraction":late,"raw":timings,"target_met_on_this_configuration":interval["median"]<=17.5 and interval["p95"]<=25 and late<=.05,"browser_errors":errors}
        (o/"motion.json").write_text(json.dumps(result,indent=2))
        page.keyboard.press("Escape");assert not page.evaluate("()=>document.documentElement.classList.contains('cinema')")
        assert not errors,errors;browser.close()
    print(json.dumps({k:v for k,v in result.items() if k!="raw"},indent=2))
if __name__=="__main__":main()
