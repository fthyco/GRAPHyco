"""Compare same-frame semantic parity and raster costs without training.
Software WebGL2 is explicit; no physical GPU or display claim."""
import argparse,json,math,statistics,io,base64
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

def stats(x):
    y=sorted(x)
    return {"samples":len(y),"median":statistics.median(y),"p95":y[math.ceil(.95*len(y))-1],"p99":y[math.ceil(.99*len(y))-1]}

def timing(page,backend,seconds=10):
    raw=page.evaluate("""({backend,seconds})=>new Promise(resolve=>{
      const intervals=[],work=[];let start,last;
      function tick(now){if(start===undefined){start=last=now}else{intervals.push(now-last);last=now}
        const t=performance.now();if(backend!=='idle')cartography.seekCinema((now-start)/1000);
        work.push(performance.now()-t);
        if(now-start<seconds*1000)requestAnimationFrame(tick);else resolve({intervals,work})
      }requestAnimationFrame(tick)
    })""",{"backend":backend,"seconds":seconds})
    a=stats(raw["intervals"]);b=stats(raw["work"]);late=sum(x>25 for x in raw["intervals"])/len(raw["intervals"])
    return {"interval_ms":a,"work_ms":b,"late_fraction":late,"target_met":a["median"]<=17.5 and a["p95"]<=25 and late<=.05,"raw":raw}

def capture(page,backend,expected):
    # The presentation viewport is fixed; do not use element screenshot's
    # actionability/stability wait (it requires two compositor frames).
    # Assert the selected surface is actually displayed before capturing.
    geometry=page.evaluate("""selector=>{const e=document.querySelector(selector),r=e.getBoundingClientRect(),style=getComputedStyle(e);return {surface:cartography.cinemaSurface(),visible:!e.hidden&&style.display!=='none'&&style.visibility!=='hidden',x:r.x,y:r.y,width:r.width,height:r.height}}""",expected)
    assert geometry=={"surface":expected,"visible":True,"x":0,"y":0,"width":1920,"height":1080},(backend,geometry)
    if backend=="svg":
        # Full viewport capture preserves the real composited SVG and avoids
        # scroll-into-view and element stability prerequisites.
        return page.screenshot(animations="disabled",timeout=120000)
    # Read the actual backing buffer after rendering. This is explicitly a
    # raster determinism check, not evidence of display/compositor performance.
    data=page.evaluate("""selector=>{const c=document.querySelector(selector);if(selector==='#cinema-webgl'){const gl=c.getContext('webgl2');if(gl.isContextLost())throw Error('WebGL lost before readback');gl.finish();if(gl.getError()!==0)throw Error('WebGL error before readback')}return c.toDataURL('image/png')}""",expected)
    assert data.startswith("data:image/png;base64,"),(backend,"invalid backing buffer")
    return base64.b64decode(data.split(",",1)[1],validate=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("html",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    o=a.output.resolve();o.mkdir(parents=True,exist_ok=True)
    result={"scope":"Headless Chromium, explicitly requested ANGLE SwiftShader software WebGL2; not physical GPU certification","dimensions":[1920,1080],"backends":{}}
    def checkpoint(stage,**extra):
        result["last_stage"]=stage
        result.update(extra)
        (o/"raster-partial.json").write_text(json.dumps(result,indent=2))
        print("Raster diagnostic:",stage,flush=True)
    checkpoint("initializing")
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--no-sandbox","--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1920,"height":1080},device_scale_factor=1,reduced_motion="reduce")
        errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto(a.html.resolve().as_uri());page.wait_for_selector("[data-node]")
        page.select_option("#theme","dark");page.select_option("#flow-mode","forward")
        page.evaluate("()=>cartography.setCinema(true)")
        result["idle"]=timing(page,"idle")
        checkpoint("idle complete")
        for backend in ("svg","canvas","webgl"):
            checkpoint(backend+" selecting")
            page.evaluate("b=>cartography.setCinemaBackend(b)",backend)
            expected={"svg":"#atlas","canvas":"#cinema-canvas","webgl":"#cinema-webgl"}[backend]
            assert page.evaluate("()=>cartography.cinemaSurface()")==expected,(backend,"unexpected fallback")
            if backend=="webgl":
                info=page.evaluate("""()=>{const gl=document.querySelector('#cinema-webgl').getContext('webgl2'),d=gl.getExtension('WEBGL_debug_renderer_info');return {version:gl.getParameter(gl.VERSION),vendor:gl.getParameter(gl.VENDOR),renderer:gl.getParameter(gl.RENDERER),unmasked:d?gl.getParameter(d.UNMASKED_RENDERER_WEBGL):null,error:gl.getError()}}""")
                assert info["error"]==0,info
                result["webgl_context"]=info
                stats0=page.evaluate("()=>cinemaGL.diagnostics()")
                assert stats0["backend"]=="instanced-shader" and stats0["curve_vertices"]==70,stats0
                expected_counts=page.evaluate("""()=>{const e=cartography.cinemaEvidence();return {edges:e.edges.length+e.edges.filter(x=>x.width!==null).length,nodes:e.nodes.length}}""")
                assert stats0["edge_instances"]==expected_counts["edges"] and stats0["node_instances"]==expected_counts["nodes"],(stats0,expected_counts)
                assert stats0["uploaded_bytes"]==64*(expected_counts["edges"]+expected_counts["nodes"]),stats0
                result["webgl_submission"]=stats0
                checkpoint("instanced submission verified")
            page.evaluate("()=>cartography.seekCinema(3.25)")
            checkpoint(backend+" first raster capture")
            image=capture(page,backend,expected)
            pixels=Image.open(io.BytesIO(image)).convert("RGB")
            assert pixels.size==(1920,1080) and max(hi-lo for lo,hi in pixels.getextrema())>20,(backend,"blank or invalid raster")
            (o/f"{backend}.png").write_bytes(image)
            page.evaluate("()=>cartography.seekCinema(8.75)")
            page.evaluate("()=>cartography.seekCinema(3.25)")
            checkpoint(backend+" repeated raster capture")
            repeated=capture(page,backend,expected)
            assert Image.open(io.BytesIO(image)).convert("RGB").tobytes()==Image.open(io.BytesIO(repeated)).convert("RGB").tobytes(),(backend,"non-deterministic raster")
            checkpoint(backend+" raster determinism passed; timing")
            result["backends"][backend]=timing(page,backend)
            assert page.evaluate("()=>cartography.cinemaSurface()")==expected,(backend,"fallback during benchmark")
            checkpoint(backend+" timing complete")
        # Canvas and WebGL share a scene snapshot; compare geometry and raw
        # attributes at exact times, independently of raster approximation.
        cases=[]
        for t in (0,1.25,3.25,7.5,12.5):
            snapshots=[]
            for backend in ("canvas","webgl"):
                page.evaluate("b=>cartography.setCinemaBackend(b)",backend)
                snapshots.append(page.evaluate("t=>{const state=cartography.seekCinema(t);return {state,evidence:cartography.cinemaEvidence()}}",t))
            assert snapshots[0]==snapshots[1],(t,"semantic mismatch")
            e=snapshots[0]["evidence"]
            cases.append({"time":t,"nodes":len(e["nodes"]),"edges":len(e["edges"])})
        result["semantic_parity_cases"]=cases
        checkpoint("semantic parity passed")
        # An actual lost GPU context must restore the inspectable SVG surface.
        lost=page.evaluate("""()=>{const gl=document.querySelector('#cinema-webgl').getContext('webgl2'),x=gl.getExtension('WEBGL_lose_context');if(!x)return false;x.loseContext();return true}""")
        if lost:
            page.wait_for_function("()=>cartography.cinemaSurface()==='#atlas'")
            result["context_loss_fallback"]="pass"
        else:
            result["context_loss_fallback"]="extension unavailable; not tested"
        page.keyboard.press("Escape")
        assert not page.evaluate("()=>document.documentElement.classList.contains('cinema')")
        result["browser_errors"]=errors
        checkpoint("context loss and browser errors checked")
        assert not errors,errors
        browser.close()
    result["capture_contract"]={"svg":"full viewport compositor screenshot","canvas":"backing buffer PNG","webgl":"completed backing buffer PNG","frame_clock":"rAF separately measured without synchronous readback"}
    checkpoint("complete")
    (o/"raster.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({"scope":result["scope"],"idle":{k:v for k,v in result["idle"].items() if k!="raw"},"backends":{b:{k:v for k,v in r.items() if k!="raw"} for b,r in result["backends"].items()},"webgl_context":result["webgl_context"],"semantic_parity_cases":cases,"context_loss_fallback":result["context_loss_fallback"]},indent=2))
if __name__=="__main__":main()
