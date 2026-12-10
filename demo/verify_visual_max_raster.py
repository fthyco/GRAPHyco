"""Compare same-frame semantic parity and raster costs without training.
Software WebGL2 is explicit; no physical GPU or display claim."""
import argparse,json,math,statistics,io,base64,platform,hashlib
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

def stats(x):
    y=sorted(x)
    return {"samples":len(y),"median":statistics.median(y),"p95":y[math.ceil(.95*len(y))-1],"p99":y[math.ceil(.99*len(y))-1]}

def timing(page,backend,seconds=10):
    raw=page.evaluate("""({backend,seconds})=>new Promise(resolve=>{
      const intervals=[],work=[],visibility=[];let start,last;
      function tick(now){if(start===undefined){start=last=now}else{intervals.push(now-last);last=now}
        visibility.push({state:document.visibilityState,focused:document.hasFocus()});const t=performance.now();if(backend!=='idle')cartography.seekCinema((now-start)/1000);
        work.push(performance.now()-t);
        if(now-start<seconds*1000)requestAnimationFrame(tick);else resolve({intervals,work,visibility})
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
    p=argparse.ArgumentParser()
    p.add_argument("html",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--hardware",action="store_true",help="Use browser-native graphics configuration; reject known software WebGL renderers")
    p.add_argument("--headed",action="store_true",help="Use a real desktop browser window (requires graphical session)")
    p.add_argument("--repeats",type=int,default=1,help="Independent ten-second timing intervals per backend")
    p.add_argument("--angle",choices=["auto","gl","vulkan"],default="auto",help="Native ANGLE backend; software fallback is rejected")
    a=p.parse_args()
    if a.angle!="auto" and not a.hardware:p.error("--angle requires --hardware")
    if a.repeats<1:p.error("--repeats must be positive")
    if a.headed and not a.hardware:p.error("--headed requires --hardware")
    o=a.output.resolve();o.mkdir(parents=True,exist_ok=True)
    result={"scope":"Browser-native graphics; renderer identity checked, not a physical display certification" if a.hardware else "Headless Chromium, explicitly requested ANGLE SwiftShader software WebGL2; not physical GPU certification","dimensions":[1920,1080],"backends":{},"host":{"platform":platform.platform(),"machine":platform.machine(),"processor":platform.processor(),"headed":a.headed,"hardware_requested":a.hardware},"report_sha256":hashlib.sha256(a.html.read_bytes()).hexdigest(),"repeats":a.repeats}
    def measure(page,backend):
        # Preserve every trial and the unchanged per-trial acceptance threshold.
        # Report the first trial under the historical key, and require every
        # repeat to pass for the repeated timing acceptance.
        trials=[timing(page,backend) for _ in range(a.repeats)]
        return {**trials[0],"trials":trials,"all_trials_target_met":all(t["target_met"] for t in trials)}
    def checkpoint(stage,**extra):
        result["last_stage"]=stage
        result.update(extra)
        (o/"raster-partial.json").write_text(json.dumps(result,indent=2))
        print("Raster diagnostic:",stage,flush=True)
    checkpoint("initializing")
    with sync_playwright() as pw:
        args=["--no-sandbox"] if not a.hardware else ["--enable-gpu"]
        if not a.hardware:args+=["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"]
        elif a.angle!="auto":args+=["--use-gl=angle","--use-angle="+a.angle]
        if a.hardware:
            args+=["--disable-background-timer-throttling","--disable-renderer-backgrounding","--disable-backgrounding-occluded-windows"]
        result["host"]["explicit_browser_args"]=args
        # Use the full Chromium browser (new headless), not the legacy
        # headless shell, for the native configuration only.
        browser=pw.chromium.launch(headless=not a.headed,args=args,**({"channel":"chromium"} if a.hardware else {}))
        result["host"]["browser_version"]=browser.version
        page=browser.new_page(viewport={"width":1920,"height":1080},device_scale_factor=1,reduced_motion="reduce")
        errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto(a.html.resolve().as_uri());page.wait_for_selector("[data-node]")
        if a.hardware:
            # Check the actual renderer before spending time on all trials.
            preflight=page.evaluate("""()=>{const c=document.createElement('canvas'),g=c.getContext('webgl2');if(!g)return {available:false};const d=g.getExtension('WEBGL_debug_renderer_info');return {available:true,unmasked:d?g.getParameter(d.UNMASKED_RENDERER_WEBGL):null,visibility:document.visibilityState,focused:document.hasFocus()}}""")
            checkpoint("native renderer preflight",native_preflight=preflight)
            print("Native renderer:",preflight,flush=True)
            name=preflight.get("unmasked") or ""
            assert preflight["available"] and name and not any(x in name.lower() for x in ("swiftshader","llvmpipe","softpipe","software","lavapipe","basic render","swrast")),("Native preflight failed",preflight)
        page.select_option("#theme","dark");page.select_option("#flow-mode","forward")
        page.evaluate("()=>cartography.setCinema(true)")
        result["idle"]=measure(page,"idle")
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
                checkpoint("WebGL renderer identity recorded")
                if a.hardware:
                    unmasked=info.get("unmasked") or ""
                    software=("swiftshader","llvmpipe","softpipe","software","lavapipe","basic render","swrast")
                    assert unmasked and not any(x in unmasked.lower() for x in software),("Nonsoftware WebGL renderer not established",info)
                    result["nonsoftware_renderer_identified"]=True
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
            result["backends"][backend]=measure(page,backend)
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
    result["performance_gate"]={"scope":"rAF callbacks, not a measurement of monitor scanout","idle_all_trials_pass":result["idle"]["all_trials_target_met"],"passing_backends":[name for name,r in result["backends"].items() if r["all_trials_target_met"]],"hardware_requested":a.hardware,"physical_display_certified":False}
    checkpoint("complete")
    (o/"raster.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({"scope":result["scope"],"idle":{k:v for k,v in result["idle"].items() if k!="raw"},"backends":{b:{k:v for k,v in r.items() if k!="raw"} for b,r in result["backends"].items()},"webgl_context":result["webgl_context"],"semantic_parity_cases":cases,"context_loss_fallback":result["context_loss_fallback"]},indent=2))
if __name__=="__main__":main()
