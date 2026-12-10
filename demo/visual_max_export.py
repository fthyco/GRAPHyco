"""Render deterministic frames from the actual GRAPHyco browser renderer."""
import argparse,hashlib,json,subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright
def main():
    p=argparse.ArgumentParser();p.add_argument("html",type=Path);p.add_argument("output",type=Path);p.add_argument("--smoke",action="store_true");p.add_argument("--backend",choices=["svg","canvas"],default="svg");a=p.parse_args()
    o=a.output.resolve();o.mkdir(parents=True,exist_ok=True);fps=60;duration=2 if a.smoke else 16;count=fps*duration
    video=o/"GRAPHyco-Neural-Art.mp4"
    encoder=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","image2pipe","-vcodec","png","-framerate",str(fps),"-i","pipe:0","-an","-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(video)],stdin=subprocess.PIPE)
    states=[];checks=[]
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(args=["--no-sandbox"]);page=browser.new_page(viewport={"width":1920,"height":1080},device_scale_factor=1,reduced_motion="reduce")
            errors=[];page.on("pageerror",lambda e:errors.append(str(e)));page.goto(a.html.resolve().as_uri());page.wait_for_selector("[data-node]")
            page.select_option("#theme","dark");page.select_option("#flow-mode","forward");page.evaluate("()=>cartography.setCinema(true)")
            page.evaluate("b=>cartography.setCinemaBackend(b)",a.backend)
            surface="#cinema-canvas" if a.backend=="canvas" else "#atlas"
            assert page.locator(".bar").is_hidden() and page.locator("#flow-status").is_hidden() and page.locator("#panel").is_hidden()
            for i in range(count):
                # Same seek, scene, measured data, and projection as interactive mode.
                # Smoke traverses the whole 16-second presentation in two seconds.
                t=i/fps*(16/duration)
                state=page.evaluate("t=>cartography.seekCinema(t,16)",t);states.append(state)
                assert page.evaluate("()=>cartography.cinemaSurface()")==surface,"Backend fallback during export"
                png=page.locator(surface).screenshot(animations="disabled")
                if i in (0,count//2,count-1):
                    (o/f"frame-{i:04d}.png").write_bytes(png)
                    repeat=page.locator(surface).screenshot(animations="disabled")
                    assert png==repeat,"Deterministic scene raster mismatch"
                    checks.append({"frame":i,"sha256":hashlib.sha256(png).hexdigest()})
                encoder.stdin.write(png)
            assert not errors,errors;browser.close()
    finally:
        encoder.stdin.close()
        assert encoder.wait()==0,"Video encoder failed"
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames","-show_streams","-of","json",str(video)]))["streams"][0]
    assert (probe["width"],probe["height"],int(probe["nb_read_frames"]),probe["r_frame_rate"])==(1920,1080,count,"60/1"),probe
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-i",str(video),"-vf","fps=15,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse","-loop","0",str(o/"preview.gif")],check=True)
    (o/"presentation.json").write_text(json.dumps({"scope":"smoke export" if a.smoke else "canonical export","renderer":"same interactive "+a.backend+" scene","frames":count,"fps":fps,"dimensions":[1920,1080],"presentation_time_not_execution_time":True,"frame_checks":checks,"states":states,"sha256":hashlib.sha256(video.read_bytes()).hexdigest()},indent=2))
if __name__=="__main__":main()
