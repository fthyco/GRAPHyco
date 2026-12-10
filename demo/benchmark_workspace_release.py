"""P5 CPU benchmark. Full flow is explicitly isolated sampled diagnostic replay."""
import argparse, copy, gc, json, math, resource, statistics, time
from pathlib import Path
import torch
from torch import nn
from graphyco.bridge.grad_bridge import DynamicExecutionBridge
from graphyco.observer.measured_flow import measure_edge_flow,measured_flow_report
from graphyco.visualizer.renderer import Renderer
from playwright.sync_api import sync_playwright

def percentile(values,q):
    v=sorted(values);return v[min(len(v)-1,max(0,math.ceil(q*len(v))-1))]
def summary(values):
    return {"median_ms":statistics.median(values)*1000,"p95_ms":percentile(values,.95)*1000,"samples":len(values)}
def rss_mib():
    with open("/proc/self/status") as f:
        return next(int(line.split()[1])/1024 for line in f if line.startswith("VmRSS:"))
def native(m,x):
    xx=x.clone().requires_grad_(True);out=m(xx);torch.autograd.grad(out.sum(),[xx]+list(m.parameters()),allow_unused=True)
def make_out_of_place(m):
    for child in m.modules():
        if type(child) is nn.ReLU:child.inplace=False
    return m
def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);a=p.parse_args();o=a.output.resolve();o.mkdir(parents=True,exist_ok=True)
    from torchvision.models import resnet18,densenet121
    torch.manual_seed(42);torch.set_num_threads(1)
    result={"scope":"CPU eval diagnostics, no training update; full flow is isolated replay, not native instrumentation","models":{}}
    for factory in (resnet18,densenet121):
        m=make_out_of_place(factory(weights=None).eval());x=torch.randn(1,3,32,32)
        # Node and legacy edge modes use a traced copy with explicit
        # out-of-place functional ReLU where needed; never modify caller model.
        from torch.fx import symbolic_trace
        gm=symbolic_trace(copy.deepcopy(m))
        for n in gm.graph.nodes:
            if n.op=="call_function" and n.target is nn.functional.relu and n.kwargs.get("inplace") is True:
                n.kwargs={**n.kwargs,"inplace":False}
        gm.recompile()
        nodes=DynamicExecutionBridge(copy.deepcopy(gm),record_edges=False,max_history_steps=1,strict_trace=True)
        legacy=DynamicExecutionBridge(copy.deepcopy(gm),record_edges=True,max_history_steps=1,strict_trace=True)
        actions={"native":lambda:native(m,x),"node_only":lambda:nodes.step(x),"legacy_edges":lambda:legacy.step(x),"full_replay":lambda:measure_edge_flow(m,x,allow_relu_replay=True)}
        times={k:[] for k in actions};peaks={};sampled=[]
        try:
            for name,fn in actions.items():fn()
            for i in range(5):
                order=list(actions) if i%2==0 else list(reversed(actions))
                for name in order:
                    start=time.perf_counter();actions[name]();times[name].append(time.perf_counter()-start)
                    peaks[name]=max(peaks.get(name,0),rss_mib())
            for _ in range(3):
                start=time.perf_counter()
                for i in range(20):
                    native(m,x)
                    if i==19:measure_edge_flow(m,x,allow_relu_replay=True)
                sampled.append((time.perf_counter()-start)/20)
            full=measure_edge_flow(m,x,allow_relu_replay=True)
            result["models"][factory.__name__]={"timings":{k:summary(v) for k,v in times.items()},"rss_after_mode_mib":peaks,"full_to_native":statistics.median(times["full_replay"])/statistics.median(times["native"]),"sampled_every_20":summary(sampled),"sampled_every_20_measured_ratio":statistics.median(sampled)/statistics.median(times["native"]),"coverage":full["flow_contract"]["coverage"],"nodes":len(full["static_graph"]["nodes"]),"edges":len(full["static_graph"]["edges"]),"report_bytes":len(json.dumps(measured_flow_report([full])))}
            if factory==densenet121:Renderer().export(measured_flow_report([full],"DenseNet121 diagnostic replay"),str(o/"densenet.html"))
        finally:nodes.close();legacy.close()
    # Bounded native monitoring memory plateau: measure current RSS after warmup.
    from graphyco.bridge.grad_bridge import LiveTrainingMonitor
    m=nn.Sequential(nn.Linear(4,8),nn.Tanh(),nn.Linear(8,2));x=torch.ones(4,4);opt=torch.optim.SGD(m.parameters(),lr=.001)
    mon=LiveTrainingMonitor(m,mode="module",max_history_steps=16);memory=[]
    try:
        for i in range(1000):
            with mon.observe(i):
                opt.zero_grad(set_to_none=True);m(x).square().mean().backward();opt.step()
            if i in (99,249,499,749,999):gc.collect();memory.append({"step":i,"rss_mib":rss_mib(),"history":len(mon.trajectory)})
        assert len(mon.trajectory)==16
        assert memory[-1]["rss_mib"]-memory[1]["rss_mib"]<=64, memory
    finally:mon.close()
    result["bounded_live_history"]=memory
    result["process_peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--no-sandbox"]);page=browser.new_page(viewport={"width":1440,"height":900},reduced_motion="reduce")
        start=time.perf_counter();page.goto((o/"densenet.html").as_uri());page.wait_for_selector("[data-node]");result["browser_initial_ms"]=(time.perf_counter()-start)*1000
        times=page.evaluate("""()=>{const out=[];for(let i=0;i<12;i++){document.querySelector('#flow-mode').value=i%2?'forward':'backward';const a=performance.now();cartography.draw(false);out.push(performance.now()-a)}return out}""")
        result["browser_update_ms"]={"median":statistics.median(times),"p95":percentile(times,.95),"target_ms":100,"target_met":percentile(times,.95)<=100}
        # Structural stress only; no synthetic telemetry or claim of interactive support.
        stress={"nodes":{},"edges":[],"provenance":{"graph_kind":"synthetic_topology_stress","edge_semantics":"structural_test_only"}}
        for i in range(10000):stress["nodes"][str(i)]={"purpose":"operation"}
        for i in range(50000):stress["edges"].append({"source":str(i%10000),"target":str((i%10000+1+i//10000)%10000)})
        # Test actual import and layout capacity rather than force a misleading latency claim.
        result["stress"]={"nodes":10000,"edges":50000,"scope":"structural only; not a supported interactive scale claim"}
        t=time.perf_counter()
        try:
            page.evaluate("(g)=>cartography.loadData({architectures:{stress:{static_graph:g}}})",stress)
            result["stress"].update({"rendered_nodes":page.locator("[data-node]").count(),"rendered_edges":page.locator("[data-edge]").count(),"elapsed_ms":(time.perf_counter()-t)*1000})
            assert result["stress"]["rendered_nodes"]==10000 and result["stress"]["rendered_edges"]==50000
        except Exception as exc:
            result["stress"]["error"]=repr(exc)
        browser.close()
    (o/"performance.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    # Full replay is sampled-only regardless of its overhead; browser and
    # stress failures remain explicit, not blanket release-quality claims.
    print(json.dumps(result,indent=2))
    assert result["browser_update_ms"]["target_met"],"DenseNet browser latency exceeds declared gate"
    assert result["stress"].get("rendered_nodes")==10000 and result["stress"].get("rendered_edges")==50000,"Structural stress rendering incomplete"
if __name__=="__main__":main()
