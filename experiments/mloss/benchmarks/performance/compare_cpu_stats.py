"""Paired same-runner CPU reduction benchmark; optional backend, unchanged default."""
import json
import statistics
import sys
import time
from pathlib import Path
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"benchmarks"))
from model_families import fixture
from graphyco.bridge.grad_bridge import LiveTrainingMonitor

def trial(family,mode,backend):
    model,x,y=fixture(family)
    opt=torch.optim.SGD(model.parameters(),lr=.001)
    m=LiveTrainingMonitor(model,mode=mode,stats_backend=backend,max_history_steps=8,strict_trace=(mode=="trace"))
    durations=[]
    try:
        for step in range(28):
            start=time.perf_counter()
            with m.observe(step):
                opt.zero_grad(set_to_none=True)
                loss=nn.functional.cross_entropy(model(x),y)
                loss.backward()
                opt.step()
            if step>=8:
                durations.append((time.perf_counter()-start)*1000)
        assert m.get_latest_state() is not None
        return {"median_ms":statistics.median(durations),"raw_ms":durations,"loss":float(loss.detach())}, model.state_dict(), m.get_latest_state().to_dict()
    finally:
        m.close()

def equivalent(a,b,path=""):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:
            equivalent(a[k],b[k],path+"/"+k)
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):
            equivalent(x,y,path+"/"+str(i))
    elif isinstance(a,float):
        import math
        assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9) or (math.isnan(a) and math.isnan(b)),(path,a,b)
    else:
        assert a==b,(path,a,b)

def main():
    torch.set_num_threads(1)
    result={"torch":torch.__version__,"cases":{},"failures":[]}
    for family in ("mlp","residual_cnn","attention"):
        for mode in ("module","trace"):
            key=family+"_"+mode
            runs={"cpu":[],"cpu_numpy":[]}
            try:
                for repeat in range(5):
                    paired={}
                    for backend in (("cpu","cpu_numpy") if repeat%2==0 else ("cpu_numpy","cpu")):
                        paired[backend]=trial(family,mode,backend)
                        runs[backend].append(paired[backend][0])
                    a,b=paired["cpu"],paired["cpu_numpy"]
                    assert a[0]["loss"]==b[0]["loss"]
                    for k in a[1]:
                        torch.testing.assert_close(a[1][k],b[1][k],rtol=0,atol=0)
                    equivalent(a[2],b[2])
                med={k:statistics.median(x["median_ms"] for x in v) for k,v in runs.items()}
                result["cases"][key]={"medians_ms":med,"speedup":med["cpu"]/med["cpu_numpy"],"parity":True,"runs":runs}
            except Exception as exc:
                result["failures"].append({"case":key,"error":repr(exc),"partial_runs":runs})
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"cases":{k:{x:v[x] for x in ("medians_ms","speedup","parity")} for k,v in result["cases"].items()},"failures":[{k:v for k,v in r.items() if k!="partial_runs"} for r in result["failures"]]},indent=2))
    if result["failures"]:
        raise SystemExit(1)
if __name__=="__main__":
    main()
