"""Profile monitoring hotspots separately from uninstrumented wall time."""
import cProfile
import io
import json
import pstats
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/"benchmarks"))
from model_families import fixture
from graphyco.bridge.grad_bridge import LiveTrainingMonitor

def measure(family,mode,record_edges):
    model,x,y=fixture(family)
    optimizer=torch.optim.SGD(model.parameters(),lr=.001)
    monitor=None if mode=="plain" else LiveTrainingMonitor(model,mode=mode,record_edges=record_edges,max_history_steps=8,strict_trace=(mode=="trace"))
    def train(step):
        def core():
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(model(x),y)
            loss.backward()
            optimizer.step()
            return float(loss.detach())
        if monitor is None:
            return core()
        with monitor.observe(step):
            return core()
    try:
        for i in range(8):
            train(i)
        times=[]
        for i in range(8,28):
            start=time.perf_counter()
            train(i)
            times.append((time.perf_counter()-start)*1000)
        profiler=cProfile.Profile()
        profiler.enable()
        for i in range(28,48):
            loss=train(i)
        profiler.disable()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        stats=pstats.Stats(profiler)
        rows=[]
        for (file,line,name),(primitive,total,selftime,cumulative,_) in stats.stats.items():
            if "/graphyco/" in file.replace("\\","/"):
                rows.append({"file":file,"line":line,"function":name,"calls":total,
                             "self_seconds":selftime,"cumulative_seconds":cumulative})
        rows.sort(key=lambda r:r["cumulative_seconds"],reverse=True)
        return {"median_step_ms":statistics.median(times),"raw_step_ms":times,
                "profiled_steps":20,"profile_total_seconds":stats.total_tt,
                "loss":loss,"hotspots":rows[:25],
                "self_time_hotspots":sorted(rows,key=lambda r:r["self_seconds"],reverse=True)[:15]}
    finally:
        if monitor is not None:
            monitor.close()

def main():
    torch.set_num_threads(1)
    report={"torch":torch.__version__,"profiles":{},"scope":"CPU diagnostic profiling, not confirmatory speed comparison; profiled and unprofiled timings separate"}
    for family in ("mlp","residual_cnn","attention"):
        rows={}
        for label,mode,edges in (("plain","plain",False),("module","module",False),
                                 ("trace_no_edges","trace",False),("trace_edges","trace",True)):
            rows[label]=measure(family,mode,edges)
        for row in rows.values():
            row["relative_overhead"]=row["median_step_ms"]/rows["plain"]["median_step_ms"]
        report["profiles"][family]=rows
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:{m:{"median_step_ms":v["median_step_ms"],"overhead":v["relative_overhead"],
                             "hotspots":v["hotspots"][:8]} for m,v in rows.items()} for k,rows in report["profiles"].items()},indent=2))

if __name__=="__main__":
    main()
