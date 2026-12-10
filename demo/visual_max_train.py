"""Frozen CIFAR-10 ResNet34 showcase. Smoke is explicitly not full acceptance."""
import argparse, hashlib, json, math, os, random
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from torchvision.datasets import CIFAR10
from torchvision.models import resnet34
from torchvision import transforms
from graphyco.bridge.grad_bridge import LiveTrainingMonitor
from graphyco.observer.measured_flow import measure_edge_flow,measured_flow_report
from graphyco.visualizer.renderer import Renderer,_json_safe

SEED=42
CHECKPOINTS=(0,1,5,10,25,50,100,200,352,704,1056,1760,3520,5280,7040,10560,14080,17600,21120,24640,28160,31680,33440,35200)
MEAN=(.4914,.4822,.4465)
STD=(.2470,.2435,.2616)

def model():
    m=resnet34(weights=None,num_classes=10)
    m.conv1=nn.Conv2d(3,64,3,1,1,bias=False)
    nn.init.kaiming_normal_(m.conv1.weight,mode="fan_out",nonlinearity="relu")
    m.maxpool=nn.Identity()
    return m

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def write(p,x):p.write_text(json.dumps(_json_safe(x),indent=2,allow_nan=False))

def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--data",type=Path,default=Path("cifar-cache"));p.add_argument("--smoke",action="store_true");p.add_argument("--device",choices=["cpu","cuda"],default="cpu");a=p.parse_args()
    o=a.output.resolve();o.mkdir(parents=True,exist_ok=True)
    if not a.smoke and a.device!="cuda":raise RuntimeError("Full frozen campaign requires an explicitly provisioned CUDA runner; smoke is not a substitute.")
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if a.device=="cuda":torch.backends.cudnn.benchmark=False
    device=torch.device(a.device)
    norm=transforms.Normalize(MEAN,STD)
    deterministic=transforms.Compose([transforms.ToTensor(),norm])
    augment=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.ToTensor(),norm])
    train_ds=CIFAR10(str(a.data),train=True,download=True,transform=augment)
    eval_ds=CIFAR10(str(a.data),train=True,download=False,transform=deterministic)
    rng=np.random.default_rng(SEED);labels=np.asarray(train_ds.targets);train_ids=[];val_ids=[];reserved=[];probe=[]
    for c in range(10):
        ids=rng.permutation(np.flatnonzero(labels==c)).tolist();train_ids+=ids[500:];count=13 if c<8 else 12
        reserved+=ids[:count];probe+=ids[:2];val_ids+=ids[count:500]
    assert len(train_ids)==45000 and len(val_ids)==4872 and len(reserved)==128 and len(probe)==20
    assert not set(train_ids)&(set(val_ids)|set(reserved))
    assert not set(val_ids)&set(reserved)
    write(o/"split.json",{"seed":SEED,"train":train_ids,"validation":val_ids,"reserved_probe":reserved,"fixed_measured_probe":probe,"normalization":{"mean":MEAN,"std":STD}})
    px=torch.stack([eval_ds[i][0] for i in probe]);py=torch.tensor([eval_ds.targets[i] for i in probe]);objective="cifar10-fixed-20-cross-entropy-"+hashlib.sha256(py.numpy().tobytes()).hexdigest()
    train_loader=DataLoader(Subset(train_ds,train_ids),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(SEED),num_workers=0)
    val_loader=DataLoader(Subset(eval_ds,val_ids),batch_size=128,shuffle=False,num_workers=0)
    assert len(train_loader)==352
    m=model().to(device);opt=torch.optim.SGD(m.parameters(),lr=.1,momentum=.9,weight_decay=5e-4)
    criterion=nn.CrossEntropyLoss();rows=[];native=[];metrics=[];saved=[];step=0;limit=2 if a.smoke else 35200;checkpoints=(0,2) if a.smoke else CHECKPOINTS
    def evaluate(loader):
        m.eval();n=correct=0;total=0.
        with torch.no_grad():
            for x,y in loader:
                x,y=x.to(device),y.to(device);z=m(x);total+=float(criterion(z,y))*len(y);correct+=int((z.argmax(1)==y).sum());n+=len(y)
        return {"n":n,"loss":total/n,"accuracy":correct/n}
    def capture():
        # Fresh CPU copy has no training hooks; fork CPU RNG so capture never changes training.
        with torch.random.fork_rng(devices=[]):
            probe_model=model().eval()
            probe_model.load_state_dict({k:v.detach().cpu() for k,v in m.state_dict().items()})
            row=measure_edge_flow(probe_model,px,lambda z:criterion(z,py),step=step,allow_relu_replay=True,comparison_id=objective)
        rows.append(row)
        print("Captured",step,"loss",row["loss"],flush=True)
        path=o/f"checkpoint-{step:05d}.pt"
        torch.save({"step":step,"model":m.state_dict(),"optimizer":opt.state_dict(),"torch_rng":torch.random.get_rng_state()},path)
        saved.append({"step":step,"file":path.name,"sha256":sha(path)})
        # incremental durable evidence
        write(o/"probe.json",measured_flow_report(rows,"ResNet34 CIFAR-10 fixed probe"))
        write(o/"checkpoints.json",saved)
    monitor=LiveTrainingMonitor(m,mode="module",record_edges=False,max_history_steps=24)
    try:
        capture()
        initial=evaluate(val_loader) if not a.smoke else None
        for epoch in range(100):
            m.train();total=correct=n=0
            for x,y in train_loader:
                step+=1
                lr=.1*step/1760 if step<=1760 else .05*(1+math.cos(math.pi*(step-1760)/(35200-1760)))
                for g in opt.param_groups:g["lr"]=lr
                x,y=x.to(device),y.to(device)
                observed=step in checkpoints
                with monitor.observe(step) if observed else nullcontext():
                    opt.zero_grad(set_to_none=True);z=m(x);loss=criterion(z,y)
                    if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
                    loss.backward();opt.step()
                total+=float(loss.detach())*len(y);correct+=int((z.detach().argmax(1)==y).sum());n+=len(y)
                if observed:
                    native.append({"step":step,"loss":float(loss.detach()),"accuracy":float((z.detach().argmax(1)==y).float().mean()),"timing":"pre-update activations and gradients; post-update checkpoint","module_observation":monitor.get_latest_state().to_dict()})
                    write(o/"native-training.json",{"scope":"native module observations, containment not tensor edge flow","steps":native})
                    capture()
                if step>=limit:break
            if not a.smoke:
                metrics.append({"epoch":epoch+1,"step":step,"train":{"loss":total/n,"accuracy":correct/n,"n":n},"validation":evaluate(val_loader)})
                write(o/"metrics.json",metrics)
            if step>=limit:break
    finally:monitor.close()
    report=measured_flow_report(rows,"ResNet34 CIFAR-10 fixed probe")
    Renderer().export(report,str(o/"workspace.html"))
    assert tuple(r["step"] for r in rows)==checkpoints
    assert len({r["flow_contract"]["input_sha256"] for r in rows})==1
    regional=[]
    for row in rows:
        record={"step":row["step"],"coverage":row["flow_contract"]["coverage"],"loss":row["loss"],"channels":{}}
        for mode in ("forward","backward","contribution"):
            values=[v[mode+"_rms"] for v in row["edge_flow"].values() if v[mode+"_rms"] is not None]
            assert values and all(math.isfinite(v) for v in values)
            record["channels"][mode]={"count":len(values),"min":min(values),"median":float(np.median(values)),"max":max(values),"q10":float(np.quantile(values,.1)),"q90":float(np.quantile(values,.9))}
        regional.append(record)
    write(o/"probe-distributions.json",regional)
    result={"scope":"smoke only; not full learning acceptance" if a.smoke else "frozen full showcase","device":str(device),"steps":step,"probe_steps":list(checkpoints),"fixed_probe_size":20,"reserved_probe_size":128,"initial_validation":initial,"epoch_metrics":metrics,"test":None,"full_gate_passed":False}
    if not a.smoke:
        test_ds=CIFAR10(str(a.data),train=False,download=True,transform=deterministic)
        result["test"]=evaluate(DataLoader(test_ds,batch_size=128,shuffle=False,num_workers=0))
        final=metrics[-1]["validation"]["accuracy"];result["full_gate_passed"]=final>=.75 and final-initial["accuracy"]>=.40
    write(o/"training.json",result)
    if not a.smoke:assert result["full_gate_passed"],result
if __name__=="__main__":main()
