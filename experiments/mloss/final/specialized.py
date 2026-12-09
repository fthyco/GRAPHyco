"""Separate capability probes for non-equivalent specialized tools."""
import copy
import json
import sys
from pathlib import Path
import torch
from torch import nn

def comgra_probe(root):
    from comgra.recorder import ComgraRecorder
    from comgra.objects import DecisionMakerForRecordingsFrequencyPerType
    torch.manual_seed(42)
    model=nn.Sequential(nn.Linear(4,8),nn.Tanh(),nn.Linear(8,2))
    plain=copy.deepcopy(model)
    x=torch.randn(4,4); y=torch.randn(4,2)
    expected=plain(x); nn.functional.mse_loss(expected,y).backward()
    rec=ComgraRecorder(comgra_root_path=root,group="mloss",trial_id="probe",
        decision_maker_for_recordings=DecisionMakerForRecordingsFrequencyPerType(min_training_steps_difference=1),
        prefixes_for_grouping_module_parameters_visually=[],
        prefixes_for_grouping_module_parameters_in_nodes=[],
        max_num_batch_size_to_record=4,comgra_is_active=True,
        calculate_svd_and_other_expensive_operations_of_parameters=False)
    rec.track_module("root_module",model)
    rec.start_batch(0,4,type_of_execution="training",record_all_tensors_per_batch_index_by_default=True,override__recording_is_active=True)
    rec.start_iteration()
    rec.register_tensor("input",x,is_input=True)
    hidden=model[1](model[0](x))
    rec.register_tensor("hidden",hidden)
    output=model[2](hidden)
    rec.register_tensor("output",output)
    rec.register_tensor("target",y,is_target=True)
    loss=nn.functional.mse_loss(output,y)
    rec.register_tensor("loss",loss,is_loss=True)
    loss.backward()
    rec.record_current_gradients("gradients")
    rec.finish_iteration()
    rec.finish_batch()
    rec.finalize()
    torch.testing.assert_close(output,expected)
    for a,b in zip(model.parameters(),plain.parameters()):
        torch.testing.assert_close(a.grad,b.grad)
    artifacts=[str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]
    assert artifacts
    return {"status":"executed","output_and_gradient_parity":True,"recorded_files":artifacts,"scope":"recording workflow smoke, not matched telemetry values"}

def ddp_probe(root):
    import deep_data_profiler as ddp
    from torchvision.models import resnet18
    torch.manual_seed(42)
    model=resnet18(weights=None).eval()
    x=torch.randn(1,3,64,64)
    with torch.no_grad():expected=model(x)
    profiler=ddp.ChannelProfiler(model)
    with torch.no_grad():actual,activations=profiler.model.forward(x)
    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
    profile=profiler.create_profile(x,threshold=.1,layers_to_profile=[1])
    counts=profile.neuron_counts
    assert counts
    return {"status":"executed","output_parity":True,"activation_keys":[str(k) for k in activations],"profile_counts":{str(k):int(v.nnz) for k,v in counts.items()},"scope":"single-image channel profiling; not equivalent to graph structural scores"}

def main():
    torch.set_num_threads(1)
    name,output=sys.argv[1:3]
    root=Path(output).parent/"recordings"
    root.mkdir(parents=True,exist_ok=True)
    try:result={"tool":name,**({"comgra":comgra_probe,"ddp":ddp_probe}[name](root))}
    except Exception as e:
        import traceback
        result={"tool":name,"status":"blocked","error":repr(e),"traceback":traceback.format_exc()}
    Path(output).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    if result["status"]!="executed":raise SystemExit(1)
if __name__=="__main__":main()
