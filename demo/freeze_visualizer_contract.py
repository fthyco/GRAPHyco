"""Deterministic compatibility capture from an installed baseline or candidate."""
import inspect, json, sys
from pathlib import Path
import torch
from torch import nn
import graphyco as g
from graphyco.observer.analysis_policy import AnalysisPolicy, NodeIdentity, NodeIdentityRegistry
from graphyco.observer.grad_observer import compute_tensor_stats, DynamicNodeRecord
from graphyco.observer.grad_eval import evaluate_dynamic_flow
from graphyco.core.metric_contracts import QUERY_METRIC_DEFINITIONS, REFERENCE_METRIC_DEFINITIONS
from graphyco.visualizer.renderer import Renderer, _json_safe
from graphyco.visualizer.query import QueryEngine, extract_benchmark_json
from graphyco.visualizer import visualize_inline

class Fan(nn.Module):
    def forward(self,x):
        return x*2+x*3

def signatures():
    out={}
    for name in g.__all__:
        if name in ('VisualizerDesktopApp','SCALE'): continue
        x=getattr(g,name)
        try:out[name]=str(inspect.signature(x))
        except (TypeError,ValueError):out[name]='present'
    for cls in (g.QueryEngine,g.DynamicExecutionBridge,g.LiveTrainingMonitor,g.LiveTrainingDiagnostics,Renderer):
        for name in sorted(dir(cls)):
            if name.startswith('_'):continue
            x=getattr(cls,name)
            if callable(x):
                try:out[cls.__name__+'.'+name]=str(inspect.signature(x))
                except (TypeError,ValueError):pass
    out['visualize_inline']=str(inspect.signature(visualize_inline))
    return out

def capture():
    torch.manual_seed(42);torch.set_num_threads(1)
    fx=g.trace_to_graph(Fan());model=nn.Sequential(nn.Linear(2,3),nn.ReLU(),nn.Linear(3,1));x=torch.tensor([[1.,-2.],[2.,3.]])
    reports={};queries={}
    for mode in ('trace','module'):
        torch.manual_seed(42)
        bridge=g.DynamicExecutionBridge(model,mode=mode)
        try:report=extract_benchmark_json(bridge,inputs=x,steps=3,arch_name=mode)
        finally:bridge.close()
        reports[mode]=report;q=QueryEngine(report)
        nid=next(iter(report['architectures'][mode]['nodes']))
        queries[mode]={'summary':q.get_summary(),'nodes':q.get_nodes(),'neighbors':q.get_neighbors(nid),'siblings':q.get_siblings(nid),'telemetry':q.get_node_telemetry(nid,step=2),'bottlenecks':q.get_bottlenecks(),'attenuation':q.get_attenuation(),'anomalies':q.get_anomalies(),'ablation':q.get_ablation(),'architectures':q.list_architectures()}
    zero=compute_tensor_stats(torch.zeros(2));one=compute_tensor_stats(torch.ones(2));ids=list(fx.nodes);records={ids[0]:DynamicNodeRecord(ids[0],'placeholder',activation=one,activation_gradient=zero),ids[1]:DynamicNodeRecord(ids[1],'call_function',activation=one)}
    registry=NodeIdentityRegistry(max_events=8);registry.register(NodeIdentity(ids[0],'fixture',0,execution='executed'));registry.register(NodeIdentity(ids[1],'fixture',1,execution='not_executed'))
    first=evaluate_dynamic_flow(fx,records,analysis_policy=AnalysisPolicy(gradient_policy='observed_only'),identity_registry=registry,trajectory=[records,records]);registry.transition(ids[1],lifecycle='retired');registry.register(NodeIdentity('new_identity','fixture',1));second=evaluate_dynamic_flow(fx,records,analysis_policy=AnalysisPolicy(gradient_policy='observed_only'),identity_registry=registry,trajectory=[records,records])
    legacy=evaluate_dynamic_flow(fx,records,analysis_policy=AnalysisPolicy(),trajectory=[records,records])
    bridge=g.DynamicExecutionBridge(Fan());state=bridge.step(torch.tensor([1.]));bridge.close()
    edges=state.edge_records;source=next(iter(fx.nodes));outgoing=sorted(v.rms for (a,b),v in edges.items() if a==source)
    assert outgoing==[2.,3.],outgoing
    assert state.node_records[source].activation_gradient.rms==5.
    mon=g.LiveTrainingMonitor(model,mode='module',max_history_steps=2)
    try:
        for t in (3,9,21):
            with mon.observe(t):model.zero_grad(set_to_none=True);model(x).sum().backward()
        live=extract_benchmark_json(mon,arch_name='live');assert [r['step'] for r in live['step_trajectories']['live']]==[9,21]
    finally:mon.close()
    static={'architectures':{'static':{'static_graph':fx.to_dict(),'static_evaluation':g.evaluate(fx)}},'step_trajectories':{},'ablation_validation':{}}
    h=Renderer().assemble({'architectures':{'</script><script>bad</script>':{}},'bad':float('nan')});assert '</script><script>bad</script>' not in h
    return _json_safe({'api':signatures(),'metric_definitions':QUERY_METRIC_DEFINITIONS,'reference_definitions':REFERENCE_METRIC_DEFINITIONS,'default_policy':AnalysisPolicy().to_dict(),'reports':reports,'queries':queries,'static':static,'legacy':legacy,'observed_first':first,'observed_second':second,'identity_history':registry.history(),'live':live,'analytic':{'branch_rms':outgoing,'source_gradient':5.}})

def compare(old,new,path=''):
    if isinstance(old,dict):
        assert isinstance(new,dict),path
        for k,v in old.items():assert k in new,(path,k);compare(v,new[k],path+'/'+k)
    elif isinstance(old,list):
        assert isinstance(new,list) and len(old)==len(new),path
        for i,(a,b) in enumerate(zip(old,new)):compare(a,b,path+'/'+str(i))
    else:assert old==new,(path,old,new)

if __name__=='__main__':
    p=Path(sys.argv[1]);result=json.loads(json.dumps(capture(),allow_nan=False));p.write_text(json.dumps(result,allow_nan=False,sort_keys=True,indent=2));print('Captured',len(result['api']),'API signatures and 4 reports, policy/identity and fan-out oracle')
    if len(sys.argv)>2:compare(json.loads(Path(sys.argv[2]).read_text()),result);print('Baseline compatibility: all historical fields equal (additive keys allowed)')
