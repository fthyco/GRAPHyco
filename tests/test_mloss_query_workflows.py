"""Query and CLI contracts exercised as user workflows."""
import json
import runpy
import sys
import pytest
import torch
from torch import nn
from graphyco.visualizer.query import QueryEngine, query_metrics, extract_benchmark_json, compute_ablation_map
from graphyco.core.primitives import GraphState
from graphyco.bridge.grad_bridge import LiveTrainingMonitor

@pytest.fixture
def payload():
    a={"summary":{"name":"First","density":.25,"grad_bottleneck_gmax":2.0},
       "nodes":{"a":{"has_parameters":True,"node_type":"call_module","activation":{"rms":2.},"activation_gradient":{"rms":.5}},
                "b":{"has_parameters":False,"node_type":"call_function","activation":None,"activation_gradient":None},
                "c":{"has_parameters":False}},
       "edges":{"a->b":{},"a->c":{},"b->c":{}},
       "static_graph":{"nodes":{"a":{"name":"Layer A","attributes":["linear"]}}},
       "static_evaluation":{"perturbation_profile":{"a":4}},
       "dynamic_evaluation":{"correspondence":{"node_categories":{"a":"Type I","b":"Type II"}},
                             "attenuation":{"a->b":1},"anomalies":{"a":"example"},
                             "temporal":{"a":{"cv":.1,"classification":"stable"}}}}
    return {"architectures":{"First":a,"Second":{"summary":{"density":.5}}},
            "step_trajectories":{"First":[{"nodes":{"a":{"act_rms":3.,"grad_rms":.7,"ratio_grad_act":.2,"param_grad_rms":.4}}}]},
            "ablation_validation":{"First":{"a":.3}}}

def test_query_navigation_and_filters(payload,tmp_path):
    p=tmp_path/"example.json"
    p.write_text(json.dumps(payload))
    q=QueryEngine(str(p))
    assert q.default_arch=="First"
    assert q.list_architectures()==["First","Second"]
    assert q.set_default("sec")=="Second"
    assert q.get_summary()["density"]==.5
    q.default_arch="First"
    assert q.get_summary("all")=={k:v["summary"] for k,v in payload["architectures"].items()}
    assert q.get_siblings("b")==["c"]
    assert q.get_siblings("a")==[]
    assert q.get_neighbors("b")=={"node_id":"b","predecessors":["a"],"successors":["c"],"siblings":["c"]}
    assert [n["node_id"] for n in q.get_nodes(category="type i",has_params=True)]==["a"]
    assert [n["node_id"] for n in q.get_nodes(has_params=False)]==["b","c"]
    assert q.get_node_telemetry("a")["perturbation_cost"]==4
    assert q.get_node_telemetry("a")["ablation_reachability_loss"]==.3
    assert q.get_node_telemetry("a",step=99)["gradient_rms"]==.7
    assert q.get_node_telemetry("b")["parameter_gradient_rms"] is None
    assert q.get_step_trajectory(step=-1)==payload["step_trajectories"]["First"][0]
    assert q.get_step_trajectory("Second",step=1)=={}
    assert q.get_bottlenecks()[0]["gradient_bottleneck_gmax"]==2.
    assert q.get_attenuation()=={"a->b":1}
    assert q.get_anomalies()=={"a":"example"}
    assert q.get_ablation()=={"a":.3}
    assert q.describe().index.name=="Metric"
    assert list(q.describe(siblings=True).columns)==["First","Second"]
    assert list(q.describe(include_description=False).columns)==["Value"]
    with pytest.raises(KeyError,match="Architecture"):
        q.get_summary("missing")
    with pytest.raises(KeyError,match="Node"):
        q.get_node_telemetry("missing")
    empty=QueryEngine({})
    assert empty.default_arch==""
    with pytest.raises(ValueError,match="No architectures"):
        empty.get_summary()

@pytest.mark.parametrize("alias,expected",[("grad",.5),("act",2.),("topo",4),("cv",.1),("loss",.3),("type","Type I"),("gradient_rms",.5)])
def test_node_dispatch(payload,alias,expected):
    assert QueryEngine(payload).query(node="a",metric=alias)==expected

@pytest.mark.parametrize("metric,method",[("architectures","list_architectures"),("bottlenecks","get_bottlenecks"),("summary","get_summary"),("nodes","get_nodes"),("attenuation","get_attenuation"),("anomalies","get_anomalies"),("trajectory","get_step_trajectory")])
def test_dispatch(payload,metric,method):
    q=QueryEngine(payload)
    assert q.query(metric=metric)==getattr(q,method)()

def test_real_export_query_and_cli(tmp_path,monkeypatch,capsys):
    torch.manual_seed(42)
    model=nn.Sequential(nn.Linear(4,8),nn.Tanh(),nn.Linear(8,2))
    x=torch.ones(3,4)
    p=tmp_path/"benchmark.json"
    data=extract_benchmark_json(model,inputs=x,steps=2,arch_name="Example",export_path=str(p))
    assert json.loads(p.read_text())==data
    assert len(data["step_trajectories"]["Example"])==2
    assert not any(m._forward_hooks for m in model.modules())
    assert query_metrics(data,metric="summary")==data["architectures"]["Example"]["summary"]
    assert query_metrics(data,metric="ablation")==data["ablation_validation"]["Example"]
    assert QueryEngine.from_model(model,inputs=x,steps=1).default_arch=="Sequential"
    monkeypatch.setattr(sys,"argv",["graphyco","--json",str(p),"--query","summary"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("graphyco.visualizer",run_name="__main__")
    assert exc.value.code==0
    assert json.loads(capsys.readouterr().out)==data["architectures"]["Example"]["summary"]

def test_monitor_export_and_errors(tmp_path):
    model=nn.Linear(2,2)
    monitor=LiveTrainingMonitor(model,mode="module")
    try:
        with pytest.raises(ValueError,match="no recorded"):
            extract_benchmark_json(monitor)
        with monitor.observe(0):
            model(torch.ones(2,2)).sum().backward()
        p=tmp_path/"monitor.json"
        report=extract_benchmark_json(monitor,export_path=str(p))
        assert json.loads(p.read_text())==report
        assert report["step_trajectories"]["Linear"][0]["step"]==0
    finally:
        monitor.close()
    assert compute_ablation_map(GraphState())=={}
    with pytest.raises(TypeError,match="Cannot extract"):
        extract_benchmark_json(object())


def test_query_dispatch_extended(payload):
    q=QueryEngine(payload)
    assert q.query(node="a",metric="not_a_metric")==q.get_node_telemetry("a")
    assert q.query(category="Type II")==q.get_nodes(category="Type II")
    assert q.query(metric="steps",step=1)==q.get_step_trajectory(step=1)
    assert q.query()==payload["architectures"]["First"]
    assert query_metrics(payload,metric="description").equals(q.describe())
    assert query_metrics(payload,metric="comparison").equals(q.describe(siblings=True))
    assert query_metrics(payload,metric="bottlenecks")==q.get_bottlenecks()
    assert query_metrics(payload,metric="nodes")==q.get_nodes()
    assert query_metrics(payload,metric="attenuation")==q.get_attenuation()
    assert query_metrics(payload,metric="anomalies")==q.get_anomalies()
    assert q.data is payload

def test_canonical_and_preexisting_export(tmp_path,payload):
    p=tmp_path/"existing.json"
    assert extract_benchmark_json(payload,export_path=str(p)) is payload
    assert json.loads(p.read_text())==payload
    data=extract_benchmark_json("all",steps=1,export_path=str(tmp_path/"all.json"))
    assert len(data["architectures"])==5
    assert all(len(v)==1 for v in data["step_trajectories"].values())
    assert set(data["architectures"])==set(data["ablation_validation"])

def test_cli_canonical_and_default_file(tmp_path,monkeypatch,capsys,payload):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys,"argv",["graphyco","--model","mlp","--steps","1","--query","architectures"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("graphyco.visualizer",run_name="__main__")
    assert exc.value.code==0
    assert json.loads(capsys.readouterr().out)==["Sequential MLP"]
    (tmp_path/"dynamic_flow_benchmark.json").write_text(json.dumps(payload))
    monkeypatch.setattr(sys,"argv",["graphyco","--query","architectures"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("graphyco.visualizer",run_name="__main__")
    assert exc.value.code==0
    assert json.loads(capsys.readouterr().out)==["First","Second"]


def test_state_and_bridge_inputs(tmp_path):
    from graphyco.bridge.grad_bridge import DynamicExecutionBridge
    model=nn.Sequential(nn.Linear(2,3),nn.ReLU(),nn.Linear(3,1))
    b=DynamicExecutionBridge(model)
    try:
        state=b.step(inputs=torch.ones(2,2))
        q=QueryEngine(state,arch_name="State")
        assert len(q.list_architectures())==1
        assert q.data["step_trajectories"]
        data=extract_benchmark_json(b,inputs=torch.ones(2,2),steps=1,export_path=str(tmp_path/"bridge.json"))
        assert len(next(iter(data["step_trajectories"].values())))==2
        assert b.step(inputs=torch.ones(2,2)).node_records
    finally:
        b.close()

def test_missing_pandas_reports_optional_dependency(payload,monkeypatch):
    monkeypatch.setitem(sys.modules,"pandas",None)
    with pytest.raises(ImportError,match=r"graphyco\[query\]"):
        QueryEngine(payload).describe()

def test_module_inventory_metadata():
    from graphyco.bridge import module_to_graph
    model=nn.ModuleDict({"linear":nn.Linear(2,3,bias=False),"conv":nn.Conv1d(2,3,1),"bn":nn.BatchNorm1d(3),"attention":nn.MultiheadAttention(4,2),"rnn":nn.GRU(2,3),"dropout":nn.Dropout(.2),"norm":nn.LayerNorm(4),"embedding":nn.Embedding(8,4)})
    graph=module_to_graph(model)
    nodes={n.name:set(n.attributes) for n in graph.nodes.values()}
    assert {"in=2","out=3"}<=nodes["linear"]
    assert "bias" not in nodes["linear"]
    assert "in_ch=2" in nodes["conv"]
    assert "features=3" in nodes["bn"]
    assert "heads=2" in nodes["attention"]
    assert "hidden=3" in nodes["rnn"]
    assert "p=0.2" in nodes["dropout"]
    assert "shape=(4,)" in nodes["norm"]
    assert "num=8" in nodes["embedding"]
    leaf=module_to_graph(model,include_containers=False,min_params=1)
    assert not leaf.edges
    assert "dropout" not in [n.name for n in leaf.nodes.values()]

def test_graph_helpers_public_contract():
    from graphyco.core.graph import build_adjacency_map,compute_local_density,compute_graph_density,find_isolated_nodes,in_degree,out_degree
    from graphyco.core.primitives import Edge,Node,GraphState,SCALE
    nodes={k:Node(id=k,name=k,purpose="operation") for k in ("a","b","c")}
    edges=[Edge("a","b"),Edge("a","b")]
    graph=GraphState(nodes=nodes,edges=edges)
    assert build_adjacency_map(edges)=={"a":["b","b"]}
    assert compute_local_density("a",graph)==SCALE
    assert compute_local_density("c",graph)==0
    assert compute_local_density("a",GraphState())==0
    assert compute_graph_density(GraphState())==0
    assert find_isolated_nodes(graph)==["c"]
    assert in_degree("b",edges)==2
    assert out_degree("a",edges)==2


def test_query_partial_legacy_records(payload):
    a=payload["architectures"]["First"]
    a["edges"]["legacy_unstructured_key"]={}
    q=QueryEngine(payload)
    assert q.get_neighbors("b")["siblings"]==["c"]
    assert q.get_siblings("b")==["c"]
    assert q.query(node="b",step=1)==q.get_node_telemetry("b",step=1)
    assert q.query(node="a")==q.get_node_telemetry("a")
    assert q.get_node_telemetry("a",step=1)["parameter_gradient_rms"]==.4
    payload["step_trajectories"]["First"]=[]
    assert q.get_node_telemetry("a",step=1)["activation_rms"]==2.


def test_renderer_asset_location_and_nested_export(tmp_path):
    from pathlib import Path
    from graphyco.visualizer import Renderer
    renderer=Renderer()
    assert (Path(renderer.static_dir)/"visualizer.html").is_file()
    out=tmp_path/"nested"/"report.html"
    result=renderer.export({"architectures":{}},str(out))
    assert Path(result)==out
    assert 'id="embedded-data"' in out.read_text()


def test_legacy_ablation_on_cycle_and_diamond():
    from graphyco.core.primitives import Edge,Node
    nodes={k:Node(id=k,name=k,purpose="operation") for k in ("a","b","c","d")}
    diamond=GraphState(nodes=nodes,edges=[Edge("a","b"),Edge("a","c"),Edge("b","d"),Edge("c","d")])
    result=compute_ablation_map(diamond)
    assert result=={"a":0.,"b":.25,"c":.25,"d":.25}
    cyclic=GraphState(nodes={k:v for k,v in nodes.items() if k!="d"},edges=[Edge("a","b"),Edge("b","c"),Edge("c","a")])
    assert compute_ablation_map(cyclic)==pytest.approx({"a":0.,"b":2/3,"c":1/3})


def test_canonical_explicit_input_and_invalid_name():
    data=extract_benchmark_json("Sequential MLP",inputs=torch.ones(2,64),steps=1)
    assert list(data["architectures"])==["Sequential MLP"]
    with pytest.raises(TypeError,match="Cannot extract"):
        extract_benchmark_json("unregistered architecture")


def test_default_input_and_invalid_model_dimensions():
    from graphyco.visualizer.canonical_models import MLP
    data=extract_benchmark_json(nn.Linear(64,2),steps=1)
    assert len(data["step_trajectories"]["Linear"])==1
    for depth,width in ((0,64),(4,0)):
        with pytest.raises(ValueError,match="must be positive"):
            MLP(depth=depth,width=width)


def test_in_memory_monitor_query_with_no_export():
    model=nn.Linear(2,2)
    monitor=LiveTrainingMonitor(model,mode="module")
    try:
        with monitor.observe(0):
            model(torch.ones(2,2)).sum().backward()
        report=extract_benchmark_json(monitor,arch_name="Live")
        assert list(report["architectures"])==["Live"]
        assert QueryEngine(report).get_summary()["name"]=="Live"
    finally:
        monitor.close()
