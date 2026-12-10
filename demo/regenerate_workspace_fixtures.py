"""Rebuild the 25 historical topology fixtures without expiring artifacts.
Only topology identity is claimed; trained weights/telemetry are not reproduced.
Run with PYTHONPATH pointing to the immutable MLOSS baseline.
"""
import hashlib, importlib.util, json, sys
from pathlib import Path
import torch, torchvision
from graphyco.bridge.torch_bridge import trace_to_graph, module_to_graph, evaluate_model
from graphyco.visualizer.canonical_models import get_canonical_models

HASHES = """
35526ce17fdbb920eb358640db3275363484c3072dce7834ce7b6a233d388007
659397aa2d33a49d5d5591c9f18fa27b42e07dd77714d6270d8d06d23fe31b44
81c241ca33f5a370762cc97b42a92b9245617feef391be7e5e611423beeecd6e
7fd7e3f1beb113fc6b846d88ab52febc9644a4cfa156e5f4aadc8de0f48bbfe7
de49e6923d0ad1f5275300e820ff0105ef44c6f77a4b13cdf7d8e37da51eee39
09a0608d352d42a174df500e98b4898f41645c74750c178e525ce7cc8e3d0591
aaf8519e281d0ead546323f182d1a8a4e2a04907ad85b6009c9a204038d35cb4
cf0147c15374bc845b12274f861301cb426824bd64be5eb223462338efcc900e
afef6c2a95e6f93178f2c7321e6b299565958c3ccc510a3e7a32b41520dfff49
321d68e84a2d64bc7fa1aaea13c376a908d98b2f1037d47096a615fef7d088ae
fc22872e01a000a7ed4513e6b232862ce16e7b47877b57876cbd4ae36d7db2c5
044c861b829c6401808ae2dbdd79129cfb25642fc4f8958d058b602c7eff9514
539fbd13bef9927b290ac10b06bbc09dca0e5bf28c5f05715720aad8e5939ea8
7acf204cb6b69f5e47c126d5ff6155784ffe8536ebac4350c7dcae34c34066ce
30a51c22da3056dd9eba993b8f73905d93d7f12e59dacd0acba04602a6d040b5
b9c77d7f8175782be6afa7a971013b4c466a7b20829acd81d16e0bb57dd54738
5d34aa8cd7661b806acbe3f8f8f9b4d3e617abc9789c663e94fefb37a828f1b4
097b24b608d8b6d4d7a71718a3f03a889de8b25a3d8347ea6442bdd7fa095e5a
515556a26d009929614d5230a5c7f63bfb1eaca34131ada022bf703cd5534231
5d34aa8cd7661b806acbe3f8f8f9b4d3e617abc9789c663e94fefb37a828f1b4
b7b14f1144473c3635c4368ef8217a33246c15c93a0b8c4957d0853d19a1494f
6cb448a1b7170a1c3f8f1930cbaf556f5c41a52d0a05455e9f695b316f57da9d
e32b1b9627ba9759906577e500830ca308149e937fd48564e2e46973b552fd08
7f1a023efe5c6e91ed9e2bff1c37092bbb0a2f578cd30f392f732f572991ee65
0be6bc694158b1b9e2259e007faff2083cf2a5623ad6c03fe26258592dc5b6c9
""".split()
def load(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod
def main():
    base=Path(sys.argv[1]);out=Path(sys.argv[2]);(out/'graphs').mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(42);rows=[]
    def add(name,state):
        raw=state.to_dict();i=len(rows)
        topology={'nodes':sorted(raw['nodes']),'edges':sorted((e['source'],e['target']) for e in raw['edges'])}
        h=hashlib.sha256(json.dumps(topology,separators=(',',':')).encode()).hexdigest()
        assert h==HASHES[i],(name,h,HASHES[i])
        raw.update(name=name,origin='Immutable baseline topology regeneration; no historical training telemetry')
        path=out/'graphs'/('%02d.json'%(i+1));path.write_text(json.dumps(raw,sort_keys=True))
        rows.append({'name':name,'nodes':len(raw['nodes']),'edges':len(raw['edges']),'graph_kind':raw['provenance']['graph_kind'],'topology_sha256':h,'fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    for name in ('resnet18','mobilenet_v3_small','efficientnet_b0','densenet121','squeezenet1_1','shufflenet_v2_x0_5'):
        add(name,trace_to_graph(getattr(torchvision.models,name)(weights=None).eval()))
    digits=load(base/'experiments/mloss/final/trained_digits.py')
    for fam,cls in [('MLP',digits.MLP),('CNN',digits.CNN)]:
        add('Digits '+fam+' - containment replay',module_to_graph(cls()))
        add('Digits '+fam+' - FX',trace_to_graph(cls().eval()))
    profiles=load(base/'experiments/mloss/benchmarks/graph_fidelity/architecture_profiles.py')
    for cls in [profiles.DynamicBranch,profiles.DynamicLoop]:
        add(cls.__name__,evaluate_model(cls().eval())['graph_state'])
    stress=load(base/'benchmarks/large_model_stress.py')
    for family in ('resnet50','transformer8'):
        m,_,_=stress.fixture(family);add(family+' - stress',module_to_graph(m))
    control=load(base/'experiments/mloss/benchmarks/functional_relationships/controlled_branches.py')
    for layout in (0,1):
        add('BranchNet - layout '+str(layout),trace_to_graph(control.BranchNet(layout).eval()))
    native=load(base/'experiments/mloss/benchmarks/comparisons/native_composite.py')
    cases=list(native.cases())
    for name,m,_,_ in cases:
        add('Composite '+name,trace_to_graph(m.eval()))
    add('Executable example - topology-equivalent fixture',trace_to_graph(cases[0][1].eval()))
    for name,(m,_) in get_canonical_models().items():
        add(name,trace_to_graph(m.eval()))
    assert len(rows)==25
    (out/'regeneration.json').write_text(json.dumps({'source_commit':'d770f7167e2fa5460c60119ce8736da201348def','source_run':48537316736,'torch':torch.__version__,'torchvision':torchvision.__version__,'scope':'topology only','fixtures':rows},indent=2))
    print('Verified 25 regenerated topology hashes')
if __name__=='__main__':main()
