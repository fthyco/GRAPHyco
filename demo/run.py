"""Re-extract tested graph fixtures and compare deterministic 3D layouts."""
import json, math, hashlib, argparse, importlib.util, sys
from pathlib import Path
from dataclasses import asdict
from collections import Counter
import torch, torchvision, networkx as nx, numpy as np
from graphyco.bridge.torch_bridge import trace_to_graph,evaluate_model
from graphyco.core.structural_reference import directed_node_betweenness,pairwise_reachability_ablation_loss
from graphyco.visualizer.canonical_models import get_canonical_models
from plotly.offline import get_plotlyjs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
ROOT=Path(__file__).resolve().parents[1]
METHODS=['Layered','Force-directed','Hybrid']
def read(p):return json.loads(p.read_text())
def module(path):
    s=importlib.util.spec_from_file_location(path.stem,path);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m
def convert(s):
    return dict(nodes={k:asdict(v) for k,v in s.nodes.items()},edges=[asdict(e) for e in s.edges],provenance=s.provenance,parameters=s.capacity_vector.axes.get('parameters'))
def graph(d):
    g=nx.DiGraph();g.add_nodes_from(d['nodes']);g.add_edges_from((e['source'],e['target']) for e in d['edges'])
    assert len(g)==len(d['nodes']) and g.number_of_edges()==len(d['edges'])
    return g
def normalize(a):
    a=np.asarray(a,dtype=float);a-=a.mean(axis=0);return a/(np.max(np.abs(a)) or 1)
def layouts(g):
    nodes=list(g);assert nx.is_directed_acyclic_graph(g)
    depth={v:0 for v in nodes}
    for v in nx.topological_sort(g):
        for w in g.successors(v):depth[w]=max(depth[w],depth[v]+1)
    md=max(depth.values(),default=0);z={v:2*depth[v]/md-1 if md else 0 for v in nodes};layers={}
    for v in nodes:layers.setdefault(depth[v],[]).append(v)
    mw=max(map(len,layers.values()));p={}
    for vs in layers.values():
        for i,v in enumerate(vs):
            r=.85*math.sqrt((len(vs)-1)/max(1,mw-1));theta=2*math.pi*i/len(vs);p[v]=[r*math.cos(theta),r*math.sin(theta),z[v]]
    ug=g.to_undirected();f=nx.spring_layout(ug,dim=3,seed=42,iterations=100,method='force');h=nx.spring_layout(ug,dim=2,seed=42,iterations=100,method='force')
    f=normalize([f[v] for v in nodes]);h=normalize([h[v] for v in nodes])
    return depth,dict(zip(METHODS,[np.array([p[v] for v in nodes]),f,np.array([[h[i,0],h[i,1],z[v]] for i,v in enumerate(nodes)])]))
def color(n,kind):
    if n['purpose'] in ('placeholder','output'):return '#3ad6ac'
    if kind=='module_hierarchy':return '#ac91ed' if n['id']=='__root__' or n['purpose'] in ('Sequential','ModuleList','TransformerEncoder','TransformerEncoderLayer','root','Module') else '#44a8df'
    return '#44a8df' if n['purpose']=='call_module' else '#f5aa60'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('artifact',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);(a.out/'graphs').mkdir(exist_ok=True);torch.set_num_threads(1)
    p=a.artifact/'current';manifest=read(a.artifact/'manifest.json');assert str(manifest['run_id'])=='48524190165' and manifest['head']=='d770f7167e2fa5460c60119ce8736da201348def'
    def archived(path):
        file=p/path;assert hashlib.sha256(file.read_bytes()).hexdigest()==manifest['sha256']['current/'+path];return read(file)
    profile=archived('p2b-architecture-profiles/report.json');trained=archived('final-trained/results.json');composite=archived('p3b-composite-comparison/report.json');functional=archived('p3a-functional-relationship/report.json');records=[]
    def add(name,d,origin,check=None):
        g=graph(d);nodes=list(g);idx={v:i for i,v in enumerate(nodes)};edges=[[idx[e['source']],idx[e['target']]] for e in d['edges']];observed=dict(nodes=len(g),edges=g.number_of_edges(),parameters=d.get('parameters'))
        if check:assert all(observed[k]==v for k,v in check.items()),(name,observed,check)
        depth,pos=layouts(g);_,again=layouts(g)
        for m in METHODS:assert np.array_equal(pos[m],again[m]) and np.isfinite(pos[m]).all() and pos[m].shape==(len(nodes),3)
        kind=d['provenance']['graph_kind'];stem=f'{len(records)+1:02d}_'+''.join(c if c.isalnum() else '_' for c in name).strip('_')
        d.update(name=name,origin=origin,reference_check=check);(a.out/'graphs'/(stem+'.json')).write_text(json.dumps(d,indent=2))
        records.append(dict(id=stem,name=name,kind=kind,origin=origin,nodes=nodes,details=[d['nodes'][v] for v in nodes],edges=edges,colors=[color(d['nodes'][v],kind) for v in nodes],depth=[depth[v] for v in nodes],positions={m:pos[m].round(10).tolist() for m in METHODS},topology_sha256=hashlib.sha256(json.dumps(dict(nodes=sorted(nodes),edges=sorted((nodes[x],nodes[y]) for x,y in edges)),separators=(',',':')).encode()).hexdigest()))
        print(name,observed,flush=True)
    for name,ref in profile['architectures'].items():
        torch.manual_seed(42);d=convert(trace_to_graph(getattr(torchvision.models,name)(weights=None).eval()));g=graph(d)
        assert dict(Counter(n['purpose'] for n in d['nodes'].values()))==ref['node_types'];assert nx.dag_longest_path_length(g)==ref['longest_path_edges'];assert sum(len(nx.descendants(g,v)) for v in g)==ref['reachable_pairs']
        add(name,d,'FX replay; counts, parameters, types, depth and reachability match archive',{k:ref[k] for k in ('nodes','edges','parameters')})
    digits=module(ROOT/'experiments/mloss/final/trained_digits.py')
    for fam,cls in [('mlp',digits.MLP),('cnn',digits.CNN)]:
        raw=trained['cases'][fam+'_42']['trajectory'][-1]['snapshot']['static_graph'];raw['parameters']=raw['capacity_vector'].get('axes',raw['capacity_vector']).get('parameters');add('Digits '+fam.upper()+' - epoch 30',raw,'Original archived training snapshot; containment only')
        st=trace_to_graph(cls().eval());bc=directed_node_betweenness(st);ab=pairwise_reachability_ablation_loss(st)
        for b,row in trained['cases'][fam+'_42']['branches'].items():
            assert math.isclose(bc[b+'_1'],row['scores']['betweenness'],abs_tol=1e-12);assert math.isclose(ab[b+'_1'],row['scores']['reachability'],abs_tol=1e-12)
        add('Digits '+fam.upper()+' - FX',convert(st),'FX replay; archived branch metric match')
    profiles=module(ROOT/'experiments/mloss/benchmarks/graph_fidelity/architecture_profiles.py')
    for cls in [profiles.DynamicBranch,profiles.DynamicLoop]:
        ref=profile['fallback'][cls.__name__];d=convert(evaluate_model(cls().eval())['graph_state']);assert d['provenance']['graph_kind']=='module_hierarchy';add(cls.__name__,d,'Fallback replay; containment only',{k:ref[k] for k in ('nodes','edges')})
    stress=module(ROOT/'benchmarks/large_model_stress.py')
    for family in ['resnet50','transformer8']:
        model,_,_=stress.fixture(family);ref=archived(f'final-scaling-{family}/report.json');add(family+' - stress',convert(evaluate_model(model,mode='module')['graph_state']),'Module replay; containment only',{'parameters':ref['parameters']})
    control=module(ROOT/'experiments/mloss/benchmarks/functional_relationships/controlled_branches.py')
    for layout in (0,1):
        st=trace_to_graph(control.BranchNet(layout).eval());bc=directed_node_betweenness(st);ab=pairwise_reachability_ablation_loss(st);ref=next(x for x in functional['cases'] if x['layout']==layout)
        for row in ref['branches'].values():
            assert math.isclose(bc[row['node']],row['scores']['betweenness'],abs_tol=1e-12);assert math.isclose(ab[row['node']],row['scores']['reachability'],abs_tol=1e-12)
        add('BranchNet - layout '+str(layout),convert(st),'FX replay; archived metric match')
    native=module(ROOT/'experiments/mloss/benchmarks/comparisons/native_composite.py')
    for name,model,_,_ in native.cases():
        ref=composite['cases'][name+'_static'];add('Composite '+name,convert(trace_to_graph(model.eval())),'FX replay; archived counts match',{k:ref[k] for k in ('nodes','edges')})
    raw=archived('adoption-full-package-audit/benchmark.json')['architectures']['Example']['static_graph'];raw['parameters']=raw['capacity_vector'].get('axes',raw['capacity_vector']).get('parameters');add('Executable example',raw,'Original archived FX graph')
    for name,(model,_) in get_canonical_models().items():add(name,convert(trace_to_graph(model.eval())),'Canonical toy replay; not a full architecture')
    assert len(records)==25
    (a.out/'layouts.json').write_text(json.dumps(records,separators=(',',':')))
    data=json.dumps(records,separators=(',',':')).replace('</','<\\/')
    template=(ROOT/'demo/index.template.html').read_text()
    (a.out/'index.html').write_text(template.replace('/*PLOTLY*/',get_plotlyjs()).replace('/*DATA*/',data))
    for stem,title,ids in [('architectures.png','01 / Real architectures',range(1,7)),('experimental.png','02 / Experimental networks',[8,10,15,16,17,18,19,20]),('canonical.png','03 / Canonical fixtures',range(21,26)),('hierarchies.png','04 / Module containment',[7,9,11,12,13,14])]:
        selected=[records[i-1] for i in ids];fig=plt.figure(figsize=(13,3.3*len(selected)+.8),facecolor='#0b111c');fig.text(.035,.985,title,va='top',fontsize=22,fontweight='bold',color='#e9eef6')
        for row,d in enumerate(selected):
            for col,m in enumerate(METHODS):
                ax=fig.add_subplot(len(selected),3,row*3+col+1,projection='3d',facecolor='#101927');pos=np.array(d['positions'][m]);edges=np.array(d['edges'],dtype=int).reshape(-1,2)
                ax.add_collection3d(Line3DCollection(pos[edges],colors='#8da6c1',linewidths=.6 if len(pos)>100 else 1,alpha=.32 if len(pos)>100 else .68));ax.scatter(*pos.T,c=d['colors'],s=9 if len(pos)>150 else 20 if len(pos)>40 else 43,depthshade=False,edgecolors='none');ax.set(xlim=(-1.1,1.1),ylim=(-1.1,1.1),zlim=(-1.1,1.1));ax.set_box_aspect((1,1,1));ax.view_init(elev=24,azim=38);ax.set_axis_off();ax.set_title(m if row==0 else '',color='#e9eef6',fontsize=12,pad=0)
                if col==0:ax.text2D(.025,.9,d['name'],transform=ax.transAxes,color='#e9eef6',fontsize=11,fontweight='bold')
        fig.subplots_adjust(top=.925,bottom=.02,left=.035,right=.98,wspace=.025,hspace=.06);fig.savefig(a.out/stem,dpi=135,facecolor=fig.get_facecolor());plt.close(fig)
    (a.out/'verification.json').write_text(json.dumps(dict(graphs=25,layouts=75,seed=42,iterations=100,networkx=nx.__version__,original_torch=profile['torch'],original_torchvision=profile['torchvision'],replay_torch=torch.__version__,replay_torchvision=torchvision.__version__,source_run=48524190165,source_commit=manifest['head'],topology_hashes={d['id']:d['topology_sha256'] for d in records},verified=['finite coordinates','all directed edges retained','exact repeated layout in same environment']),indent=2))
    print('Verified 25 graphs and 75 layouts')
if __name__=='__main__':main()
