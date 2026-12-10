"""Render verified demo artifact without changing or reconstructing its topology."""
import argparse, json, hashlib
from pathlib import Path
from collections import Counter

def main():
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    data=json.loads((a.source/"layouts.json").read_text())
    verify=json.loads((a.source/"verification.json").read_text())
    assert verify["source_run"]==48524190165 and verify["graphs"]==25 and verify["layouts"]==75
    assert verify["source_commit"]=="d770f7167e2fa5460c60119ce8736da201348def"
    assert len(data)==25
    for d in data:
        raw=json.loads((a.source/"graphs"/(d["id"]+".json")).read_text())
        nodes=d["nodes"];edges=[(nodes[i],nodes[j]) for i,j in d["edges"]]
        assert len(nodes)==len(set(nodes)) and set(nodes)==set(raw["nodes"])
        assert Counter(edges)==Counter((e["source"],e["target"]) for e in raw["edges"])
        assert d["details"]==[raw["nodes"][n] for n in nodes]
        assert d["kind"]==raw["provenance"]["graph_kind"] and d["origin"]==raw["origin"]
        digest=hashlib.sha256(json.dumps(dict(nodes=sorted(nodes),edges=sorted(edges)),separators=(",",":")).encode()).hexdigest()
        assert digest==d["topology_sha256"]==verify["topology_hashes"][d["id"]]
        assert all(d["depth"][i]<d["depth"][j] for i,j in d["edges"])
        assert all(len(v)==len(nodes) and all(len(x)==3 for x in v) for v in d["positions"].values())
    text=json.dumps(data,separators=(",",":"),allow_nan=False).replace("</","<\\/")
    template=Path(__file__).with_name("cartography.html").read_text()
    (a.output/"index.html").write_text(template.replace("/*DATA*/",text),encoding="utf-8")
    (a.output/"verification.json").write_text(json.dumps({"source_demo_run":48537316736,"source_artifact":16403330018,"source_mloss_run":verify["source_run"],"graphs":len(data),"views":len(data)*3,"topology_hashes":verify["topology_hashes"],"raw_node_and_edge_identity":"verified","default":"Layered","note":"Arc placement and camera are display conventions. Containment is not dataflow."},indent=2))
    print("Verified 25 raw graphs; 75 views; original topology unchanged")
if __name__=="__main__":main()
