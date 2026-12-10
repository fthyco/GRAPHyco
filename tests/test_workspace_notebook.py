"""Exercise actual notebook kernel output and independent report iframe rendering."""
import pytest
from pathlib import Path

def test_notebook_kernel_and_isolated_reports(tmp_path):
    nbformat=pytest.importorskip("nbformat")
    nbclient=pytest.importorskip("nbclient")
    pw=pytest.importorskip("playwright.sync_api")
    notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("""
from graphyco.visualizer import visualize_inline
from graphyco.observer.measured_flow import measure_edge_flow,measured_flow_report
import torch
from torch import nn
m=nn.Sequential(nn.Linear(2,2),nn.ReLU()).eval()
x=torch.ones(1,2)
visualize_inline(measured_flow_report([measure_edge_flow(m,x)],"Report A"))
visualize_inline(measured_flow_report([measure_edge_flow(m,x*2)],"Report B"))
""")])
    result=nbclient.NotebookClient(notebook,timeout=120,kernel_name="python3").execute()
    outputs=[o.data["text/html"] for o in result.cells[0].outputs if "data" in o and "text/html" in o.data]
    assert len(outputs)==2
    html=tmp_path/"notebook.html";html.write_text("<!doctype html><html><body>"+"".join(outputs)+"</body></html>")
    with pw.sync_playwright() as p:
        browser=p.chromium.launch(args=["--no-sandbox"]);page=browser.new_page()
        page.goto(html.as_uri())
        assert page.locator("iframe").count()==2
        frames=[page.frame_locator("iframe").nth(i) for i in range(2)]
        for i,frame in enumerate(frames):
            assert frame.locator("#model option").inner_text()==["Report A","Report B"][i]
            assert frame.locator("[data-node]").count()>0
        frames[0].locator("#flow-mode").select_option("forward")
        assert frames[0].locator("[data-flow-edge]").count()>0
        assert frames[1].locator("#flow-mode").input_value()=="structure"
        browser.close()
