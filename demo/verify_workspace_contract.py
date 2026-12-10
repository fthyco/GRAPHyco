"""Fail-closed acceptance gates for the integrated workspace, never the mock."""
import argparse,json,math
from pathlib import Path
from graphyco.visualizer.renderer import Renderer
from playwright.sync_api import sync_playwright

def p1(out,fixtures):
    report={'passed':[],'failed':[]}
    def check(name,fn):
        try:
            assert fn(),name
            report['passed'].append(name)
        except Exception as exc:report['failed'].append({'name':name,'error':repr(exc)})
    graphs={}
    for path in sorted((fixtures/'graphs').glob('*.json')):
        g=json.loads(path.read_text());graphs[g['name']]={'static_graph':g}
    def graph(nodes,edges):
        return {'nodes':{n:{'purpose':'call_module','name':n} for n in nodes},'edges':[{'source':a,'target':b} for a,b in edges],'provenance':{'graph_kind':'fx_symbolic_trace'}}
    for name,nodes,edges in [('Empty',[],[]),('Single',['a'],[]),('Isolated',['a','b','c'],[]),('Cycle',['a','b','c'],[('a','b'),('b','a'),('b','c'),('c','c')]),('Wide',['x']+['b%d'%i for i in range(40)],[('x','b%d'%i) for i in range(40)])]:
        graphs[name]={'static_graph':graph(nodes,edges)}
    payload={'architectures':graphs}
    html=out/'workspace.html';Renderer().export(payload,str(html))
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=['--no-sandbox']);page=browser.new_page(viewport={'width':1440,'height':900},accept_downloads=True)
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.goto(html.resolve().as_uri())
        check('No branding block',lambda:page.locator('.brand').count()==0)
        check('Layered default',lambda:page.locator('#layout').input_value()=='Layered')
        for i,(name,entry) in enumerate(graphs.items()):
            page.select_option('#model',str(i))
            g=entry['static_graph']
            for layout in ('Layered','Radial Atlas','Force-directed','Hybrid'):
                def verify():
                    page.select_option('#layout',layout)
                    d=page.evaluate("""()=>{const d=cartography.graph(),p=cartography.positions(d,document.querySelector('#layout').value);return {ids:[...document.querySelectorAll('[data-node]')].map(e=>e.dataset.node).sort(),edges:[...document.querySelectorAll('[data-edge]')].map(e=>[e.dataset.source,e.dataset.target]),finite:p.every(v=>v.every(Number.isFinite)),unique:new Set(p.map(v=>JSON.stringify(v))).size}}""")
                    return d['ids']==sorted(g['nodes']) and sorted(d['edges'])==sorted([[e['source'],e['target']] for e in g['edges']]) and d['finite'] and d['unique']==len(g['nodes'])
                check(name+' / '+layout,verify)
        page.select_option('#model','0');page.select_option('#layout','Layered')
        page.click('#info')
        def search():
            nid=page.locator('[data-node]').first.get_attribute('data-node')
            page.fill('#node-search',nid);page.locator('#search-results button').first.click()
            page.fill('#node-search','')
            return page.locator('.nodeitem.selected').count()==0 and page.locator('#search-results button').count()==0
        check('Search and clear',search)
        def focus():
            count=page.locator('[data-node]').count();page.select_option('#focus-mode','depth')
            ok=page.locator('[data-node]').count()==count and page.locator('[data-node][opacity="0.15"]').count()>0
            page.select_option('#focus-mode','all');return ok
        check('Depth focus preserves identities',focus)
        def edge():
            page.locator('[data-edge]').first.dispatch_event('click')
            return 'Backward RMS (legacy)' in page.locator('#inspect').inner_text() and 'N/A' in page.locator('#inspect').inner_text()
        check('Edge inspector missing data',edge)
        def reject():
            return page.evaluate("""()=>{const name=cartography.graph().name;try{cartography.loadData({architectures:{bad:{static_graph:{nodes:{a:{}},edges:[{source:'a',target:'missing'}]}}}});return false}catch(e){return cartography.graph().name===name}}""")
        check('Invalid graph import preserves state',reject)
        for w,h in [(390,844),(1024,768),(1440,900),(1920,1080)]:
            page.set_viewport_size({'width':w,'height':h})
            check('Viewport %dx%d'%(w,h),lambda:page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
        for theme in ('light','dark','system'):
            page.select_option('#theme',theme);check('Theme '+theme,lambda:page.locator('[data-node]').count()==len(next(iter(graphs.values()))['static_graph']['nodes']))
        def export(button,ext):
            if page.locator(button).count()!=1:return False
            with page.expect_download() as d:page.click(button)
            return d.value.suggested_filename.lower().endswith(ext)
        check('SVG export',lambda:export('#export','.svg'))
        check('PNG export',lambda:export('#export-png','.png'))
        check('Self-contained HTML export',lambda:export('#export-html','.html'))
        check('Fullscreen control',lambda:page.locator('#fullscreen').count()==1)
        check('No browser errors',lambda:not errors)
        page.screenshot(path=str(out/'workspace.png'));browser.close()
    report['page_errors']=errors
    (out/'p1.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    assert not report['failed'],'P1 incomplete; consult p1.json'

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--fixtures',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);p1(a.output,a.fixtures)
if __name__=='__main__':main()
