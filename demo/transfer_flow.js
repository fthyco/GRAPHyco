/* Experimental monochrome measured-flow layer for the transfer-learning report. */
(() => {
 const $=id=>document.getElementById(id),svg=$('atlas'),bar=document.querySelector('.bar'),panel=$('panel');
 const mk=(tag,id,html)=>{const e=document.createElement(tag);e.id=id;e.innerHTML=html;return e};
 const mode=mk('select','flow-mode','<option value="structure">Structure</option><option value="forward">Forward flow</option><option value="backward">Backward flow</option><option value="contribution">Contribution</option>');mode.setAttribute('aria-label','Flow mode');bar.insertBefore(mode,$('metric'));
 const delta=mk('select','flow-comparison','<option value="absolute">Absolute</option><option value="baseline">Δ first</option><option value="previous">Δ previous</option>');delta.setAttribute('aria-label','Comparison');mode.after(delta);
 const level=mk('select','flow-level','<option value="all">Full graph</option><option value="band">Depth focus</option><option value="neighbors">Neighborhood</option>');level.setAttribute('aria-label','Detail level');delta.after(level);
 const band=mk('input','flow-band','');band.type='range';band.min=0;band.value=0;band.setAttribute('aria-label','Depth band');level.after(band);
 const scope=mk('select','flow-scope','<option value="all">Whole step</option><option value="event">Current event</option>');scope.setAttribute('aria-label','Event scope');band.after(scope);
 const event=mk('input','flow-event','');event.type='range';event.min=0;event.value=0;event.setAttribute('aria-label','Recorded event');scope.after(event);
 const play=mk('button','flow-play','▶ Event');event.after(play);
 const stage=mk('span','flow-stage','');stage.className='metric-info';$('step-display').after(stage);
 const legend=mk('div','flow-legend','');document.querySelector('.canvas').append(legend);
 const style=document.createElement('style');style.textContent='#flow-legend{position:absolute;bottom:12px;left:14px;max-width:calc(100% - 28px);font:10px ui-monospace,monospace;color:var(--muted);background:var(--paper);border:1px solid var(--line);padding:5px 9px;pointer-events:none}#flow-event,#flow-band{width:70px;accent-color:var(--ink)}[data-flow-edge]{transition:opacity 240ms ease-in-out}.edgeitem{cursor:pointer}#flow-stage{max-width:170px}.bar{gap:6px}.bar select{max-width:150px}@media(prefers-reduced-motion:reduce){[data-flow-edge]{transition:none}}';document.head.append(style);
 const advanced=document.createElement('label');advanced.textContent='Node overlay ';advanced.append($('metric'));panel.append(advanced);
 let ei=0,et=null,selectedEdge=null,domainCache=new Map();
 const modes=['forward','backward','contribution'];
 const raw=(row,k,m)=>{const r=row?.edge_flow?.[k];return r?.observed?.[m]===true&&Number.isFinite(r[m+'_rms'])?r[m+'_rms']:null};
 function valueAt(t,i,k,m,cmp){const v=raw(t[i],k,m);if(v===null||cmp==='absolute')return v;const base=raw(t[cmp==='baseline'?0:Math.max(0,i-1)],k,m);return base===null?null:v-base}
 function domain(m,cmp){const k=graph().name+'|'+m+'|'+cmp;if(domainCache.has(k))return domainCache.get(k);const t=trajectory(),p=[];for(let i=0;i<t.length;i++)for(const e of Object.keys(t[i].edge_flow||{})){const v=valueAt(t,i,e,m,cmp);if(v!==null&&Math.abs(v)>0)p.push(Math.abs(v))}p.sort((a,b)=>a-b);const out={max:p.at(-1)||0,k:p[Math.floor((p.length-1)*.1)]||1};domainCache.set(k,out);return out}
 const fraction=(v,d)=>v===null||!d.max?0:Math.min(1,Math.log1p(Math.abs(v)/d.k)/Math.log1p(d.max/d.k));
 const events=()=>modes.slice(0,2).includes(mode.value)&&delta.value==='absolute'?step()?.flow_events?.[mode.value]||[]:[];
 function halt(){if(et!==null)clearInterval(et);et=null;play.textContent='▶ Event'}
 function ui(){const ev=events();ei=Math.min(ei,Math.max(0,ev.length-1));delta.hidden=mode.value==='structure';scope.hidden=!ev.length;event.hidden=play.hidden=!ev.length||scope.value!=='event';event.max=Math.max(0,ev.length-1);event.value=ei;band.hidden=level.value!=='band';band.max=Math.floor(Math.max(0,...graph().depth)/12);band.value=Math.min(+band.value,+band.max);stage.textContent=step()?.stage||'';stage.title=stage.textContent}
 function focus(d){if(level.value==='all')return null;if(level.value==='band'){const lo=12*+band.value;return new Set(d.nodes.flatMap((_,i)=>d.depth[i]>=lo&&d.depth[i]<lo+12?[i]:[]))}if(selected<0)return null;const s=new Set([selected]);for(const [a,b] of d.edges){if(a===selected)s.add(b);if(b===selected)s.add(a)}return s}
 function paint(){ui();const ev=events(),active=new Set(ev[ei]||[]),one=ev.length&&scope.value==='event';for(const e of svg.querySelectorAll('[data-flow-edge]')){const current=one&&active.has(e.dataset.flowEdge);e.dataset.current=String(!!current);e.setAttribute('opacity',Number(e.dataset.fullOpacity)*(one&&!current?.065:1))}legend.textContent=mode.value==='structure'?'Structure · radius: degree · directed dependencies':mode.value+' · '+delta.options[delta.selectedIndex].text+' · fixed soft-log scale 0–'+fvalue(domain(mode.value,delta.value).max)+(delta.value==='absolute'?' · dashed base: unavailable':' · dashed overlay: decrease · solid: increase')+(one?' · event '+(ei+1)+'/'+ev.length:'')+(level.value==='band'?' · depth '+(12*+band.value)+'–'+(12*+band.value+11):'')}
 function edgeInspect(k){selectedEdge=k;openPanel(true);const r=step()?.edge_flow?.[k],info=$('inspect');info.replaceChildren();const b=document.createElement('b');b.textContent=k;info.append(b);for(const m of modes)addValue(info,m+' RMS',raw(step(),k,m));addValue(info,'Shape',r?.shape);addValue(info,'Status',r?.status);addValue(info,'Step',step()?.step);if(mode.value!=='structure'&&delta.value!=='absolute')addValue(info,'Difference',valueAt(trajectory(),stepIndex,k,mode.value,delta.value));const p=document.createElement('pre');p.textContent=trajectory().map(s=>s.step+' : '+fvalue(raw(s,k,mode.value==='structure'?'backward':mode.value))).join('\n');info.append(p)}
 const origDraw=draw, origStep=setStep, origLoad=loadData, origProjection=projection;
 projection=function(p){const q=origProjection(p);return svg.clientWidth>svg.clientHeight*1.25?[q[1],-q[0],q[2]]:q};
 const nodeDomains=new Map();
 function nodeDomain(m){const id=graph().name+'|'+m;if(nodeDomains.has(id))return nodeDomains.get(id);const t=trajectory(),v=[];for(const row of t)for(const r of Object.values(row.nodes||{})){const k={activation:'act_rms',gradient:'grad_rms',param:'param_grad_rms',sensitivity:'ratio_grad_act'}[m];if(k&&r.observed?.[k]&&Number.isFinite(r[k])&&r[k]>0)v.push(r[k])}v.sort((a,b)=>a-b);const d={max:v.at(-1)||0,k:v[Math.floor((v.length-1)*.1)]||1};nodeDomains.set(id,d);return d}
 draw=function(refresh=true){
  origDraw(refresh);
  const d=graph(),m=mode.value,cmp=delta.value,f=focus(d),sc=domain(m,cmp),nd=nodeDomain($('metric').value),g=svg.querySelector('[aria-label="Directed edges"]'),ng=svg.querySelector('[aria-label="Graph nodes"]'),defs=svg.querySelector('defs');
  if(!g||!ng||!defs){ui();return}
  const overlay=element('g',{'aria-label':'Measured continuous lines','pointer-events':'none'});svg.insertBefore(overlay,ng);
  for(const e of g.querySelectorAll('[data-edge]')){
   const i=+e.dataset.edge,[a,b]=d.edges[i],k=d.nodes[a]+'->'+d.nodes[b],inside=!f||f.has(a)||f.has(b),v=valueAt(trajectory(),stepIndex,k,m,cmp);
   e.classList.add('edgeitem');if(!inside)e.setAttribute('opacity','.035');
   if(m!=='structure'){
    e.setAttribute('opacity',inside?v===null?.35:.18:.025);
    e.setAttribute('stroke-dasharray',v===null?'2 4':'none');
    e.setAttribute('marker-end','none');
    if(v!==null)e.dataset.edgeValue=String(v);
    if(v!==null&&v!==0){
     const z=fraction(v,sc),opacity=(.12+.66*z)*(inside?1:.045);
     let stroke=palette.ink;
     if(m!=='contribution'&&cmp==='absolute'){
      const len=e.getTotalLength(),a=e.getPointAtLength(m==='backward'?len:0),b=e.getPointAtLength(m==='backward'?0:len),id='continuous-'+i;
      const grad=element('linearGradient',{id,gradientUnits:'userSpaceOnUse',x1:a.x,y1:a.y,x2:b.x,y2:b.y},defs);
      for(const [offset,alpha] of [[0,.50],[.15,.53],[.35,.63],[.5,.75],[.65,.87],[.85,.97],[1,1]])element('stop',{offset,'stop-color':palette.ink,'stop-opacity':alpha},grad);
      stroke='url(#'+id+')';
     }
     element('path',{d:e.getAttribute('d'),fill:'none',stroke,'stroke-width':.25+1.25*z,'stroke-linecap':'round','stroke-dasharray':v<0?'5 2':'none',opacity,'data-full-opacity':opacity,'data-flow-edge':k,'data-flow-value':v,'data-normalized':z},overlay)
    }
   }
   e.addEventListener('click',ev=>{if(!wasDrag){ev.stopPropagation();edgeInspect(k)}});
   const tt=element('title',{},e);tt.textContent=k+(m==='structure'?'':' · '+fvalue(v));
  }
  for(const e of ng.querySelectorAll('[data-node]')){const i=d.nodes.indexOf(e.dataset.node);if(f&&!f.has(i))e.setAttribute('opacity','.13');const mm=$('metric').value,v=metric(e.dataset.node,mm);if(['activation','gradient','param','sensitivity'].includes(mm)&&v!==null){e.setAttribute('fill',palette.ink);e.setAttribute('fill-opacity',String(fraction(v,nd)))}}
  paint()
 };
 setStep=function(i){
  const before=new Map([...svg.querySelectorAll('[data-flow-edge]')].map(e=>[e.dataset.flowEdge,{opacity:getComputedStyle(e).opacity,width:e.getAttribute('stroke-width')}]));
  halt();ei=0;origStep(i);stage.textContent=step()?.stage||'';
  if(!matchMedia('(prefers-reduced-motion: reduce)').matches)for(const e of svg.querySelectorAll('[data-flow-edge]')){const b=before.get(e.dataset.flowEdge);if(b)e.animate([{opacity:b.opacity,strokeWidth:b.width},{opacity:e.getAttribute('opacity'),strokeWidth:e.getAttribute('stroke-width')}],{duration:300,easing:'ease-in-out'})}
  if(selectedEdge)edgeInspect(selectedEdge)
 };
 loadData=function(data){halt();domainCache.clear();nodeDomains.clear();ei=0;selectedEdge=null;origLoad(data)};
 mode.onchange=()=>{stop();halt();ei=0;scope.value='all';$('metric').value=mode.value==='forward'?'activation':mode.value==='backward'?'gradient':'structure';draw(false)};
 delta.onchange=()=>{halt();scope.value='all';ei=0;draw(false)};
 level.onchange=()=>draw(false);band.oninput=()=>draw(false);scope.onchange=()=>{stop();halt();paint()};event.oninput=()=>{halt();ei=+event.value;paint()};
 play.onclick=()=>{if(et!==null){halt();return}stop();scope.value='event';if(ei>=events().length-1)ei=0;paint();play.textContent='Ⅱ Event';et=setInterval(()=>{if(ei>=events().length-1){halt();return}ei++;paint()},340)};
 const oldModel=model.onchange;model.onchange=()=>{halt();ei=0;selectedEdge=null;oldModel()};
 const oldNext=$('btn-next').onclick,oldPrev=$('btn-prev').onclick; $('btn-next').onclick=()=>{halt();oldNext()};$('btn-prev').onclick=()=>{halt();oldPrev()};
 const oldPlay=$('btn-play').onclick;$('btn-play').onclick=()=>{halt();scope.value='all';paint();oldPlay()};
 const oldReset=$('reset').onclick;$('reset').onclick=()=>{halt();ei=0;selectedEdge=null;oldReset()};
 window.cartography={...window.cartography,draw,setStep,loadData,flowDomain:domain,flowValue:(k)=>valueAt(trajectory(),stepIndex,k,mode.value,delta.value),flowEvents:events};
 draw();
})();
