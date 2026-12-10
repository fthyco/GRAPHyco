
'use strict';
const $=id=>document.getElementById(id), NS='http://www.w3.org/2000/svg';
const svg=$('atlas'), model=$('model'), layout=$('layout');
let DATA={architectures:{},step_trajectories:{}}, keys=[], cache=null, stepIndex=0, timer=null;
let flowTimer=null,flowEventIndex=0,flowDomains=new Map(),selectedEdgeKey=null,scene=null;
const liveStarted=new Set(), MAX_LIVE=256, own=(o,k)=>o!=null&&Object.prototype.hasOwnProperty.call(o,k);
const finite=v=>typeof v==='number'&&Number.isFinite(v)?v:null;
const object=v=>v&&typeof v==='object'&&!Array.isArray(v)?v:{};
const lookup=(o,k)=>own(o,k)?o[k]:undefined;
const arch=()=>lookup(DATA.architectures,keys[+model.value])||{};
const trajectory=()=>lookup(DATA.step_trajectories,keys[+model.value])||[];
const step=()=>trajectory()[stepIndex]||null;
function record(nid){
 const s=step(),a=arch();return s?lookup(s.nodes||s.node_records,nid):lookup(a.nodes||a.node_records,nid)
}
function measurement(rec,flat,nested,alias){
 if(!rec)return null;
 const r=rec.metrics||rec;
 if(own(r,'observed')&&own(r.observed,flat)&&r.observed[flat]!==true)return null;
 if(own(r,flat)){
  const v=finite(r[flat]);
  // Old flat trajectories encoded missing observations as zero; do not invent certainty.
  return v===0&&!own(r.observed,flat)?null:v
 }
 if(alias&&own(r,alias))return finite(r[alias]);
 return finite(r[nested]?.rms)
}
function flowSeries(){const t=trajectory();return t.length?t:[arch()]}
function flowKind(row){const c=row?.flow_contract||DATA.flow_contract||{};if(c.schema==='graphyco.measured-edge-flow.v1'&&c.capture_mode==='isolated_eval_fx_replay')return 'replay';if(c.weights&&c.training_observations&&c.probe_observations)return 'archived';return 'legacy'}
function flowRaw(row,key,mode){
 const g=row?.static_graph||arch().static_graph;
 if(g?.provenance?.graph_kind!=='fx_symbolic_trace')return null;
 const kind=flowKind(row);
 if(kind!=='legacy'){const r=lookup(row?.edge_flow,key);return r?.observed?.[mode]===true?finite(r[mode+'_rms']):null}
 if(mode!=='backward')return null;
 const r=lookup(row?.edges,key);
 if(typeof r==='number')return finite(r);
 return r?.non_finite_fraction>0?null:finite(r?.rms);
}
function sameComparison(a,b,key,mode){
 const kind=flowKind(a);if(kind!==flowKind(b)||kind==='legacy')return false;
 const ar=lookup(a?.edge_flow,key),br=lookup(b?.edge_flow,key);
 if(!ar||!br||JSON.stringify(ar.shape)!==JSON.stringify(br.shape)||ar.numel!==br.numel)return false;
 if(kind==='replay'){
  const ac=a.flow_contract,bc=b.flow_contract;
  return !!ac?.comparison_id&&ac.comparison_id===bc?.comparison_id&&ac.dtype===bc.dtype&&ac.input_sha256===bc.input_sha256&&JSON.stringify(ac.input_shape)===JSON.stringify(bc.input_shape)&&JSON.stringify(ar.port_ids)===JSON.stringify(br.port_ids)
 }
 // Historical demo delta describes observations in one recorded series; it
 // is not a model-only change for varying training batches.
 return kind==='archived'
}
function flowValue(key,mode,comparison='absolute',index=stepIndex){
 const t=flowSeries(),row=t[index]||t[0],v=flowRaw(row,key,mode);
 if(v===null||comparison==='absolute')return v;
 const baseline=t[comparison==='first'?0:Math.max(0,index-1)];
 if(!sameComparison(row,baseline,key,mode))return null;
 const base=flowRaw(baseline,key,mode);return base===null?null:finite(v-base)
}
// Domains are fixed for the loaded observation series, not the current view.
function flowDomain(mode,comparison,scale=$('flow-scale').value){
 const key=JSON.stringify([graph().name,mode,comparison,scale]);
 if(flowDomains.has(key))return flowDomains.get(key);
 const positive=[],t=flowSeries();
 for(let i=0;i<t.length;i++){
  const row=t[i],keys=Object.keys(row.edge_flow||row.edges||{});
  for(const edge of keys){const v=flowValue(edge,mode,comparison,i);if(v!==null&&Number.isFinite(v)&&Math.abs(v)>0)positive.push(Math.abs(v))}
 }
 const d=buildFlowDomain(positive,scale);flowDomains.set(key,d);return d
}
function eventWeights(events){
 const scope=$('flow-scope').value;if(scope==='all'||!events.length)return null;
 const weights=new Map(),trail=scope==='sweep'?[1,.48,.22,.10,.045]:[1];
 for(let j=0;j<trail.length;j++)for(const key of events[flowEventIndex-j]||[])if(!weights.has(key))weights.set(key,trail[j]);
 return weights
}
function eventFactor(weights,key){return weights?(weights.get(key)??.018):1}
function paintNodeEmphasis(el,z,eventMode){
 const x=el.dataset.cx,y=el.dataset.cy,scale=1+.24*z,base=Number(el.dataset.baseOpacity);
 el.setAttribute('transform',`translate(${x} ${y}) scale(${scale}) translate(${-Number(x)} ${-Number(y)})`);
 el.setAttribute('opacity',base*(eventMode?.20+.80*Math.sqrt(z):1));
 el.setAttribute('stroke-width',Number(el.dataset.baseStroke)+.44*z);
 el.dataset.incidentEmphasis=String(z);
}

function flowEvents(){const m=$('flow-mode').value;if($('flow-delta').value!=='absolute'||!['forward','backward'].includes(m))return [];const row=step()||arch();return flowKind(row)==='legacy'?[]:Array.isArray(row.flow_events?.[m])?row.flow_events[m]:[]}
function stopFlow(){if(flowTimer!==null)clearInterval(flowTimer);flowTimer=null;$('flow-play').textContent='▶ Event'}
function syncFlowControls(){
 const mode=$('flow-mode').value,delta=$('flow-delta').value,events=flowEvents(),eventMode=$('flow-scope').value!=='all'&&events.length>0;
 flowEventIndex=Math.min(flowEventIndex,Math.max(0,events.length-1));
 $('flow-delta').hidden=mode==='structure'||flowKind(step()||arch())==='legacy'||flowSeries().length<2;
 $('flow-scope').hidden=!events.length;$('flow-event').hidden=$('flow-play').hidden=!eventMode;$('flow-event').max=Math.max(0,events.length-1);$('flow-event').value=flowEventIndex;
}
function viewportWidth(){return Math.max(320,Math.min(2400,(svg.clientWidth/Math.max(1,svg.clientHeight))*H))}
function updateFlowUI(){
 const mode=$('flow-mode').value,delta=$('flow-delta').value,events=flowEvents(),eventMode=$('flow-scope').value!=='all'&&events.length>0;
 const status=$('flow-status');status.hidden=mode==='structure';if(mode==='structure')return;
 const d=flowDomain(mode,delta),kind=flowKind(step()||arch()),observed=svg.querySelectorAll('[data-flow-available="true"]').length,all=graph().edges.length;
 status.textContent=(kind==='replay'?'Isolated diagnostic replay':kind==='archived'?'Archived paired diagnostic / training observations':'Legacy backward-only telemetry')+' · '+observed+'/'+all+' observed · fixed '+(d.scale==='full'?'full max':'q98 cap')+' '+Number(d.cap.toPrecision(4))+' (max '+Number(d.max.toPrecision(4))+') · '+d.clippedCount+'/'+d.positiveCount+' positive series values saturated above cap'+(delta==='absolute'?' · dashed base: unavailable':' · signed delta: solid +, dashed −; incomparable: unavailable')+(eventMode?' · '+($('flow-scope').value==='sweep'?'recorded sweep':'event')+' '+(flowEventIndex+1)+'/'+events.length+' (order only)':'');
}
function renderFlow(d,base,overlay,defs,focusNodes,edgeGeometry,retained){
 const mode=$('flow-mode').value,delta=$('flow-delta').value;
 const paths=retained.paths,rows=retained.rows,gradients=retained.gradients;
 if(mode==='structure'){
  if(retained.mode&&retained.mode!=='structure')for(const path of paths){path.removeAttribute('data-flow-available');path.removeAttribute('data-flow-value');path.removeAttribute('stroke-dasharray');path.setAttribute('opacity',path.dataset.structuralOpacity);path.setAttribute('marker-end',path.dataset.structuralMarker)}
  overlay.replaceChildren();retained.mode=mode;return null
 }
 const domain=flowDomain(mode,delta),events=flowEvents(),weights=eventWeights(events),eventMode=weights!==null,active=new Set(events[flowEventIndex]||[]),strength=Array(d.nodes.length).fill(0),directional=mode!=='contribution'&&delta==='absolute';
 if(directional&&!retained.profile){const profile=element('linearGradient',{id:'flow-ink-profile'},defs);for(const [offset,alpha] of [[0,.22],[.15,.29],[.35,.44],[.5,.62],[.65,.8],[.85,.96],[1,1]])element('stop',{offset,'stop-color':palette.ink,'stop-opacity':alpha},profile);retained.profile=profile}
 const switched=retained.mode!==mode||retained.delta!==delta;retained.mode=mode;retained.delta=delta;
 for(let i=0;i<paths.length;i++){
  const path=paths[i],[a,b]=d.edges[i],key=d.nodes[a]+'->'+d.nodes[b],v=flowValue(key,mode,delta),inside=!focusNodes||focusNodes.has(a)||focusNodes.has(b);
  const unavailable=v===null;
  path.setAttribute('data-flow-available',String(!unavailable));path.setAttribute('opacity',inside?unavailable?.24:.075:.018);path.setAttribute('stroke-dasharray',unavailable?'2 4':'none');path.setAttribute('marker-end','none');
  if(unavailable)path.removeAttribute('data-flow-value');else path.setAttribute('data-flow-value',String(v));
  let el=rows[i];if(unavailable||v===0){if(el?.parentNode)el.remove();continue}
  const z=flowFraction(v,domain),full=(.035+.93*z)*(inside?1:.045),factor=eventFactor(weights,key),opacity=full*factor,emphasis=z*factor*(inside?1:.045);
  strength[a]=Math.max(strength[a],emphasis);strength[b]=Math.max(strength[b],emphasis);
  let stroke=palette.ink;
  if(directional){
   const geometry=edgeGeometry[i],start=geometry[mode==='backward'?1:0],end=geometry[mode==='backward'?0:1],id='flow-'+i;
   let gradient=gradients[i];if(!gradient){gradient=element('linearGradient',{id,gradientUnits:'userSpaceOnUse'},defs);gradient.setAttribute('href','#flow-ink-profile');gradient.setAttributeNS('http://www.w3.org/1999/xlink','xlink:href','#flow-ink-profile');gradients[i]=gradient}
   if(gradient.dataset.direction!==mode){for(const [k,v] of Object.entries({x1:start[0],y1:start[1],x2:end[0],y2:end[1]}))gradient.setAttribute(k,v);gradient.dataset.direction=mode}
   stroke='url(#'+id+')'
  }
  if(!el){el=element('path',{d:path.getAttribute('d'),fill:'none','stroke-linecap':'round','stroke-linejoin':'round','data-flow-edge':key,'data-source-index':a,'data-target-index':b,'pointer-events':'none'},overlay);rows[i]=el}else if(!el.parentNode)overlay.append(el);
  for(const [k,val] of Object.entries({stroke,'stroke-width':.28+(d.nodes.length>250?2.0:2.65)*z,'stroke-dasharray':v<0?'5 2':'none',opacity,'data-flow-value':v,'data-current':String(eventMode&&active.has(key)),'data-full-opacity':full,'data-strength':z*(inside?1:.045),'data-visual-saturated':String(Math.abs(v)>domain.cap)}))el.setAttribute(k,String(val));
 }
 return {strength,eventMode};
}
function paintFlowEvents(){
 syncFlowControls();if(viewportWidth()!==W){draw(false);return}
 const events=flowEvents(),active=new Set(events[flowEventIndex]||[]),weights=eventWeights(events),eventMode=weights!==null,strength=Array(graph().nodes.length).fill(0);
 for(const e of svg.querySelectorAll('[data-flow-edge]')){const factor=eventFactor(weights,e.dataset.flowEdge),z=Number(e.dataset.strength)*factor,a=Number(e.dataset.sourceIndex),b=Number(e.dataset.targetIndex);e.dataset.current=String(eventMode&&active.has(e.dataset.flowEdge));e.setAttribute('opacity',Number(e.dataset.fullOpacity)*factor);strength[a]=Math.max(strength[a],z);strength[b]=Math.max(strength[b],z)}
 if($('flow-mode').value!=='structure')for(const el of svg.querySelectorAll('[data-node]'))paintNodeEmphasis(el,strength[Number(el.dataset.nodeIndex)]||0,eventMode);
 updateFlowUI()
}
function scopedEvaluation(kind){
 const s=step(),a=arch(),key=kind+'_evaluation';
 if(s&&own(s,key))return {value:object(s[key]),scope:'Observation '+fvalue(s.step)};
 if(kind==='static'&&s?.static_graph)return {value:{},scope:'Unavailable for changed topology'};
 return {value:object(a[key]),scope:s?'Report-level (not current observation)':'Report-level'};
}
function metric(nid,mode){
 const r=record(nid),se=scopedEvaluation('static').value,de=scopedEvaluation('dynamic').value;
 if(mode==='gradient')return measurement(r,'grad_rms','activation_gradient');
 if(mode==='activation')return measurement(r,'act_rms','activation','activation_rms');
 if(mode==='param')return measurement(r,'param_grad_rms','parameter_gradient');
 if(mode==='sensitivity'){
  if(r&&own(r,'ratio_grad_act')){const v=finite(r.ratio_grad_act);return v===0&&!own(r.observed,'ratio_grad_act')&&step()&&!own(r,'activation')?null:r.observed?.ratio_grad_act===false?null:v}
  if(r?.metrics){const g=measurement(r,'grad_rms','activation_gradient'),x=measurement(r,'act_rms','activation','activation_rms');return g!==null&&x!==null&&x>=0?g/(x+1e-8):null}
  return null
 }
 if(mode==='topology')return finite(lookup(se.perturbation_profile,nid));
 if(mode==='stability')return finite(lookup(de.temporal,nid)?.cv);
 if(mode==='type'){const v=lookup(de.correspondence?.node_categories,nid);return ['Type I','Type II','Type III','Type IV'].includes(v)?v:null}
 return null
}
function fvalue(v){return v===null||v===undefined?'N/A':typeof v==='number'?(Number.isFinite(v)?String(v):'N/A'):typeof v==='object'?JSON.stringify(v):String(v)}
function addValue(parent,label,v){const row=document.createElement('div');row.className='value-row';const l=document.createElement('span'),r=document.createElement('span');l.textContent=label;r.textContent=fvalue(v);row.append(l,r);parent.append(row)}
function currentRaw(){return step()?.static_graph||arch().static_graph||{nodes:{},edges:[]}}
// SCC condensation gives a deterministic layer for every node, even for cyclic input.
function graphData(){
 const raw=currentRaw();if(cache&&cache.raw===raw&&cache.name===(keys[+model.value]||''))return cache.d;
 const nodes=Object.keys(object(raw.nodes)).sort(),idx=new Map(nodes.map((n,i)=>[n,i]));
 const details=nodes.map(n=>raw.nodes[n]||{}),edgeDetails=Array.isArray(raw.edges)?raw.edges:[];
 const edges=edgeDetails.map(e=>{if(!idx.has(e.source)||!idx.has(e.target))throw Error('Invalid edge endpoint');return [idx.get(e.source),idx.get(e.target)]});
 // Reuse geometry across observations with identical ordered structural identities.
 // Raw metadata may change even when the drawable topology does not.
 const previous=cache?.name===(keys[+model.value]||'')?cache.d:null,kind=raw.provenance?.graph_kind||'unknown';
 if(previous&&previous.kind===kind&&previous.origin.edge_semantics===raw.provenance?.edge_semantics&&previous.nodes.length===nodes.length&&previous.edges.length===edges.length&&nodes.every((id,i)=>id===previous.nodes[i]&&details[i].purpose===previous.details[i].purpose)&&edges.every(([a,b],i)=>a===previous.edges[i][0]&&b===previous.edges[i][1]&&edgeDetails[i].edge_type===previous.edgeDetails[i].edge_type)){
  previous.details=details;previous.edgeDetails=edgeDetails;previous.origin=raw.provenance||{};cache={raw,name:previous.name,d:previous};return previous
 }
 const n=nodes.length,adj=Array.from({length:n},()=>[]),rev=Array.from({length:n},()=>[]);
 for(const [u,v] of edges){adj[u].push(v);rev[v].push(u)}
 const seen=new Set(),order=[];
 for(let v=0;v<n;v++){if(seen.has(v))continue;seen.add(v);const stack=[[v,0]];while(stack.length){const top=stack[stack.length-1],w=adj[top[0]][top[1]++];if(w===undefined){order.push(top[0]);stack.pop()}else if(!seen.has(w)){seen.add(w);stack.push([w,0])}}}
 const comp=Array(n).fill(-1),sizes=[];
 for(const v of order.reverse()){if(comp[v]>=0)continue;const id=sizes.length,stack=[v];comp[v]=id;let count=0;while(stack.length){const u=stack.pop();count++;for(const w of rev[u])if(comp[w]<0){comp[w]=id;stack.push(w)}}sizes.push(count)}
 const dag=sizes.map(()=>new Set()),indeg=sizes.map(()=>0),dep=sizes.map(()=>0);
 for(const [u,v] of edges){const a=comp[u],b=comp[v];if(a!==b&&!dag[a].has(b)){dag[a].add(b);indeg[b]++}}
 const queue=indeg.map((k,i)=>k===0?i:-1).filter(i=>i>=0);
 for(let i=0;i<queue.length;i++)for(const b of dag[queue[i]]){dep[b]=Math.max(dep[b],dep[queue[i]]+1);if(--indeg[b]===0)queue.push(b)}
 const d={name:keys[+model.value]||'',id:keys[+model.value]||'graph',nodes,details,edges,edgeDetails,depth:comp.map(i=>dep[i]),cyclic:sizes.some(x=>x>1)||edges.some(([u,v])=>u===v),kind:raw.provenance?.graph_kind||'unknown',origin:raw.provenance||{},positions:Object.create(null)};
 cache={raw,name:d.name,d};return d
}
// Seeded, bounded deterministic force placement. Sampling for larger graphs
// affects coordinates only; every original edge remains in the render.
function force(d,dim){
 const n=d.nodes.length;if(!n)return [];
 let seed=42;const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
 const p=d.nodes.map(()=>Array.from({length:dim},()=>rand()*2-1)),k=Math.pow(1/Math.max(n,1),1/dim);
 const samples=Math.min(n-1,128);
 for(let t=0;t<60;t++){
  const f=p.map(()=>Array(dim).fill(0));
  for(let i=0;i<n;i++)for(let j=1;j<=samples;j++){const b=(i+Math.max(1,Math.floor(j*(n-1)/Math.max(samples,1))))%n;if(b===i)continue;const dif=p[i].map((v,a)=>v-p[b][a]),dist=Math.max(.001,Math.hypot(...dif));for(let a=0;a<dim;a++)f[i][a]+=dif[a]*k*k/(dist*dist)*n/Math.max(samples,1)}
  for(const [i,j] of d.edges){if(i===j)continue;const dif=p[i].map((v,a)=>v-p[j][a]),dist=Math.max(.001,Math.hypot(...dif));for(let a=0;a<dim;a++){const v=dif[a]*dist/k;f[i][a]-=v;f[j][a]+=v}}
  const temp=.13*(1-t/60);for(let i=0;i<n;i++){const norm=Math.max(.000001,Math.hypot(...f[i]));for(let a=0;a<dim;a++)p[i][a]+=f[i][a]/norm*Math.min(norm,temp)}
 }
 const mean=Array.from({length:dim},(_,a)=>p.reduce((s,v)=>s+v[a],0)/n);let m=0;for(const v of p)for(let a=0;a<dim;a++){v[a]-=mean[a];m=Math.max(m,Math.abs(v[a]))}return p.map(v=>v.map(x=>x/(m||1)))
}
function stop(){if(timer!==null)clearInterval(timer);timer=null;$('btn-play').textContent='▶'}
function stepUI(){const t=trajectory(),s=step();$('playback').hidden=!t.length;$('step-slider').max=Math.max(0,t.length-1);$('step-slider').value=stepIndex;$('step-display').textContent=s?'t='+fvalue(s.step)+(finite(s.loss)!==null?' · L='+fvalue(s.loss):''):''}
function setStep(i){
 const t=trajectory(),selectedId=graph().nodes[selected],before=new Map([...svg.querySelectorAll('[data-flow-edge]')].map(e=>[e.dataset.flowEdge,{opacity:getComputedStyle(e).opacity,width:e.getAttribute('stroke-width')}]));
 stopFlow();flowEventIndex=0;stepIndex=Math.max(0,Math.min(t.length-1,i));selected=graph().nodes.indexOf(selectedId);stepUI();draw(false);meta(graph(),degree(graph()));
 if(!matchMedia('(prefers-reduced-motion: reduce)').matches)for(const e of svg.querySelectorAll('[data-flow-edge]')){const old=before.get(e.dataset.flowEdge);if(old)e.animate([{opacity:old.opacity,strokeWidth:old.width},{opacity:e.getAttribute('opacity'),strokeWidth:e.getAttribute('stroke-width')}],{duration:300,easing:'ease-in-out'})}
 if(selected>=0)inspectNode(selected);else if(selectedEdgeKey){const d=graph(),idx=d.edges.findIndex(([a,b])=>d.nodes[a]+'->'+d.nodes[b]===selectedEdgeKey);if(idx>=0)inspectEdge(idx,false);else selectedEdgeKey=null}
}
function validateReport(data){
 if(!data||typeof data.architectures!=='object'||Array.isArray(data.architectures)||data.architectures===null)throw Error('Expected GRAPHyco architectures object');
 const validGraph=g=>{if(!g||typeof g!=='object'||!g.nodes||typeof g.nodes!=='object'||Array.isArray(g.nodes)||!Array.isArray(g.edges))throw Error('Invalid graph');const ids=new Set(Object.keys(g.nodes));for(const e of g.edges)if(!e||!ids.has(e.source)||!ids.has(e.target))throw Error('Invalid edge endpoint')};
 for(const [name,a] of Object.entries(data.architectures)){if(!a||typeof a!=='object'||Array.isArray(a))throw Error('Invalid architecture');if(a.static_graph)validGraph(a.static_graph);const t=lookup(data.step_trajectories,name);if(t!==undefined&&!Array.isArray(t))throw Error('Invalid trajectory');for(const o of t||[]){if(!o||typeof o!=='object')throw Error('Invalid observation');if(o.static_graph)validGraph(o.static_graph)}}
}
function loadData(data){
 validateReport(data);setCinema(false);
 stop();stopFlow();flowDomains.clear();selectedEdgeKey=null;$('flow-mode').value='structure';$('flow-delta').value='absolute';$('flow-scope').value='all';DATA=data;keys=Object.keys(data.architectures);cache=null;liveStarted.clear();model.replaceChildren();
 keys.forEach((name,i)=>{const opt = document.createElement('option');opt.value=i;opt.textContent = name;model.append(opt)});
 const params=new URLSearchParams(location.search),requested=keys.indexOf(params.get('arch'));if(requested>=0)model.value=requested;
 const mode=params.get('mode');if([...$('metric').options].some(o=>o.value===mode))$('metric').value=mode;
 stepIndex=0;const s=Number(params.get('step'));if(Number.isSafeInteger(s)&&s>0)stepIndex=Math.min(s-1,Math.max(0,trajectory().length-1));
 stepUI();reset();$('empty').hidden=keys.length>0&&graph().nodes.length>0;$('empty').textContent=keys.length?'No extracted graph in this report.':'Open a GRAPHyco JSON report to begin.';
}

let W=840;const H=790;
const media=matchMedia('(prefers-color-scheme: dark)');
const colors={light:{paper:'#faf9f6',ink:'#252525',muted:'#747474',edge:'#626262',guide:'#b8b8b8',leader:'#9a9a9a',focus:'#202020'},dark:{paper:'#151515',ink:'#e2e2e2',muted:'#aaaaaa',edge:'#adadad',guide:'#535353',leader:'#777777',focus:'#f2f2f2'}};
let palette=colors.light;
function setTheme(){const mode=$('theme').value;const effective=mode==='system'?(media.matches?'dark':'light'):mode;document.documentElement.dataset.theme=effective;palette=colors[effective];draw(false)}
function openPanel(value){$('panel').hidden=!value;$('info').setAttribute('aria-expanded',String(value))}

let yaw=.23,pitch=.08,zoom=1,panX=0,panY=0,selected=-1,drag=null,wasDrag=false;
function element(tag,attrs={},parent=svg){const n=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,String(v)));parent.appendChild(n);return n}
function txt(x,y,s,attrs={},parent=svg){const n=element('text',{x,y,fill:palette.muted,'font-family':'monospace','font-size':9,...attrs},parent);n.textContent=s;return n}
function fmt(n){return Number(n).toLocaleString('en-US')}
function degree(d){const k=Array(d.nodes.length).fill(0);d.edges.forEach(([a,b])=>{k[a]++;k[b]++});return k}
function arc(d){
 const max=Math.max(...d.depth,1), groups=new Map(), out=Array(d.nodes.length);
 d.depth.forEach((z,i)=>{if(!groups.has(z))groups.set(z,[]);groups.get(z).push(i)});
 for(const [dep,ids] of groups){
  ids.sort((a,b)=>d.nodes[a]<d.nodes[b]?-1:d.nodes[a]>d.nodes[b]?1:0);
  const t=dep/max, base=.92*Math.sin(Math.PI*t);
  ids.forEach((i,j)=>{const f=ids.length===1?0:2*j/(ids.length-1)-1;const span=Math.min(.78,.14*Math.sqrt(ids.length));out[i]=[base+.12*f,span*f,1-2*t]})
 }
 return out
}
function radial(d){
 const n=d.nodes.length;if(!n)return [];if(n===1)return [[0,0,0]];
 const order=d.nodes.map((_,i)=>i).sort((a,b)=>d.depth[a]-d.depth[b]||a-b),out=Array(n);
 order.forEach((i,j)=>{const t=2*Math.PI*j/n-Math.PI/2;out[i]=[Math.cos(t),0,Math.sin(t)]});return out
}
function positions(d,m){if(m==='Layered'||m==='Radial Atlas'){if(!d.positions[m])d.positions[m]=m==='Layered'?arc(d):radial(d);return d.positions[m]}if(!d.positions[m]){const p=force(d,m==='Hybrid'?2:3),md=Math.max(1,...d.depth);d.positions[m]=m==='Hybrid'?p.map((v,i)=>[v[0],v[1],1-2*d.depth[i]/md]):p}return d.positions[m]}
function projection(p){return projectPoint(p,yaw,pitch)}
function graph(){return graphData()}
function focusSet(d){const mode=$('focus-mode').value;if(mode==='depth'){const start=Number($('depth-start').value);return new Set(d.depth.flatMap((v,i)=>v>=start&&v<start+12?[i]:[]))}if(mode==='neighbors'&&selected>=0){const ids=new Set([selected]);for(const [a,b] of d.edges){if(a===selected)ids.add(b);if(b===selected)ids.add(a)}return ids}return null}
function searchNodes(){const q=$('node-search').value.trim().toLowerCase(),r=$('search-results');r.replaceChildren();if(!q){selected=-1;draw(false);inspectNode(-1);return}const d=graph();const matches=d.nodes.map((n,i)=>[n,i]).filter(([n,i])=>n.toLowerCase().includes(q)||String(d.details[i].name||'').toLowerCase().includes(q));for(const [n,i] of matches.slice(0,20)){const b=document.createElement('button');b.type='button';b.textContent=n;b.onclick=()=>choose(i);r.append(b)}if(!matches.length)r.textContent='No matching node.'}
function choose(i){selectedEdgeKey=null;selected=i;openPanel(true);draw(false);inspectNode(i)}
// Render Python-computed metrics with their full original values and explicit scope.
function analysisRows(){
 const a=arch(),se=scopedEvaluation('static'),de=scopedEvaluation('dynamic');
 const g=currentRaw(),reportScope=step()?'Report-level (not current observation)':'Report-level';
 const groups=[
 ['Structure',se.scope,se.value],
 ['Graph metadata','Selected topology',{capacity_vector:g.capacity_vector,phase:g.phase,structural_debt:g.structural_debt,provenance:g.provenance}],
 ['Reference metrics',reportScope,a.reference_metrics],
 ['Summary aliases',reportScope,a.summary],
 ['Gradient concentration',de.scope,de.value.bottleneck],
 ['Activation-gradient alignment',de.scope,de.value.alignment],
 ['Topology-gradient correspondence',de.scope,de.value.correspondence],
 ['Gradient anomalies',de.scope,de.value.anomalies],
 ['Edge attenuation',de.scope,de.value.attenuation??(step()?.dynamic_evaluation?null:a.attenuation)],
 ['Temporal stability',de.scope,de.value.temporal],
 ['Observation policy',de.scope,de.value.policy??(Object.keys(de.value).length?{gradient_policy:'legacy_zero_fill (historical default; policy not serialized)'}:null)],
 ['Coverage',de.scope,de.value.coverage],
 ['Metric populations',de.scope,de.value.metric_populations],
 ['Node identities',de.scope,de.value.observations],
 ['Structural ablation (legacy single-root reachability loss)',reportScope,lookup(DATA.ablation_validation,graph().name)]
 ];
 return groups.map(([label,scope,value])=>({label,scope,value:value??null}));
}
const analysisLabels={graph_density:'Directed Edge-Count Density (fixed-point SCALE=10000)',connectivity_coherence:'Incident-Edge Uniformity (fixed-point SCALE=10000)',topological_bottleneck_ratio:'Degree-Concentration Proxy (fixed-point SCALE=10000)',structural_perturbation_resilience:'Structural Cost Proxy (fixed-point SCALE=10000)',density:'Directed Edge-Count Density',coherence:'Incident-Edge Uniformity',topological_bottleneck:'Degree-Concentration Proxy',resilience:'Structural Cost Proxy',grad_bottleneck_gmax:'Gradient-RMS Concentration',bottleneck_node:'Peak Gradient-RMS Node',mean_stability_cv:'Mean Temporal Gradient CV'};
function analysisValue(parent,key,value){
 if(value!==null&&typeof value==='object'){
  const d=document.createElement('details'),summary=document.createElement('summary'),pre=document.createElement('pre');
  summary.textContent=(analysisLabels[key]||key)+' ('+Object.keys(value).length+' entries)';
  // Exact serialized payload, including nulls and unrounded numeric values.
  pre.textContent=JSON.stringify(value,null,2);d.append(summary,pre);parent.append(d);
 }else addValue(parent,analysisLabels[key]||key,value);
}
function renderAnalysis(){
 const panel=$('summary');panel.replaceChildren();
 for(const group of analysisRows()){
  const section=document.createElement('details'),heading=document.createElement('summary'),scope=document.createElement('p');
  heading.textContent=group.label;scope.textContent=group.scope;scope.className='key';section.append(heading,scope);
  if(group.value===null||Object.keys(object(group.value)).length===0)addValue(section,'Availability',group.value===null?'N/A':'No recorded entries');
  else for(const [key,value] of Object.entries(group.value))analysisValue(section,key,value);
  panel.append(section);
 }
}
function inspectEdge(i,redraw=true){
 const d=graph(),pair=d.edges[i];if(!pair)return;
 const [a,b]=pair,k=d.nodes[a]+'->'+d.nodes[b],info=$('inspect'),row=step(),legacy=row?lookup(row.edges,k):lookup(arch().edges,k);
 selected=-1;selectedEdgeKey=k;openPanel(true);if(redraw)draw(false);info.replaceChildren();
 const title=document.createElement('b');title.textContent=d.nodes[a]+' → '+d.nodes[b];info.append(title);
 addValue(info,'Edge type',d.edgeDetails[i]?.edge_type);
 addValue(info,'Graph semantics',d.origin.edge_semantics||d.kind);
 addValue(info,'Backward RMS (legacy)',d.kind==='fx_symbolic_trace'?(finite(legacy)??finite(legacy?.rms)):null);
 addValue(info,'Observation',row?.step);
 const dyn=scopedEvaluation('dynamic');addValue(info,'Attenuation ('+dyn.scope+')',lookup(dyn.value.attenuation??(row?.dynamic_evaluation?null:arch().attenuation),k)??null);
 const measured=lookup((row||arch()).edge_flow,k);
 for(const m of ['forward','backward','contribution'])addValue(info,m+' RMS',flowRaw(row||arch(),k,m));
 if($('flow-mode').value!=='structure'){const mode=$('flow-mode').value,delta=$('flow-delta').value,d=flowDomain(mode,delta),v=flowValue(k,mode,delta);addValue(info,'Visual scale',d.scale==='full'?'Fixed full maximum':'Fixed q98 contrast');addValue(info,'Visual cap',d.cap);addValue(info,'Above visual cap',v===null?null:Math.abs(v)>d.cap)}
 addValue(info,'Capture mode',flowKind(row||arch()));addValue(info,'Measured shape',measured?.shape??null);addValue(info,'Measured status',measured?.status??null);addValue(info,'Aggregation',measured?.aggregation??null);
 if($('flow-mode').value!=='structure'&&$('flow-delta').value!=='absolute')addValue(info,'Signed difference',flowValue(k,$('flow-mode').value,$('flow-delta').value));
 const ports=(row||arch()).edge_ports;addValue(info,'Port records',measured?.port_ids?.map(id=>lookup(ports,id))??null);
}
function temporalPlot(parent,nid){
 const rows=trajectory(),series=rows.map((r,i)=>({step:finite(r.step),index:i,record:lookup(r.nodes||r.node_records,nid)}));
 if(!series.length)return;
 const axes=[['Activation','act_rms','activation','activation_rms'],['Gradient','grad_rms','activation_gradient'],['Parameter gradient','param_grad_rms','parameter_gradient']];
 const validSteps=series.every((r,i)=>r.step!==null&&(i===0||r.step>series[i-1].step));
 const xs=series.map(r=>validSteps?r.step:r.index),lo=xs[0],hi=xs.at(-1),W=240,H=100;
 const title=document.createElement('p');title.className='key';title.textContent=validSteps?'Telemetry by recorded step':'Telemetry by observation index (step labels not strictly increasing)';parent.append(title);
 for(const [label,flat,nested,alias] of axes){
  const values=series.map(r=>measurement(r.record,flat,nested,alias)),observed=values.filter(v=>v!==null);
  if(!observed.length)continue;
  const max=Math.max(0,...observed),min=Math.min(0,...observed),span=max-min||1;
  const svg=element('svg',{viewBox:'0 0 240 100',width:'100%',role:'img','aria-label':label+' trajectory','data-series':flat},parent);
  element('line',{x1:20,x2:226,y1:76,y2:76,stroke:palette.muted,'stroke-width':.5},svg);
  const points=series.map((r,i)=>({x:20+206*(hi===lo?.5:(xs[i]-lo)/(hi-lo)),y:values[i]===null?null:76-56*(values[i]-min)/span}));
  let d='',active=false;
  points.forEach((p,i)=>{if(p.y===null){active=false;return}d+=(active?' L':' M')+p.x+' '+p.y;active=true;const dot=element('circle',{cx:p.x,cy:p.y,r:2.1,fill:palette.ink,'data-step':series[i].step??'','data-index':i,'data-value':values[i]},svg);const t=element('title',{},dot);t.textContent='Step '+fvalue(series[i].step)+' · '+String(values[i])});
  element('path',{d,fill:'none',stroke:palette.ink,'stroke-width':.8},svg);txt(20,11,label,{},svg);txt(20,91,String(lo),{},svg);txt(226,91,String(hi),{'text-anchor':'end'},svg);
 }
}
function inspectNode(i){
 const d=graph(),nid=d.nodes[i],k=degree(d),info=$('inspect');info.replaceChildren();
 if(nid===undefined){info.textContent='Select a node.';return}
 const title=document.createElement('b');title.textContent=nid;info.append(title);
 const metrics=[['Purpose',d.details[i].purpose],['Depth',d.depth[i]],['Degree',k[i]],['Activation RMS',metric(nid,'activation')],['Gradient RMS',metric(nid,'gradient')],['Sensitivity',metric(nid,'sensitivity')],['Parameter gradient RMS',metric(nid,'param')],['Perturbation proxy',metric(nid,'topology')],['Temporal CV (report scope)',metric(nid,'stability')],['Type (report scope)',metric(nid,'type')],['Legacy single-root reachability loss',finite(lookup(lookup(DATA.ablation_validation,d.name),nid))]];
 for(const [name,v] of metrics)addValue(info,name,v);
 const de=scopedEvaluation('dynamic'),se=scopedEvaluation('static'),rec=record(nid);
 addValue(info,'Node telemetry (selected observation)',rec??null);
 addValue(info,'Fan balance ('+se.scope+')',lookup(se.value.fan_balance,nid)??null);
 addValue(info,'Gradient concentration ('+de.scope+')',lookup(de.value.bottleneck?.node_concentrations,nid)??null);
 addValue(info,'Identity and measurement status ('+de.scope+')',lookup(de.value.observations,nid)??null);
 addValue(info,'Temporal statistics ('+de.scope+')',lookup(de.value.temporal,nid)??null);
 const anomalies=de.value.anomalies;
 addValue(info,'Gradient anomalies ('+de.scope+')',anomalies?{vanishing:(anomalies.vanishing_nodes||[]).includes(nid),exploding:(anomalies.exploding_nodes||[]).includes(nid),status:anomalies.status??null}:null);
 temporalPlot(info,nid);
 const pre=document.createElement('pre');pre.textContent=JSON.stringify({attributes:d.details[i].attributes,active:d.details[i].active,incoming:d.edges.filter(e=>e[1]===i).map(e=>d.nodes[e[0]]),outgoing:d.edges.filter(e=>e[0]===i).map(e=>d.nodes[e[1]])},null,2);info.append(pre)
}
function meta(d,k){
 $('title').textContent=d.name||'Details';const semantic=d.kind==='module_hierarchy'?'Containment':d.kind==='fx_symbolic_trace'?'FX symbolic':'Provenance unknown';
 $('stats').replaceChildren();
 for(const [label,value,description] of [['N',fmt(d.nodes.length),'Node count'],['E',fmt(d.edges.length),'Directed edge count'],['D',fmt(Math.max(0,...d.depth)),d.cyclic?'Condensation DAG depth':'Longest-path depth in edges'],['',semantic,d.kind==='module_hierarchy'?'Module containment, not tensor dataflow':'Symbolic dependencies or unknown provenance']]){
 const span=document.createElement('span'),b=document.createElement('b');span.title=description;span.textContent=label?label+' ':'';b.textContent=value;span.append(b);$('stats').append(span)}
 $('origin').textContent=JSON.stringify(d.origin);$('semantics').textContent=(d.kind==='module_hierarchy'?'Containment, not tensor dataflow.':d.kind==='fx_symbolic_trace'?'Symbolic dependencies, not verified runtime execution.':'Unknown graph provenance.')+(d.cyclic?' Cycles use condensation DAG depth.':'');
 $('hash').textContent='';renderAnalysis();
 $('metric-note').textContent='Numeric marker fills are normalized within the selected observation; dashed outline = unavailable. Legacy flat zero without observation metadata is ambiguous. Type, CV and perturbation use their declared evaluation scope. Report-level metrics are not current observations.';
 if(selected<0)$('inspect').textContent='Select a node.';
 $('empty').hidden=d.nodes.length>0;
}
function updateNodeVisual(el,d,i,k,mode,values,maxValue,emphasis){
 const value=values[i];el.removeAttribute('stroke-dasharray');el.removeAttribute('data-metric');el.removeAttribute('data-category');el.removeAttribute('fill-opacity');el.setAttribute('fill',palette.paper);
 if(mode!=='structure'){
  if(value===null)el.setAttribute('stroke-dasharray','2 2');
  else if(mode==='type'){el.setAttribute('data-metric',String(value));el.setAttribute('fill',palette.ink);el.setAttribute('fill-opacity',({'Type I':.9,'Type II':.35,'Type III':.65,'Type IV':.1}[value]??.1));el.setAttribute('stroke-dasharray',({'Type I':'none','Type II':'1 2','Type III':'4 2','Type IV':'2 1 1 1'}[value]));el.setAttribute('data-category',value)}
  else{el.setAttribute('data-metric',String(value));el.setAttribute('fill',palette.ink);el.setAttribute('fill-opacity',String(maxValue?Math.min(1,Math.abs(value)/maxValue):0))}
 }
 if(emphasis)paintNodeEmphasis(el,emphasis.strength[i],emphasis.eventMode);
 else{el.removeAttribute('transform');el.removeAttribute('data-incident-emphasis');el.setAttribute('stroke-width',el.dataset.baseStroke);el.setAttribute('opacity',el.dataset.baseOpacity)}
 let t=el.firstElementChild;if(!t)t=element('title',{},el);t.textContent=d.nodes[i]+' · degree '+k[i]+' · depth '+d.depth[i]+(mode==='structure'?'':' · '+fvalue(value));
}
function projectScene(d,m){
 const P=positions(d,m).map(projection);
 const xmin=Math.min(...P.map(v=>v[0])),xmax=Math.max(...P.map(v=>v[0])),ymin=Math.min(...P.map(v=>v[1])),ymax=Math.max(...P.map(v=>v[1]));
 const scale=Math.min((W*.72)/Math.max(.1,xmax-xmin),(H*.87)/Math.max(.1,ymax-ymin))*zoom, cx=(xmax+xmin)/2,cy=(ymax+ymin)/2;
 const screen=(x,y)=>[W/2+panX+(x-cx)*scale,H/2+panY-(y-cy)*scale];
 const Q=P.map(([x,y])=>screen(x,y));
 return {P,Q,screen}
}
function draw(refresh=true){
 // Toolbar visibility changes can resize the canvas. Commit controls before reading geometry.
 syncFlowControls();W=viewportWidth();svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
 const d=graph(),m=layout.value,layered=m==='Layered',n=d.nodes.length,md=Math.max(...d.depth,1),staticKey=JSON.stringify([W,m,selected,$('focus-mode').value,$('depth-start').value,$('labels').checked,$('arrows').checked,document.documentElement.dataset.theme]),cameraKey=JSON.stringify([yaw,pitch,zoom,panX,panY]),sceneKey=staticKey+cameraKey;const k=scene?.d===d?scene.k:degree(d);
 if(!n){scene=null;svg.replaceChildren();element('rect',{width:W,height:H,fill:palette.paper});updateFlowUI();if(refresh)meta(d,k);return}
 const focusNodes=focusSet(d);$('depth-start').max=Math.max(0,...d.depth);const mode=$('metric').value,values=d.nodes.map(nid=>metric(nid,mode)),maxValue=values.reduce((m,v)=>typeof v==='number'?Math.max(m,Math.abs(v)):m,0);
 if(scene?.d===d&&scene.key===sceneKey){const r=scene,emphasis=renderFlow(d,r.eg,r.fg,r.defs,focusNodes,r.edgeGeometry,r.retained);for(let i=0;i<n;i++)updateNodeVisual(r.nodeEls[i],d,i,k,mode,values,maxValue,emphasis);updateFlowUI();if(refresh)meta(d,k);return}
 const {P,Q,screen}=projectScene(d,m);
 // Annotation layout and selection halo can require a rebuild. Otherwise
 // keep edge/node identity, and update coordinates and gradient endpoints.
 if(scene?.d===d&&scene.staticKey===staticKey&&!$('labels').checked&&selected<0){
  const r=scene;
  for(let i=0;i<d.edges.length;i++){const [a,b]=d.edges[i],g=curveGeometry(Q,a,b,layered,nodeRadius(k[b],n));r.edgeGeometry[i]=g.endpoints;r.retained.paths[i].setAttribute('d',g.path);const overlay=r.retained.rows[i];if(overlay)overlay.setAttribute('d',g.path);const gradient=r.retained.gradients[i];if(gradient){const direction=gradient.dataset.direction,start=g.endpoints[direction==='backward'?1:0],end=g.endpoints[direction==='backward'?0:1];for(const [key,value] of Object.entries({x1:start[0],y1:start[1],x2:end[0],y2:end[1]}))gradient.setAttribute(key,value)}}
  for(let i=0;i<n;i++){const el=r.nodeEls[i],[x,y]=Q[i],radius=nodeRadius(k[i],n);el.dataset.cx=x;el.dataset.cy=y;if(el.tagName==='circle'){el.setAttribute('cx',x);el.setAttribute('cy',y)}else if(el.tagName==='rect'){el.setAttribute('x',x-radius);el.setAttribute('y',y-radius)}else el.setAttribute('d','M'+x+' '+(y-radius*1.2)+' L'+(x+radius*1.2)+' '+y+' L'+x+' '+(y+radius*1.2)+' L'+(x-radius*1.2)+' '+y+' Z')}
  // Depth sorting is deterministic. Reappend existing glyphs, not replacements.
  const order=[...d.nodes.keys()].sort((a,b)=>P[a][2]-P[b][2]||a-b);for(const i of order)r.ng.append(r.nodeEls[i]);
  const emphasis=renderFlow(d,r.eg,r.fg,r.defs,focusNodes,r.edgeGeometry,r.retained);
  for(let i=0;i<n;i++)updateNodeVisual(r.nodeEls[i],d,i,k,mode,values,maxValue,emphasis);
  r.key=sceneKey;updateFlowUI();if(refresh)meta(d,k);return
 }
 const frame=document.createDocumentFragment(),edgeGeometry=[],nodeEls=[],retained={paths:[],rows:[],gradients:[],mode:null,delta:null,profile:null};element('rect',{width:W,height:H,fill:palette.paper},frame);const defs=element('defs',{},frame);const marker=element('marker',{id:'arrow',markerWidth:4,markerHeight:4,refX:3,refY:2,orient:'auto',markerUnits:'userSpaceOnUse'},defs);element('path',{d:'M0 0 L4 2 L0 4',fill:'none',stroke:palette.edge,'stroke-width':.65},marker);

 const guides=element('g',{'aria-label':'Depth annotation guides'},frame), eg=element('g',{'aria-label':'Directed edges'},frame), fg=element('g',{'aria-label':'Measured continuous lines'},frame), ng=element('g',{'aria-label':'Graph nodes'},frame), lg=element('g',{'aria-label':'Node annotations'},frame);
 if(layered&&$('labels').checked){
  const step=Math.max(1,Math.ceil(md/12));
  for(let dep=0;dep<=md;dep+=step){const v=projection([.92*Math.sin(Math.PI*dep/md),0,1-2*dep/md]);const [x,y]=screen(v[0],v[1]);element('line',{x1:54,y1:y,x2:x-8,y2:y,stroke:palette.guide,'stroke-width':.45,'stroke-dasharray':'2 5'},guides);txt(26,y+3,'D'+String(dep).padStart(3,'0'),{'font-size':8},guides)}
 }
 d.edges.forEach(([a,b],i)=>{const g=curveGeometry(Q,a,b,layered,nodeRadius(k[b],n)),path=g.path;edgeGeometry[i]=g.endpoints;const focus=selected>=0&&(a===selected||b===selected);const edgeEl=element('path',{d:path,fill:'none',stroke:focus?palette.focus:palette.edge,'stroke-width':focus?1.05:n>250?.43:n>60?.62:.78,'stroke-linecap':'round','stroke-linejoin':'round',opacity:focusNodes&&!focusNodes.has(a)&&!focusNodes.has(b)?.025:focus?.8:n>250?.23:n>60?.35:.52,'marker-end':$('arrows').checked?'url(#arrow)':'none','data-edge':i,'data-source':d.nodes[a],'data-target':d.nodes[b]},eg);retained.paths[i]=edgeEl;edgeEl.dataset.structuralOpacity=edgeEl.getAttribute('opacity');edgeEl.dataset.structuralMarker=edgeEl.getAttribute('marker-end');edgeEl.style.cursor='pointer';edgeEl.addEventListener('click',e=>{if(!wasDrag){e.stopPropagation();inspectEdge(i)}});const title=element('title',{},edgeEl);title.textContent=d.nodes[a]+' → '+d.nodes[b]});
 const emphasis=renderFlow(d,eg,fg,defs,focusNodes,edgeGeometry,retained);
 const ordering=[...d.nodes.keys()].sort((a,b)=>P[a][2]-P[b][2]||a-b);
 ordering.forEach(i=>{const [x,y]=Q[i],purpose=d.details[i].purpose,r=nodeRadius(k[i],n),baseOpacity=focusNodes&&!focusNodes.has(i)?.15:1,baseStroke=n>250?.55:.72,attr={fill:palette.paper,stroke:palette.ink,'stroke-width':baseStroke,'stroke-linejoin':'round','data-node':d.nodes[i],'data-node-index':i,'data-cx':x,'data-cy':y,'data-base-stroke':baseStroke,'data-base-opacity':baseOpacity,class:'nodeitem'+(selected===i?' selected':''),opacity:baseOpacity};if(selected===i)element('circle',{cx:x,cy:y,r:r+2.7,fill:'none',stroke:palette.ink,'stroke-opacity':.32,'stroke-width':.8,'pointer-events':'none'},ng);let el;if(purpose==='placeholder'||purpose==='output')el=element('path',{...attr,d:'M'+x+' '+(y-r*1.2)+' L'+(x+r*1.2)+' '+y+' L'+x+' '+(y+r*1.2)+' L'+(x-r*1.2)+' '+y+' Z'},ng);else if(d.kind!=='module_hierarchy'&&purpose!=='call_module')el=element('rect',{...attr,x:x-r,y:y-r,width:2*r,height:2*r,rx:Math.min(1.2,r*.38),ry:Math.min(1.2,r*.38)},ng);else el=element('circle',{...attr,cx:x,cy:y,r},ng);nodeEls[i]=el;updateNodeVisual(el,d,i,k,mode,values,maxValue,emphasis);el.addEventListener('click',e=>{if(!wasDrag){e.stopPropagation();choose(i)}})});
 if($('labels').checked){
  let ids=n<=28?[...d.nodes.keys()]:[0,n-1,...[...d.nodes.keys()].sort((a,b)=>k[b]-k[a]||a-b).slice(0,10),...Array.from({length:9},(_,j)=>Math.round(j*(n-1)/8))];ids=[...new Set(ids)].sort((a,b)=>Q[a][1]-Q[b][1]||a-b);
  let last=45;ids.forEach(i=>{const [x,y]=Q[i],ly=Math.max(y,last+12);last=ly;const lx=Math.min(W-118,Math.max(x+25,W*.76));if(ly>754)return;element('path',{d:'M '+(x+5)+' '+y+' L '+(lx-8)+' '+ly+' H '+lx,fill:'none',stroke:palette.leader,'stroke-width':.55},lg);txt(lx+4,ly+3,d.nodes[i].length>24?d.nodes[i].slice(0,23)+'…':d.nodes[i],{'font-size':8,fill:palette.muted},lg)})
 }

 svg.replaceChildren(frame);scene={d,k,key:sceneKey,staticKey,eg,fg,ng,defs,edgeGeometry,nodeEls,retained};updateFlowUI();
 if(refresh)meta(d,k)
}


/* Canvas2D cinematic prototype. No independent measurement or graph extraction.
   Visual style is copied from the same SVG scene at each observation boundary.
   Geometry and event weights are shared. Scientific inspection remains SVG. */
let cinemaBackend='svg',canvasSnapshot=null,canvasLast=null,cinemaGL=null;
function cinemaCanvas(){return document.getElementById('cinema-canvas')}
function hideCinemaCanvas(){cinemaCanvas().hidden=true;$('cinema-webgl').hidden=true;svg.style.visibility='';canvasSnapshot=null;canvasLast=null}
function setCinemaBackend(value){
 if(!['svg','canvas','webgl'].includes(value))throw Error('Unknown presentation backend');
 cinemaBackend=value;canvasSnapshot=null;canvasLast=null;hideCinemaCanvas();
 $('cinema-backend').textContent=value==='canvas'?'Canvas 2D':value==='webgl'?'WebGL2 (experimental)':'SVG';
 if(document.documentElement.classList.contains('cinema'))seekCinema(cinemaTime,cinemaPeriod);
 return cinemaBackend;
}
function snapshotCanvasScene(){
 const d=graph(),r=scene;
 const edges=r.retained.paths.map((base,i)=>{
  const o=r.retained.rows[i],has=!!o?.parentNode,[a,b]=d.edges[i];
  return {a,b,key:d.nodes[a]+'->'+d.nodes[b],baseWidth:Number(base.getAttribute('stroke-width')),baseOpacity:Number(base.getAttribute('opacity')),baseStroke:base.getAttribute('stroke'),baseDash:base.getAttribute('stroke-dasharray'),available:base.dataset.flowAvailable??null,value:base.hasAttribute('data-flow-value')?Number(base.dataset.flowValue):null,overlay:has?{width:Number(o.getAttribute('stroke-width')),full:Number(o.dataset.fullOpacity),strength:Number(o.dataset.strength),dash:o.getAttribute('stroke-dasharray'),direction:o.getAttribute('stroke').startsWith('url(')?$('flow-mode').value:null,saturated:o.dataset.visualSaturated==='true'}:null}
 });
 const nodes=r.nodeEls.map((el,i)=>({id:d.nodes[i],i,shape:el.tagName.toLowerCase(),radius:nodeRadius(r.k[i],d.nodes.length),fill:el.getAttribute('fill'),fillAlpha:el.hasAttribute('fill-opacity')?Number(el.getAttribute('fill-opacity')):1,stroke:el.getAttribute('stroke'),baseStroke:Number(el.dataset.baseStroke),baseOpacity:Number(el.dataset.baseOpacity),dash:el.getAttribute('stroke-dasharray'),metric:el.dataset.metric??null}));
 return {d,edges,nodes,mode:$('flow-mode').value,delta:$('flow-delta').value,scale:$('flow-scale').value,paper:palette.paper,ink:palette.ink,layout:layout.value};
}
function canvasDash(ctx,s){ctx.setLineDash(s&&s!=='none'?s.trim().split(/\s+/).map(Number):[])}
function canvasInk(hex,alpha){const n=parseInt(hex.slice(1),16);return 'rgba('+((n>>16)&255)+','+((n>>8)&255)+','+(n&255)+','+alpha+')'}
function paintCinemaCanvas(){
 const isGL=cinemaBackend==='webgl',c=isGL?$('cinema-webgl'):cinemaCanvas(),ctx=isGL?null:c.getContext('2d',{alpha:false});
 if(isGL&&!cinemaGL)cinemaGL=new CinemaGL(c);if(!isGL&&!ctx)throw Error('Canvas 2D unavailable');
 syncFlowControls();W=viewportWidth();
 const d=graph(),row=step()||arch(),signature=JSON.stringify([stepIndex,$('flow-mode').value,$('flow-delta').value,$('flow-scale').value,layout.value,$('focus-mode').value,$('depth-start').value,document.documentElement.dataset.theme]);
 // Capture the same raw values and encodings from SVG only when state changes.
 if(!canvasSnapshot||canvasSnapshot.d!==d||canvasSnapshot.row!==row||canvasSnapshot.signature!==signature){
  draw(false);
  if(!scene?.nodeEls?.length){hideCinemaCanvas();return false}
  canvasSnapshot={...snapshotCanvasScene(),row,signature};
 }
 const r=canvasSnapshot,{P,Q}=projectScene(d,r.layout),weights=eventWeights(flowEvents()),active=new Set(flowEvents()[flowEventIndex]||[]),eventMode=weights!==null;
 const ratio=Math.min(2,window.devicePixelRatio||1),w=Math.max(1,Math.round(svg.clientWidth*ratio)),h=Math.max(1,Math.round(svg.clientHeight*ratio));
 if(isGL)cinemaGL.begin(w,h,W,H,r.paper);else{if(c.width!==w||c.height!==h){c.width=w;c.height=h}
 const scale=Math.min(w/W,h/H);
 ctx.setTransform(1,0,0,1,0,0);ctx.globalAlpha=1;ctx.fillStyle=r.paper;ctx.fillRect(0,0,w,h);
 ctx.setTransform(scale,0,0,scale,(w-W*scale)/2,(h-H*scale)/2);ctx.lineCap='round';ctx.lineJoin='round';}
 const geometries=r.edges.map(e=>curveGeometry(Q,e.a,e.b,r.layout==='Layered',r.nodes[e.b].radius));
 const paths=isGL?null:geometries.map(g=>new Path2D(g.path)),strength=new Float64Array(r.nodes.length),edgeState=[];
 for(let i=0;i<r.edges.length;i++){const e=r.edges[i];if(isGL)cinemaGL.ribbon(geometries[i],e.baseWidth,e.baseStroke,e.baseOpacity,e.baseDash,null);else{ctx.globalAlpha=e.baseOpacity;ctx.strokeStyle=e.baseStroke;ctx.lineWidth=e.baseWidth;canvasDash(ctx,e.baseDash);ctx.stroke(paths[i])}}
 for(let i=0;i<r.edges.length;i++){
  const e=r.edges[i],o=e.overlay,g=geometries[i],factor=eventFactor(weights,e.key);
  let opacity=null;
  if(o){
   opacity=o.full*factor;const z=o.strength*factor;strength[e.a]=Math.max(strength[e.a],z);strength[e.b]=Math.max(strength[e.b],z);
   if(isGL)cinemaGL.ribbon(g,o.width,r.ink,opacity,o.dash,o.direction);else{ctx.globalAlpha=opacity;ctx.lineWidth=o.width;canvasDash(ctx,o.dash);let stroke=r.ink;
   if(o.direction){const a=g.endpoints[o.direction==='backward'?1:0],b=g.endpoints[o.direction==='backward'?0:1];if(a[0]!==b[0]||a[1]!==b[1]){stroke=ctx.createLinearGradient(...a,...b);for(const [p,k] of [[0,.22],[.15,.29],[.35,.44],[.5,.62],[.65,.8],[.85,.96],[1,1]])stroke.addColorStop(p,canvasInk(r.ink,k))}}
   ctx.strokeStyle=stroke;ctx.stroke(paths[i]);}
  }
  edgeState.push({key:e.key,available:e.available,value:e.value,path:g.path,endpoints:g.endpoints,opacity,width:o?.width??null,direction:o?.direction??null,saturated:o?.saturated??false,current:!!o&&eventMode&&active.has(e.key)});
 }
 const order=[...r.nodes.keys()].sort((a,b)=>P[a][2]-P[b][2]||a-b),nodeState=[];
 for(const i of order){
  const n=r.nodes[i],[x,y]=Q[i],z=strength[i],radius=n.radius*(1+.24*z),opacity=n.baseOpacity*(eventMode?.20+.80*Math.sqrt(z):1);
  if(isGL)cinemaGL.glyph(n,x,y,radius,opacity,z);else{ctx.beginPath();
  if(n.shape==='circle')ctx.arc(x,y,radius,0,2*Math.PI);
  else if(n.shape==='rect'){const rounding=Math.min(1.2,n.radius*.38)*(1+.24*z);if(ctx.roundRect)ctx.roundRect(x-radius,y-radius,2*radius,2*radius,rounding);else ctx.rect(x-radius,y-radius,2*radius,2*radius)}
  else{const q=radius*1.2;ctx.moveTo(x,y-q);ctx.lineTo(x+q,y);ctx.lineTo(x,y+q);ctx.lineTo(x-q,y);ctx.closePath()}
  ctx.globalAlpha=opacity*n.fillAlpha;ctx.fillStyle=n.fill;ctx.fill();ctx.globalAlpha=opacity;ctx.strokeStyle=n.stroke;ctx.lineWidth=(n.baseStroke+.44*z)*(1+.24*z);canvasDash(ctx,n.dash);ctx.stroke();}
  nodeState.push({id:n.id,shape:n.shape,x,y,metric:n.metric,emphasis:z});
 }
 if(isGL)cinemaGL.finish();else{ctx.globalAlpha=1;ctx.setLineDash([])}c.hidden=false;svg.style.visibility='hidden';
 canvasLast={edges:edgeState,nodes:nodeState,mode:r.mode,delta:r.delta,domain:r.mode==='structure'?null:flowDomain(r.mode,r.delta)};
 return true;
}
function cinemaSurface(){return !$('cinema-webgl').hidden?'#cinema-webgl':!cinemaCanvas().hidden?'#cinema-canvas':'#atlas'}
function cinemaEvidence(){return canvasLast}

let cinemaFrame=null,cinemaOrigin=null,cinemaTime=0,cinemaPeriod=16,cinemaSnapshot=null;
function cinemaStop(){if(cinemaFrame!==null)cancelAnimationFrame(cinemaFrame);cinemaFrame=null;cinemaOrigin=null;$('cinema-play').textContent='Play'}
function setCinema(on){
 if(on===document.documentElement.classList.contains('cinema'))return;
 cinemaStop();stop();stopFlow();hideCinemaCanvas();
 if(on){cinemaSnapshot={labels:$('labels').checked,arrows:$('arrows').checked,scope:$('flow-scope').value,selected,selectedEdgeKey,panel:!$('panel').hidden};$('labels').checked=false;$('arrows').checked=false;selected=-1;selectedEdgeKey=null;openPanel(false)}
 else if(cinemaSnapshot){$('labels').checked=cinemaSnapshot.labels;$('arrows').checked=cinemaSnapshot.arrows;$('flow-scope').value=cinemaSnapshot.scope;selected=cinemaSnapshot.selected;selectedEdgeKey=cinemaSnapshot.selectedEdgeKey;openPanel(cinemaSnapshot.panel);cinemaSnapshot=null}
 document.documentElement.classList.toggle('cinema',on);$('cinema-controls').hidden=!on;draw(false)
}
function seekCinema(seconds,period=16){
 if(!Number.isFinite(seconds)||!Number.isFinite(period)||period<=0)throw Error('Invalid presentation time');
 cinemaTime=seconds;cinemaPeriod=period;
 const t=trajectory(),count=Math.max(1,t.length),state=presentationState(seconds,period,count,0);
 if(t.length&&state.observation!==stepIndex){stepIndex=state.observation;flowEventIndex=0;stepUI()}
 const events=flowEvents(),p=presentationState(seconds,period,count,events.length);
 // Incomparable deltas have no event playback. Only actual recorded groups.
 if(events.length){$('flow-scope').value='sweep';flowEventIndex=p.event}else{$('flow-scope').value='all';flowEventIndex=0}
 yaw=p.yaw;pitch=p.pitch;zoom=p.zoom;panX=0;panY=0;
 if(cinemaBackend!=='svg'&&document.documentElement.classList.contains('cinema')){try{if(!paintCinemaCanvas())draw(false)}catch(e){console.warn('Canvas presentation fallback',e);cinemaBackend='svg';$('cinema-backend').textContent='SVG';hideCinemaCanvas();draw(false)}}else{hideCinemaCanvas();draw(false)}
 return {time:seconds,observation:step()?.step??null,event:events.length?flowEventIndex:null,events:events.length,yaw,pitch,zoom,mode:$('flow-mode').value}
}
function cinemaPlay(){
 if(cinemaFrame!==null){cinemaStop();return}
 if(matchMedia('(prefers-reduced-motion: reduce)').matches)return;
 const tick=now=>{if(cinemaOrigin===null)cinemaOrigin=now-cinemaTime*1000;seekCinema((now-cinemaOrigin)/1000,cinemaPeriod);cinemaFrame=requestAnimationFrame(tick)};
 $('cinema-play').textContent='Pause';cinemaFrame=requestAnimationFrame(tick)
}
$('cinema').onclick=()=>setCinema(true);$('cinema-exit').onclick=()=>setCinema(false);$('cinema-play').onclick=cinemaPlay;$('cinema-backend').onclick=()=>setCinemaBackend(cinemaBackend==='svg'?'canvas':cinemaBackend==='canvas'?'webgl':'svg');for(const c of [cinemaCanvas(),$('cinema-webgl')])c.addEventListener('pointerdown',()=>{cinemaStop();setCinemaBackend('svg')});$('cinema-webgl').addEventListener('webglcontextlost',e=>{e.preventDefault();cinemaGL=null;cinemaStop();setCinemaBackend('svg')});

function reset(){cinemaStop();stopFlow();flowEventIndex=0;selectedEdgeKey=null;yaw=.23;pitch=.08;zoom=1;panX=0;panY=0;selected=-1;$('node-search').value='';$('search-results').replaceChildren();$('focus-mode').value='all';$('depth-control').hidden=true;$('depth-start').value=0;openPanel(false);draw()}
model.onchange=()=>{stop();stopFlow();$('flow-delta').value='absolute';$('flow-scope').value='all';stepIndex=0;stepUI();reset()};layout.onchange=()=>draw(false);$('node-search').oninput=searchNodes;$('focus-mode').onchange=()=>{$('depth-control').hidden=$('focus-mode').value!=='depth';draw(false)};$('depth-start').oninput=()=>draw(false);
$('metric').onchange=()=>{draw(false);if(selected>=0)inspectNode(selected)};
$('flow-mode').onchange=()=>{stop();stopFlow();flowEventIndex=0;$('flow-delta').value='absolute';$('flow-scope').value='all';$('metric').value=$('flow-mode').value==='forward'?'activation':$('flow-mode').value==='backward'?'gradient':'structure';draw(false)};
$('flow-delta').onchange=()=>{stopFlow();$('flow-scope').value='all';flowEventIndex=0;draw(false)};
$('flow-scale').onchange=()=>{draw(false);if(selectedEdgeKey){const d=graph(),idx=d.edges.findIndex(([a,b])=>d.nodes[a]+'->'+d.nodes[b]===selectedEdgeKey);if(idx>=0)inspectEdge(idx,false)}};
$('flow-scope').onchange=()=>{stop();stopFlow();paintFlowEvents()};
$('flow-event').oninput=()=>{stop();stopFlow();flowEventIndex=Number($('flow-event').value);paintFlowEvents()};
$('flow-play').onclick=()=>{if(flowTimer!==null){stopFlow();return}stop();const events=flowEvents();if(!events.length)return;if($('flow-scope').value==='all')$('flow-scope').value='sweep';if(flowEventIndex>=events.length-1)flowEventIndex=0;paintFlowEvents();$('flow-play').textContent='Ⅱ Event';flowTimer=setInterval(()=>{if(flowEventIndex>=events.length-1){stopFlow();return}flowEventIndex++;paintFlowEvents()},Math.max(70,Math.min(300,Math.round(16000/events.length))))};
$('step-slider').oninput=()=>{stop();setStep(Number($('step-slider').value))};
$('btn-prev').onclick=()=>{stop();setStep(stepIndex-1)};$('btn-next').onclick=()=>{stop();setStep(stepIndex+1)};
$('btn-play').onclick=()=>{stopFlow();$('flow-scope').value='all';paintFlowEvents();if(timer!==null){stop();return}if(trajectory().length<2)return;$('btn-play').textContent='Ⅱ';timer=setInterval(()=>setStep((stepIndex+1)%trajectory().length),750)};
$('load').onclick=()=>$('json-input').click();$('json-input').onchange=async()=>{const file=$('json-input').files[0];if(!file)return;try{loadData(JSON.parse(await file.text()))}catch(e){$('empty').hidden=false;$('empty').textContent='Invalid report: '+e.message}finally{$('json-input').value=''}};
window.injectLiveTelemetry=(stepNum,loss,nodeRecords,summary)=>{
 const name=keys[+model.value];if(name===undefined)return;
 if(!DATA.step_trajectories)DATA.step_trajectories=Object.create(null);
 if(!liveStarted.has(name)){flowDomains.clear();Object.defineProperty(DATA.step_trajectories,name,{value:[],writable:true,enumerable:true,configurable:true});liveStarted.add(name);stepIndex=0}
 const t=trajectory(),atEnd=stepIndex>=t.length-1;
 const next={step:stepNum,loss:finite(loss),nodes:object(nodeRecords)};
 if(t.length&&t[t.length-1].step===stepNum)t[t.length-1]=next;else t.push(next);
 if(t.length>MAX_LIVE){const removed=t.length-MAX_LIVE;t.splice(0,removed);stepIndex=Math.max(0,stepIndex-removed)}
 if(summary&&typeof summary==='object')arch().summary={...arch().summary,...summary};
 if(atEnd)stepIndex=t.length-1;stepUI();draw(false);meta(graph(),degree(graph()));if(selected>=0)inspectNode(selected)
};$('reset').onclick=reset;$('arrows').onchange=()=>draw(false);$('labels').onchange=()=>draw(false);
svg.addEventListener('pointerdown',e=>{cinemaStop();if(!cinemaCanvas().hidden)setCinemaBackend('svg');drag={x:e.clientX,y:e.clientY};wasDrag=false});
window.addEventListener('pointermove',e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)>2){wasDrag=true;yaw+=dx*.009;pitch+=dy*.009;drag={x:e.clientX,y:e.clientY};draw(false)}});
window.addEventListener('pointerup',()=>{drag=null;setTimeout(()=>wasDrag=false,0)});
// Scale around the pointer in SVG user coordinates, including CSS scaling and letterboxing.
svg.addEventListener('wheel',e=>{
 cinemaStop();if(!cinemaCanvas().hidden)setCinemaBackend('svg');e.preventDefault();
 const matrix=svg.getScreenCTM();if(!matrix)return;
 const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(matrix.inverse());
 const delta=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?svg.clientHeight:1);
 const next=Math.max(.55,Math.min(3,zoom*Math.exp(-delta*.001)));
 if(next===zoom)return;
 const ratio=next/zoom;
 panX=ratio*panX+(1-ratio)*(p.x-W/2);
 panY=ratio*panY+(1-ratio)*(p.y-H/2);
 zoom=next;draw(false);
},{passive:false});
$('export').onclick=()=>{const blob=new Blob([new XMLSerializer().serializeToString(svg)],{type:'image/svg+xml'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=graph().id+'-'+layout.value+'.svg';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
function downloadWorkspace(blob,name){const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
$('export-png').onclick=async()=>{try{const source=svg.cloneNode(true);source.setAttribute('width',String(W));source.setAttribute('height',String(H));const image=new Image();image.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(new XMLSerializer().serializeToString(source));await image.decode();const c=document.createElement('canvas');c.width=Math.ceil(W*2);c.height=H*2;c.getContext('2d').drawImage(image,0,0,c.width,c.height);const blob=await new Promise(resolve=>c.toBlob(resolve,'image/png'));if(!blob)throw Error('PNG encoding failed');downloadWorkspace(blob,graph().id+'.png')}catch(e){$('search-results').textContent='Export failed: '+e.message}};
$('export-html').onclick=()=>{try{const root=document.documentElement.cloneNode(true);root.querySelector('#atlas').replaceChildren();root.querySelector('#model').replaceChildren();root.querySelector('#inspect').textContent='Select a node.';root.querySelector('#search-results').replaceChildren();root.querySelector('#embedded-data').textContent=JSON.stringify(DATA).replace(/</g,'\\u003c').replace(/>/g,'\\u003e').replace(/&/g,'\\u0026');if(root.querySelector('script[src],link[rel="stylesheet"]'))throw Error('Export requires assembled Renderer HTML');downloadWorkspace(new Blob(['<!doctype html>\n'+root.outerHTML],{type:'text/html;charset=utf-8'}),graph().id+'.html')}catch(e){$('search-results').textContent='Export failed: '+e.message}};
$('fullscreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}catch(e){$('search-results').textContent='Fullscreen unavailable: '+e.message}};
$('info').onclick=()=>openPanel($('panel').hidden);$('close').onclick=()=>openPanel(false);
document.addEventListener('keydown',e=>{if(e.key==='Escape'){if(document.documentElement.classList.contains('cinema'))setCinema(false);else openPanel(false)}});
$('theme').onchange=()=>{try{localStorage.setItem('graphyco-theme',$('theme').value)}catch(e){}setTheme()};
try{const saved=localStorage.getItem('graphyco-theme');if(['system','light','dark'].includes(saved))$('theme').value=saved}catch(e){}
media.addEventListener('change',()=>{if($('theme').value==='system')setTheme()});
window.addEventListener('resize',()=>draw(false));
// The canvas can resize without a window resize (e.g. toolbar wrapping).
if(typeof ResizeObserver!=='undefined'){const observer=new ResizeObserver(()=>{if(viewportWidth()!==W)draw(false)});observer.observe(svg)}
window.cartography={draw,positions,graph,metric,loadData,analysisRows,flowValue,flowDomain,flowEvents,setCinema,seekCinema,cinemaStop,setCinemaBackend,cinemaSurface,cinemaEvidence};setTheme();
try{const embedded=$('embedded-data').textContent.trim();if(window.__GRAPHYCO_DATA__)loadData(window.__GRAPHYCO_DATA__);else if(embedded)loadData(JSON.parse(embedded));else {loadData({architectures:{}});fetch('dynamic_flow_benchmark.json').then(r=>{if(!r.ok)throw Error('No report');return r.json()}).then(loadData).catch(()=>{})}}catch(e){$('empty').hidden=false;$('empty').textContent='Invalid report: '+e.message}
