/* Deterministic scene/encoding functions; no DOM, no report mutation. */
function buildFlowDomain(positive,scale){
 const p=positive.filter(x=>Number.isFinite(x)&&x>0).sort((a,b)=>a-b);
 const q=f=>p[Math.max(0,Math.floor((p.length-1)*f))]||0,max=q(1),cap=scale==='full'?max:q(.98),k=q(.1)||1;
 const clipped=p.filter(v=>v>cap).length;
 return {max,cap,k,scale,positiveCount:p.length,clippedCount:clipped,clippedFraction:p.length?clipped/p.length:0};
}
function flowFraction(v,d){
 if(!d.cap||v===null||!Number.isFinite(v)||v===0)return 0;
 const logRatio=x=>{const t=x/d.k;return Number.isFinite(t)?Math.log1p(t):Math.log(x)-Math.log(d.k)};
 return Math.pow(Math.max(0,Math.min(1,logRatio(Math.abs(v))/logRatio(d.cap))),1.45)
}
function nodeRadius(degree,n){return n>250?Math.min(2.5,1.15+.30*Math.log1p(degree)):n>80?Math.min(3.7,1.75+.40*Math.log1p(degree)):Math.min(4.8,2.4+.55*Math.log1p(degree))}

function projectPoint(p,yaw,pitch){
 const [x,y,z]=p,a=x*Math.cos(yaw)-y*Math.sin(yaw),b=x*Math.sin(yaw)+y*Math.cos(yaw);
 return [a,z*Math.cos(pitch)-b*Math.sin(pitch),b*Math.cos(pitch)+z*Math.sin(pitch)]
}
function curveGeometry(Q,a,b,layered,r){
 const [x1,y1]=Q[a],[x2,y2]=Q[b],dist=Math.hypot(x2-x1,y2-y1)||1,tx=x2-(x2-x1)*r/dist,ty=y2-(y2-y1)*r/dist,bend=layered?Math.min(190,Math.abs(y2-y1)*.33):0;
 return {start:a===b?[x1,y1-r]:[x1,y1],end:a===b?[x1,y1+r]:[tx,ty],controls:a===b?[[x1+25,y1-30],[x1+25,y1+30]]:[[(x1+x2)/2-bend,(y1+y2)/2]],path:a===b?'M '+x1+' '+(y1-r)+' C '+(x1+25)+' '+(y1-30)+' '+(x1+25)+' '+(y1+30)+' '+x1+' '+(y1+r):'M '+x1+' '+y1+' Q '+((x1+x2)/2-bend)+' '+((y1+y2)/2)+' '+tx+' '+ty,endpoints:a===b?[[x1,y1-r],[x1,y1+r]]:[[x1,y1],[tx,ty]]}
}
function presentationState(seconds,period,stepCount,eventCount){
 const t=((seconds%period)+period)%period,u=t/period,turn=2*Math.PI*u;
 return {yaw:.23+.72*Math.sin(turn),pitch:.08+.18*Math.sin(turn+.6),zoom:1+.12*(1-Math.cos(turn)),observation:Math.min(stepCount-1,Math.floor(u*stepCount)),event:Math.min(Math.max(0,eventCount-1),Math.floor((u*stepCount%1)*eventCount))};
}
