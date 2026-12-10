/* Experimental WebGL2 cinematic rasterizer: no telemetry extraction.
   Draw shared projected curves as antialiased ribbons and shared node glyphs.
   All geometry and styles enter from the same scene snapshot as Canvas2D.
   Finite tessellation approximates SVG Beziers, not raw data. */
class CinemaGL {
 constructor(canvas){
  this.canvas=canvas;const gl=canvas.getContext('webgl2',{alpha:false,antialias:true,preserveDrawingBuffer:true});
  if(!gl)throw Error('WebGL2 unavailable');this.gl=gl;
  const vs=`#version 300 es
  precision highp float;
  in vec2 p;in vec4 rgba;in vec2 local;in vec4 shape;
  uniform vec2 resolution;
  out vec4 color;out vec2 uv;out vec4 spec;
  void main(){gl_Position=vec4(p/resolution*vec2(2.,-2.)+vec2(-1.,1.),0.,1.);color=rgba;uv=local;spec=shape;}`;
  const fs=`#version 300 es
  precision highp float;
  in vec4 color;in vec2 uv;in vec4 spec;out vec4 pixel;
  void main(){
   float a=1.;
   if(spec.x<.5){
    a=1.-smoothstep(spec.y,spec.y+spec.z,abs(uv.x));
    if(spec.w>0.){float period=spec.w==1.?6.:7.;float on=spec.w==1.?2.:5.;a*=1.-smoothstep(on-.3,on+.3,mod(uv.y,period));}
   }else{
    float d;
    if(spec.x<1.5)d=length(uv)-spec.y;
    else if(spec.x<2.5){vec2 q=abs(uv)-vec2(spec.y-spec.w);d=length(max(q,vec2(0.)))+min(max(q.x,q.y),0.)-spec.w;}
    else d=(abs(uv.x)+abs(uv.y)-spec.y)*.70710678;
    a=1.-smoothstep(-spec.z,spec.z,d);
   }
   pixel=vec4(color.rgb,color.a*a);
  }`;
  const shader=(kind,src)=>{const x=gl.createShader(kind);gl.shaderSource(x,src);gl.compileShader(x);if(!gl.getShaderParameter(x,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(x));return x};
  const p=gl.createProgram();gl.attachShader(p,shader(gl.VERTEX_SHADER,vs));gl.attachShader(p,shader(gl.FRAGMENT_SHADER,fs));gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));this.program=p;
  this.buffer=gl.createBuffer();this.vao=gl.createVertexArray();gl.bindVertexArray(this.vao);gl.bindBuffer(gl.ARRAY_BUFFER,this.buffer);
  for(const [name,n,offset] of [['p',2,0],['rgba',4,2],['local',2,6],['shape',4,8]]){const l=gl.getAttribLocation(p,name);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,n,gl.FLOAT,false,48,offset*4)}
  this.resolution=gl.getUniformLocation(p,'resolution');this.arr=new Float32Array(12*65536);this.used=0;
 }
 color(hex,alpha){const n=parseInt(hex.slice(1),16);return [(n>>16&255)/255,(n>>8&255)/255,(n&255)/255,alpha]}
 vertex(x,y,c,u,v,k,r,aa,d){if(this.used+12>this.arr.length){const a=new Float32Array(this.arr.length*2);a.set(this.arr);this.arr=a}const a=this.arr,i=this.used;a[i]=x;a[i+1]=y;a[i+2]=c[0];a[i+3]=c[1];a[i+4]=c[2];a[i+5]=c[3];a[i+6]=u;a[i+7]=v;a[i+8]=k;a[i+9]=r;a[i+10]=aa;a[i+11]=d;this.used+=12}
 begin(w,h,W,H,paper){
  const gl=this.gl;if(gl.isContextLost())throw Error('WebGL context lost');
  if(this.canvas.width!==w||this.canvas.height!==h){this.canvas.width=w;this.canvas.height=h}
  this.used=0;this.scale=Math.min(w/W,h/H);this.ox=(w-W*this.scale)/2;this.oy=(h-H*this.scale)/2;this.aa=.85/this.scale;
  gl.viewport(0,0,w,h);gl.clearColor(...this.color(paper,1));gl.clear(gl.COLOR_BUFFER_BIT);gl.useProgram(this.program);gl.bindVertexArray(this.vao);gl.uniform2f(this.resolution,w,h);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
 }
 v(x,y,c,u,v,k,r,aa,d){this.vertex(x*this.scale+this.ox,y*this.scale+this.oy,c,u,v,k,r,aa,d)}
 ribbon(g,width,hex,alpha,dash,direction){
  const a=g.start,b=g.end,c=g.controls,points=[],N=32,aa=this.aa,half=width/2,ext=half+aa;
  const base=this.color(hex,alpha),dx=b[0]-a[0],dy=b[1]-a[1],den=dx*dx+dy*dy;
  const stops=[[0,.22],[.15,.29],[.35,.44],[.5,.62],[.65,.8],[.85,.96],[1,1]];
  const gradient=(x,y)=>{if(!direction||!den)return 1;let t=Math.max(0,Math.min(1,((x-a[0])*dx+(y-a[1])*dy)/den));if(direction==='backward')t=1-t;for(let i=1;i<stops.length;i++)if(t<=stops[i][0]){const [x0,y0]=stops[i-1],[x1,y1]=stops[i];return y0+(y1-y0)*(t-x0)/(x1-x0)}return 1};
  let length=0;
  for(let i=0;i<=N;i++){const t=i/N,u=1-t,x=c.length===1?u*u*a[0]+2*u*t*c[0][0]+t*t*b[0]:u*u*u*a[0]+3*u*u*t*c[0][0]+3*u*t*t*c[1][0]+t*t*t*b[0],y=c.length===1?u*u*a[1]+2*u*t*c[0][1]+t*t*b[1]:u*u*u*a[1]+3*u*u*t*c[0][1]+3*u*t*t*c[1][1]+t*t*t*b[1];if(i)length+=Math.hypot(x-points[i-1][0],y-points[i-1][1]);points.push([x,y,length])}
  const dashCode=dash==='2 4'?1:dash==='5 2'?2:0,rows=[];
  for(let i=0;i<=N;i++){const p=points[i],l=points[Math.max(0,i-1)],r=points[Math.min(N,i+1)],dx=r[0]-l[0],dy=r[1]-l[1],n=Math.hypot(dx,dy)||1;rows.push([p[0],p[1],-dy/n*ext,dx/n*ext,p[2]])}
  const emit=(p,sign)=>{const x=p[0]+sign*p[2],y=p[1]+sign*p[3],cc=[base[0],base[1],base[2],base[3]*gradient(x,y)];this.v(x,y,cc,sign*ext,p[4],0,half,aa,dashCode)};
  for(let i=0;i<N;i++){const a=rows[i],b=rows[i+1];emit(a,-1);emit(a,1);emit(b,1);emit(a,-1);emit(b,1);emit(b,-1)}
  // Endpoint caps are additional semicircles, not overlapping full disks.
  // Dashed paths retain ribbon dash phase; their internal caps are approximate.
  if(!dashCode&&length>0)for(const i of [0,N]){const p=points[i],q=points[i===0?1:N-1],theta=Math.atan2(p[1]-q[1],p[0]-q[0]),cc=[base[0],base[1],base[2],base[3]*gradient(p[0],p[1])];for(let j=0;j<8;j++){const a=theta-Math.PI/2+Math.PI*j/8,b=theta-Math.PI/2+Math.PI*(j+1)/8;this.v(p[0],p[1],cc,0,0,0,half,aa,0);this.v(p[0]+ext*Math.cos(a),p[1]+ext*Math.sin(a),cc,ext,0,0,half,aa,0);this.v(p[0]+ext*Math.cos(b),p[1]+ext*Math.sin(b),cc,ext,0,0,half,aa,0)}}
 }
 glyph(n,x,y,r,opacity,z){
  const aa=this.aa,stroke=(n.baseStroke+.44*z)*(1+.24*z),kind=n.shape==='circle'?1:n.shape==='rect'?2:3,shapeR=kind===3?r*1.2:r,round=kind===2?Math.min(1.2,n.radius*.38)*(1+.24*z):0;
  const quad=(rad,hex,alpha)=>{const c=this.color(hex,alpha),ext=rad+aa+stroke;for(const [u,v] of [[-ext,-ext],[ext,-ext],[ext,ext],[-ext,-ext],[ext,ext],[-ext,ext]])this.v(x+u,y+v,c,u,v,kind,rad,aa,round)};
  // Filled stroke silhouette followed by the inner fill. For nonopaque
  // metric glyphs use the paper-colored fill and preserve alpha modulation.
  quad(shapeR+stroke/2,n.stroke,opacity);quad(Math.max(0,shapeR-stroke/2),n.fill,opacity*n.fillAlpha);
 }
 finish(){const gl=this.gl;gl.bindBuffer(gl.ARRAY_BUFFER,this.buffer);gl.bufferData(gl.ARRAY_BUFFER,this.arr.subarray(0,this.used),gl.DYNAMIC_DRAW);gl.drawArrays(gl.TRIANGLES,0,this.used/12)}
}
