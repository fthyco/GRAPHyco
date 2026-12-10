/* Instanced WebGL2 cinematic rasterizer.
   One instance per shared projected curve/glyph, no CPU vertex expansion.
   Curve tessellation and edge antialiasing are evaluated in GLSL.
   This backend remains experimental; SVG is the scientific fallback. */
class CinemaGL {
 constructor(canvas){
  this.canvas=canvas;
  const gl=canvas.getContext('webgl2',{alpha:false,antialias:true,preserveDrawingBuffer:true});
  if(!gl)throw Error('WebGL2 unavailable');this.gl=gl;
  const common=`#version 300 es
precision highp float;
uniform vec2 resolution,offset;
uniform float zoom,aa;
vec4 project(vec2 p){return vec4((p*zoom+offset)/resolution*vec2(2.,-2.)+vec2(-1.,1.),0.,1.);}
`;
  const ribbonVS=common+`
layout(location=0) in vec4 ends;
layout(location=1) in vec4 controls;
layout(location=2) in vec4 rgba;
layout(location=3) in vec4 params; // half-width, dash, direction, cubic
out vec4 color;out vec3 uv;out float arc;
flat out vec3 style;
vec2 pointAt(float t){
 float u=1.-t;
 return params.w>.5?u*u*u*ends.xy+3.*u*u*t*controls.xy+3.*u*t*t*controls.zw+t*t*t*ends.zw:u*u*ends.xy+2.*u*t*controls.xy+t*t*ends.zw;
}
vec2 tangentAt(float t){
 float u=1.-t;
 vec2 v=params.w>.5?3.*u*u*(controls.xy-ends.xy)+6.*u*t*(controls.zw-controls.xy)+3.*t*t*(ends.zw-controls.zw):2.*u*(controls.xy-ends.xy)+2.*t*(ends.zw-controls.xy);
 if(length(v)<.00001)v=ends.zw-ends.xy;
 if(length(v)<.00001)v=vec2(1.,0.);
 return normalize(v);
}
float grad(float t){
 t=clamp(t,0.,1.);
 if(t<.15)return mix(.22,.29,t/.15);
 if(t<.35)return mix(.29,.44,(t-.15)/.20);
 if(t<.5)return mix(.44,.62,(t-.35)/.15);
 if(t<.65)return mix(.62,.8,(t-.5)/.15);
 if(t<.85)return mix(.8,.96,(t-.65)/.20);
 return mix(.96,1.,(t-.85)/.15);
}
void main(){
 int row=gl_VertexID/2;
 float t=clamp(float(row-1)/32.,0.,1.);
 float side=(gl_VertexID%2==0)?-1.:1.;
 float ext=params.x+aa,cap=row==0?-ext:row==34?ext:0.;
 vec2 center=pointAt(t),tangent=tangentAt(t);
 vec2 p=center+vec2(-tangent.y,tangent.x)*side*ext+tangent*cap;
 vec2 chord=ends.zw-ends.xy;
 float den=dot(chord,chord);
 float g=1.;
 if(abs(params.z)>.5&&den>0.00001){
  float f=dot(p-ends.xy,chord)/den;
  g=grad(params.z<0.?1.-f:f);
 }
 color=vec4(rgba.rgb,rgba.a*g);
 uv=vec3(side*ext,cap,0.);
 // Approximate arc length for dashed edges only. Solid measured curves
 // do not pay for numerical arc integration.
 arc=0.;
 if(params.y>.5){
  vec2 prev=ends.xy;
  for(int i=1;i<=8;i++){vec2 next=pointAt(t*float(i)/8.);arc+=length(next-prev);prev=next;}
 }
 style=vec3(params.x,params.y,aa);
 gl_Position=project(p);
}`;
  const ribbonFS=`#version 300 es
precision highp float;
in vec4 color;in vec3 uv;in float arc;flat in vec3 style;out vec4 pixel;
void main(){
 float d=length(uv.xy);
 float coverage=1.-smoothstep(max(0.,style.x-style.z*.5),style.x+style.z*.5,d);
 if(style.y>.5){
  float period=style.y<1.5?6.:7.,on=style.y<1.5?2.:5.;
  coverage*=1.-smoothstep(on-.3,on+.3,mod(arc,period));
 }
 pixel=vec4(color.rgb,color.a*coverage);
}`;
  const nodeVS=common+`
layout(location=0) in vec4 geom; // center xy, radius, stroke width
layout(location=1) in vec4 fillColor;
layout(location=2) in vec4 strokeColor;
layout(location=3) in vec4 params; // shape kind, round radius, reserved, reserved
out vec2 uv;flat out vec4 fColor,sColor,spec;flat out float edgeAA;
void main(){
 int k=gl_VertexID;
 vec2 corner=vec2((k==0||k==2)?-1.:1.,k<2?-1.:1.);
 float ext=geom.z+geom.w+aa;
 uv=corner*ext;fColor=fillColor;sColor=strokeColor;spec=vec4(params.x,geom.z,geom.w,params.y);edgeAA=aa;
 gl_Position=project(geom.xy+uv);
}`;
  const nodeFS=`#version 300 es
precision highp float;
in vec2 uv;flat in vec4 fColor,sColor,spec;flat in float edgeAA;out vec4 pixel;
void main(){
 float d;
 if(spec.x<1.5)d=length(uv)-spec.y;
 else if(spec.x<2.5){vec2 q=abs(uv)-vec2(spec.y-spec.w);d=length(max(q,vec2(0.)))+min(max(q.x,q.y),0.)-spec.w;}
 else d=(abs(uv.x)+abs(uv.y)-spec.y)*.70710678;
 float outer=1.-smoothstep(spec.z*.5-edgeAA*.5,spec.z*.5+edgeAA*.5,d);
 float inner=1.-smoothstep(-spec.z*.5-edgeAA*.5,-spec.z*.5+edgeAA*.5,d);
 float fa=inner*fColor.a,sa=max(0.,outer-inner)*sColor.a,a=fa+sa;
 pixel=vec4((fColor.rgb*fa+sColor.rgb*sa)/max(a,.000001),a);
}`;
  const shader=(type,src)=>{const x=gl.createShader(type);gl.shaderSource(x,src);gl.compileShader(x);if(!gl.getShaderParameter(x,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(x));return x};
  const pipeline=(vs,fs)=>{
   const p=gl.createProgram(),v=shader(gl.VERTEX_SHADER,vs),f=shader(gl.FRAGMENT_SHADER,fs);
   gl.attachShader(p,v);gl.attachShader(p,f);gl.linkProgram(p);
   if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));
   gl.deleteShader(v);gl.deleteShader(f);
   const vao=gl.createVertexArray(),buffer=gl.createBuffer();gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
   for(let i=0;i<4;i++){gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,4,gl.FLOAT,false,64,i*16);gl.vertexAttribDivisor(i,1)}
   return {program:p,vao,buffer,uniforms:Object.fromEntries(['resolution','offset','zoom','aa'].map(n=>[n,gl.getUniformLocation(p,n)])),data:new Float32Array(16*2048),used:0,allocated:0};
  };
  this.edges=pipeline(ribbonVS,ribbonFS);this.nodes=pipeline(nodeVS,nodeFS);
  this.colors=new Map();
 }
 color(hex,alpha){let c=this.colors.get(hex);if(!c){const n=parseInt(hex.slice(1),16);c=[(n>>16&255)/255,(n>>8&255)/255,(n&255)/255];this.colors.set(hex,c)}return [c[0],c[1],c[2],alpha]}
 append(p,a,b,c,d){
  if(p.used+16>p.data.length){const next=new Float32Array(p.data.length*2);next.set(p.data);p.data=next}
  p.data.set(a,p.used);p.data.set(b,p.used+4);p.data.set(c,p.used+8);p.data.set(d,p.used+12);p.used+=16;
 }
 begin(w,h,W,H,paper){
  const gl=this.gl;if(gl.isContextLost())throw Error('WebGL context lost');
  if(this.canvas.width!==w||this.canvas.height!==h){this.canvas.width=w;this.canvas.height=h}
  this.edges.used=this.nodes.used=0;this.w=w;this.h=h;this.scale=Math.min(w/W,h/H);this.ox=(w-W*this.scale)/2;this.oy=(h-H*this.scale)/2;this.aa=.85/this.scale;
  gl.viewport(0,0,w,h);gl.clearColor(...this.color(paper,1));gl.clear(gl.COLOR_BUFFER_BIT);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
 }
 ribbon(g,width,hex,alpha,dash,direction){
  const a=g.start,b=g.end,c=g.controls,d=c[1]||c[0];
  this.append(this.edges,[...a,...b],[...c[0],...d],this.color(hex,alpha),[width/2,dash==='2 4'?1:dash==='5 2'?2:0,direction==='backward'?-1:direction==='forward'?1:0,c.length===2?1:0]);
 }
 glyph(n,x,y,r,opacity,z){
  const stroke=(n.baseStroke+.44*z)*(1+.24*z),kind=n.shape==='circle'?1:n.shape==='rect'?2:3,shapeR=kind===3?r*1.2:r,round=kind===2?Math.min(1.2,n.radius*.38)*(1+.24*z):0;
  this.append(this.nodes,[x,y,shapeR,stroke],this.color(n.fill,opacity*n.fillAlpha),this.color(n.stroke,opacity),[kind,round,0,0]);
 }
 finish(){
  const gl=this.gl;
  for(const [p,count] of [[this.edges,70],[this.nodes,4]]){
   if(!p.used)continue;gl.useProgram(p.program);gl.bindVertexArray(p.vao);gl.bindBuffer(gl.ARRAY_BUFFER,p.buffer);
   const u=p.uniforms;gl.uniform2f(u.resolution,this.w,this.h);gl.uniform2f(u.offset,this.ox,this.oy);gl.uniform1f(u.zoom,this.scale);gl.uniform1f(u.aa,this.aa);
   // Capacity reuse avoids reallocation every frame.
   if(p.allocated!==p.data.byteLength){gl.bufferData(gl.ARRAY_BUFFER,p.data.byteLength,gl.DYNAMIC_DRAW);p.allocated=p.data.byteLength}
   gl.bufferSubData(gl.ARRAY_BUFFER,0,p.data.subarray(0,p.used));
   gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,count,p.used/16);
  }
 }
 diagnostics(){return {edge_instances:this.edges.used/16,node_instances:this.nodes.used/16,uploaded_bytes:(this.edges.used+this.nodes.used)*4,curve_vertices:70,backend:'instanced-shader'}}
}
