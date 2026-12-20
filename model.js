'use strict';
const M = (() => {
  const N=64, horizon=96, tau=2*Math.PI;
  const rng = seed => () => ((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296);
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
  const actions=['Compact','Spread','Orbit','Coast'];
  function start(seed=42,count=12,mode='ring'){
    const random=rng(seed);
    const target=[random()*32-16,random()*32-16];
    const fleet=Array.from({length:count},(_,i)=>{
      const a=tau*(i+random()*.4)/count, r=4+random()*4;
      return {x:r*Math.cos(a),y:r*Math.sin(a),vx:0,vy:0,trail:[]};
    });
    const s={fleet,target,mode,t:0,cost:0,mask:new Set(),found:null,curve:[],near:0};
    observe(s);
    return s;
  }
  function observe(s){
    const {fleet,mask,t,target}=s;
    let blue=0,red=0;
    for(let i=0;i<fleet.length;i++){
      const p=fleet[i];
      for(let j=0;j<i;j++){
        const q=fleet[j], x=Math.round(p.x-q.x), y=Math.round(p.y-q.y);
        if(Math.hypot(p.x-q.x,p.y-q.y)<1)s.near++;
        if(s.mode==='ring' && (x||y) && Math.abs(x)<32 && Math.abs(y)<32){
          mask.add(2080+x+N*y);
          mask.add(2080-x-N*y);
        }
      }
      if(s.mode==='nova' && Math.hypot(p.x-target[0],p.y-target[1])<=3){
        s.found ??= t;
        if(i%2)red++; else blue++;
      }
    }
    if(s.mode==='nova')s.curve.push([blue?Math.exp(-t/19):null,
      red ? .82*(1-Math.exp(-(t+5)/15))*Math.exp(-t/68):null]);
  }
  function step(s,action){
    const nova=s.mode==='nova', lock=nova && s.found!==null;
    const moves=s.fleet.map(p=>{
      let ax=0,ay=0,n=0;
      // Gradient of local spacing utility plus velocity matching.
      for(const q of s.fleet){
        const dx=q.x-p.x,dy=q.y-p.y,d=Math.hypot(dx,dy);
        if(!d || d>12)continue;
        const gap=lock?1.15:[4,10,7,6][action];
        const f=.038*(d-gap)-.42/Math.max(.2,d*d);
        ax+=f*dx/d+.04*(q.vx-p.vx);
        ay+=f*dy/d+.04*(q.vy-p.vy);
        n++;
      }
      const x=p.x-(lock?s.target[0]:0),y=p.y-(lock?s.target[1]:0);
      const r=Math.hypot(x,y)||1;
      const radial=lock?-.5:([5,nova?18:14,11,r][action]-r)*.035;
      const spin=lock?0:[.025,.05,.25,0][action];
      const weight=lock ? .22:1;
      ax=weight*ax/Math.max(1,n)+(x*radial-y*spin)/r-.19*p.vx;
      ay=weight*ay/Math.max(1,n)+(y*radial+x*spin)/r-.19*p.vy;
      const scale=Math.max(1,Math.hypot(ax,ay)/.35);
      return [ax/scale,ay/scale];
    });
    s.fleet.forEach((p,i)=>{
      const [ax,ay]=moves[i];
      s.cost+=Math.hypot(ax,ay);
      p.trail.push([p.x,p.y]);
      if(p.trail.length>20)p.trail.shift();
      p.vx+=ax; p.vy+=ay;
      p.x+=p.vx; p.y+=p.vy;
    });
    s.t++;
    observe(s);
  }
  function state(s){
    const radius=s.fleet.reduce((v,p)=>v+Math.hypot(p.x,p.y),0)/s.fleet.length;
    return Math.floor(s.t/24)*3+(radius<7?0:radius<12?1:2);
  }
  const best=row=>row.indexOf(Math.max(...row));
  function choose(s,policy,Q){
    if(s.mode==='nova' && s.found!==null)return 0;
    if(policy==='learned')return best(Q[state(s)]);
    if(policy==='cycle')return [1,2,0,2][Math.floor(s.t/6)%4];
    return Number(policy);
  }
  function train(episodes=1200,quality=false){
    const Q=Array.from({length:12},()=>actions.map(()=>0)), random=rng(997);
    for(let e=0;e<episodes;e++){
      const s=start(e+10000);
      while(s.t<horizon){
        const row=Q[state(s)], a=random()<.08+.85*(1-e/episodes)?Math.floor(random()*4):best(row);
        const before=quality?missing(s.mask):s.mask.size, cost=s.cost, near=s.near;
        for(let k=0;k<6;k++)step(s,a);
        const reward=(quality?5000*(before-missing(s.mask)):(s.mask.size-before)/2)-1.5*(s.cost-cost)-5*(s.near-near);
        const future=s.t===horizon?0:Math.max(...Q[state(s)]);
        row[a]+=.08*(reward+.94*future-row[a]);
      }
    }
    return Q;
  }
  // Separable real / imaginary DFT, natural order, unit normalization on inverse.
  const cos=Array.from({length:N*N},(_,i)=>Math.cos(tau*i/N));
  const sin=cos.map((_,i)=>Math.sin(tau*i/N));
  function transform(re,im=new Float64Array(N*N),inverse=false){
    for(let pass=0;pass<2;pass++){
      const a=new Float64Array(N*N), b=a.slice();
      for(let j=0;j<N;j++)for(let k=0;k<N;k++){
        let x=0,y=0;
        for(let i=0;i<N;i++){
          const c=cos[i*k],d=sin[i*k]*(inverse?1:-1),z=j*N+i;
          x+=re[z]*c-im[z]*d; y+=re[z]*d+im[z]*c;
        }
        a[k*N+j]=x/(inverse?N:1); b[k*N+j]=y/(inverse?N:1);
      }
      re=a; im=b;
    }
    return [re,im];
  }
  const sky=Float64Array.from({length:N*N},(_,i)=>{
    const x=i%N-32,y=Math.floor(i/N)-32;
    return Math.exp(-.5*((Math.hypot(x,y)-16)/1.65)**2)*(1+.38*Math.cos(3*Math.atan2(y,x)+.5));
  });
  const spectrum=transform(sky);
  // Parseval: uncovered spectral power gives image RMSE without a second DFT.
  const power=spectrum[0].map((_,i)=>{
    const j=(i%N+32)%N+N*((Math.floor(i/N)+32)%N);
    return j===0?0:spectrum[0][j]**2+spectrum[1][j]**2;
  });
  const total=power.reduce((a,b)=>a+b);
  function missing(mask){
    let residual=total;
    for(const i of mask)residual-=power[i];
    return Math.sqrt(Math.max(0,residual))/(N*N);
  }
  function image(mask){
    const [a,b]=spectrum.map(channel=>channel.map((v,i)=>{
      const u=(i%N+32)%N,vv=(Math.floor(i/N)+32)%N;
      return i===0||mask.has(u+N*vv)?v:0;
    }));
    return transform(a,b,true)[0];
  }
  const error=img=>Math.sqrt(img.reduce((sum,v,i)=>sum+(v-sky[i])**2,0)/img.length);
  return {start,step,state,choose,train,image,sky,missing,error,actions,horizon,rng};
})();
if(typeof module!=='undefined')module.exports=M;
