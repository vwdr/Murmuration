'use strict';
const $=id=>document.getElementById(id);
const f=$('field').getContext('2d'), d=$('data').getContext('2d');
const mint='#80efcf', peach='#ffab84', blue='#79baff';
let s,mode,action,running,last=0;
function circle(c,x,y,r,color){
  c.fillStyle=color;c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fill();
}
function line(c,x,y,X,Y,color,width=1){
  c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(x,y);c.lineTo(X,Y);c.stroke();
}
function label(c,msg,x,y,color='#a8bbcc'){
  c.fillStyle=color;c.font='19px monospace';c.fillText(msg,x,y);
}
const X=x=>520+x*13,Y=y=>330-y*13;
function field(){
  f.fillStyle='#060c14';f.fillRect(0,0,1040,660);
  const rand=M.rng(520);
  for(let i=0;i<580;i++)circle(f,rand()*1040,rand()*660,rand()*1.5,'#7293ad88');
  for(let i=-3;i<=3;i++)line(f,X(i*10),0,X(i*10),660,'#142130');
  for(let i=-2;i<=2;i++)line(f,0,Y(i*10),1040,Y(i*10),'#142130');
  for(const r of [5,10,15,20]){
    f.strokeStyle='#253546';f.beginPath();f.arc(520,330,r*13,0,Math.PI*2);f.stroke();
  }
  if(mode==='nova' && s.found!==null){
    const [x,y]=s.target;
    const glow=f.createRadialGradient(X(x),Y(y),0,X(x),Y(y),80);
    glow.addColorStop(0,s.t<24?blue:peach);glow.addColorStop(1,'transparent');
    circle(f,X(x),Y(y),80,glow);circle(f,X(x),Y(y),5,'white');
  }
  for(const [i,p] of s.fleet.entries()){
    const color=mode==='ring'?mint:i%2?peach:blue;
    if(mode==='ring'){
      for(const q of s.fleet.slice(0,i))line(f,X(p.x),Y(p.y),X(q.x),Y(q.y),'#75e9ce24',1.5);
    }else circle(f,X(p.x),Y(p.y),39,color+'19');
    const points=[...p.trail,[p.x,p.y]];
    for(let j=1;j<points.length;j++){
      f.globalAlpha=j/points.length*.85;
      line(f,X(points[j-1][0]),Y(points[j-1][1]),X(points[j][0]),Y(points[j][1]),color,3);
    }
    f.globalAlpha=1;
    f.save();f.translate(X(p.x),Y(p.y));f.rotate(Math.atan2(-p.vy,p.vx));
    f.fillStyle=color;f.fillRect(-4,-15,8,30);
    circle(f,0,0,9,'#183342');circle(f,0,0,5,'white');f.restore();
  }
  label(f,mode==='ring'?'10 array units':'10 sky units',32,610);line(f,32,625,162,625,mint,3);
}
function render(){
  field();d.clearRect(0,0,640,390);
  let stats;
  if(mode==='ring'){
    const img=M.image(s.mask);
    for(let i=0;i<4096;i++){
      const x=i%64,y=Math.floor(i/64);
      if(s.mask.has(i)){d.fillStyle=mint;d.fillRect(22+4.5*x,30+4.5*y,4,4)}
      const v=Math.min(1,Math.max(0,img[i]/1.35));
      d.fillStyle='rgb('+[255*Math.sqrt(v),217*v,165*v*v].join(',')+')';
      d.fillRect(334+4.5*x,30+4.5*y,5,5);
    }
    label(d,'Fourier samples',24,360);label(d,'Reconstruction',336,360,peach);
    stats=['Sampled cells',s.mask.size,'Image RMSE',M.error(img).toFixed(4),'Control effort',s.cost.toFixed(1),'Close pairs',s.near];
    $('status').textContent=s.fleet.length*(s.fleet.length-1)/2+' baselines';
  }else{
    for(let i=0;i<5;i++)line(d,40,40+66*i,600,40+66*i,'#233448');
    for(const b of [0,1]){
      const color=b?peach:blue;
      s.curve.forEach((pair,i)=>{
        if(pair[b]!==null)circle(d,40+i*5.8,304-264*pair[b],4,color);
      });
      label(d,b?'Red band':'Blue band',b?395:190,365,color);
    }
    label(d,'0',35,332);label(d,'96 steps',510,332);
    const obs=s.curve.filter(c=>c.every(v=>v!==null));
    stats=['First detection',s.found??'—','Paired epochs',obs.length,'Blue flux',s.curve.at(-1)[0]?.toFixed(3)??'—','Red flux',s.curve.at(-1)[1]?.toFixed(3)??'—'];
    $('status').textContent=s.found===null?'Searching':'Tracking';
  }
  $('stats').replaceChildren();
  for(let i=0;i<stats.length;i+=2){
    const box=document.createElement('div');
    box.innerHTML='<small>'+stats[i]+'</small><em>'+stats[i+1]+'</em>';
    $('stats').append(box);
  }
  $('action').textContent=s.found!==null?'Follow-up':M.actions[action];
  $('time').value=s.t;$('clock').textContent=s.t+' / 96';
  $('play').textContent=running?'Pause':s.t===96?'Replay':'Play';
}
function decide(){
  const key=$('policy').value;
  action=M.choose(s,key==='quality'?'learned':key,Q[key]);
}
function advance(){
  M.step(s,action);
  if(s.t===96)running=false;
  else if(s.t%6===0)decide();
}
function reset(t=0,play=true){
  s=M.start(Number($('seed').value),Number($('count').value),mode);
  running=play;decide();while(s.t<t)advance();last=performance.now();render();
}
function scenario(key){
  mode=key;const ring=mode==='ring';
  $('ring').classList.toggle('active',ring);$('nova').classList.toggle('active',!ring);
  $('title').textContent=ring?'Reconstruct an Einstein ring':'Catch a fading kilonova';
  $('goal').textContent=ring?'Move the telescopes to sample different spatial frequencies. Watch the ring emerge from incomplete data.':'Sweep the alert region for a hidden source. After detection, the flock converges to track its changing color.';
  $('plane').textContent=ring?'Array plane · relative positions':'Sky plane · pointing centers';
  $('instrument').textContent=ring?'Synthetic aperture':'Relative flux';
  $('note').textContent=ring?'Lower RMSE means a closer match to the simulated sky. Compare both trained policies against Compact.':'Dots appear only when a telescope sees the source. Each shaded circle represents one field of view.';
  $('guide').textContent=ring?'Each line is a telescope pair. Its separation supplies two mirrored Fourier samples. The right image combines all samples so far with known total flux. Close pairs count steps spent less than one unit apart. RL selects a shared maneuver every six steps.':'Blue and red telescopes alternate by ID. Search uses a scripted controller. The first detection broadcasts the true position to all agents. The light curves use an illustrative fading blue component and a slower red component.';
  $('policy').replaceChildren();
  const options=[['cycle','Cyclic sweep'],...M.actions.map((name,i)=>[String(i),name])];
  if(ring)options.unshift(['learned','RL · Coverage'],['quality','RL · Image quality']);
  for(const [value,name] of options)$('policy').add(new Option(name,value));
  reset();
}
$('ring').onclick=()=>scenario('ring');$('nova').onclick=()=>scenario('nova');
for(const id of ['count','seed','policy'])$(id).onchange=()=>reset();
$('reset').onclick=()=>reset(0,false);
$('play').onclick=()=>{if(s.t===96)return reset();running=!running;render()};
$('time').oninput=()=>reset(Number($('time').value),false);
function frame(now){
  if(running && now-last>=1000/Number($('speed').value)){advance();render();last=now}
  requestAnimationFrame(frame);
}
scenario('ring');requestAnimationFrame(frame);
