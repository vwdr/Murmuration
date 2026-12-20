const assert=require('node:assert/strict');
const vm=require('node:vm');
const fs=require('node:fs');
const M=require('./model');
const full=new Set(Array.from({length:4096},(_,i)=>i));
assert(M.error(M.image(full))<1e-10);
const s=M.start();
for(let i=0;i<96;i++){
  const size=s.mask.size;
  M.step(s,M.choose(s,'cycle'));
  assert(s.mask.size>=size);
  assert(s.fleet.every(p=>Number.isFinite(p.x+p.y)));
}
for(const cell of s.mask)assert(s.mask.has(4160-cell));
assert(Math.abs(M.error(M.image(s.mask))-M.missing(s.mask))<1e-10);
assert.deepEqual(M.train(3),M.train(3));
const nova=M.start(42,12,'nova');
while(nova.t<96)M.step(nova,M.choose(nova,'cycle'));
assert.equal(nova.found,11);
assert(nova.curve.slice(0,11).every(row=>row.every(v=>v===null)));
assert(nova.curve.at(-1)[1]>nova.curve.at(-1)[0]);
console.log('Model checks passed');

// Exercise playback handlers with a minimal DOM and no-op canvas.
const ctx=new Proxy({createRadialGradient:()=>({addColorStop(){}})},{
  get:(obj,key)=>obj[key]??(()=>{})
});
const nodes={};
for(const [,id] of fs.readFileSync('index.html','utf8').matchAll(/id="(\w+)"/g)){
  nodes[id]={value:'',classList:{toggle(){}},getContext:()=>ctx,replaceChildren(){this.value=''},
    add(opt){this.value ||= opt.value},append(){}};
}
nodes.seed.value='42';nodes.count.value='12';nodes.speed.value='4';
let frame;
const sandbox=vm.createContext({performance,requestAnimationFrame:fn=>frame=fn,
  Option:class{constructor(name,value){this.value=value}},
  document:{getElementById:id=>nodes[id],createElement:()=>({})}});
for(const file of ['model.js','policy.js','view.js'])vm.runInContext(fs.readFileSync(file,'utf8'),sandbox);
for(const mode of ['ring','nova']){
  nodes[mode].onclick();
  for(let i=0;i<96;i++)frame(performance.now()+1000*(i+1));
  assert.equal(nodes.play.textContent,'Replay');
  nodes.play.onclick();assert.equal(nodes.time.value,0);
  nodes.time.value=47;nodes.time.oninput();assert.equal(nodes.clock.textContent,'47 / 96');
  nodes.reset.onclick();assert.equal(nodes.play.textContent,'Play');
}
nodes.ring.onclick();nodes.policy.value='quality';nodes.policy.onchange();
nodes.time.value=96;nodes.time.oninput();
assert.equal(nodes.play.textContent,'Replay');
console.log('Playback checks passed');
