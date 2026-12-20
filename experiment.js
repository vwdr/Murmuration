const M=require('./model');
const fs=require('node:fs');
const Q=M.train(), quality=M.train(1200,true);
fs.writeFileSync('policy.js','const Q = '+JSON.stringify({learned:Q,quality},null,2)+';\n');
const rows=['policy,seed,uv_cells,rmse,effort,close_pairs'];
for(const policy of ['quality','learned','cycle','0','1','2','3']){
  const avg=[0,0,0,0];
  for(let seed=1;seed<=50;seed++){
    const s=M.start(seed);
    while(s.t<M.horizon){
      const a=policy==='quality'?M.choose(s,'learned',quality):M.choose(s,policy,Q);
      for(let i=0;i<6;i++)M.step(s,a);
    }
    const metrics=[s.mask.size,M.error(M.image(s.mask)),s.cost,s.near];
    metrics.forEach((x,i)=>avg[i]+=x/50);
    rows.push([M.actions[policy]||policy,seed,...metrics].join(','));
  }
  console.log(M.actions[policy]||policy,avg);
}
fs.writeFileSync('results.csv',rows.join('\n')+'\n');
