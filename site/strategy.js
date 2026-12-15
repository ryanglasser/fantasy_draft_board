/* Draft strategy simulation. All calculations are local; no expert points blending. */
const DraftStrategy=(()=>{
"use strict";
const POS=["QB","RB","WR","TE","DST"], FLEX=[1,2,3];
function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return (seed+.5)/4294967296}}
function snake(round,teams,slot){return (round-1)*teams+(round%2?slot:teams+1-slot)}
function setup(cfg,marked,mine,opt={}){
 const slot=Math.max(1,Math.min(cfg.teams,Math.round(Number(opt.slot)||Math.ceil(cfg.teams/2))));
 const bench=Math.max(0,Math.min(10,Math.round(Number(opt.bench??6)||0)));
 const rounds=POS.reduce((s,k)=>s+cfg[k],0)+cfg.flex+bench;
 let round=1;while(round<=rounds&&snake(round,cfg.teams,slot)<marked+1)round++;
 // If marks are incomplete, assume the user is choosing now from the displayed pool.
 const pick=snake(round,cfg.teams,slot), left=Math.max(0,Math.min(rounds-round+1,rounds-mine));
 const turns=Array.from({length:left},(_,i)=>snake(round+i,cfg.teams,slot));
 return {slot,bench,round,rounds,pick,left,turns,gap:turns.length>1?turns[1]-turns[0]-1:0,missing:Math.max(0,pick-marked-1)};
}
function lineup(roster,cfg,bases){
 const fixed=POS.map(k=>cfg[k]), extras=[], bench=[];let points=0,filled=0;
 for(let k=0;k<5;k++){
  const a=roster[k].slice().sort((x,y)=>y-x);
  for(let j=0;j<Math.min(fixed[k],a.length);j++){points+=a[j];filled++}
  for(const p of a.slice(fixed[k]))(FLEX.includes(k)?extras:bench).push({p,k});
 }
 extras.sort((a,b)=>b.p-a.p);
 for(const x of extras.slice(0,cfg.flex)){points+=x.p;filled++}
 bench.push(...extras.slice(cfg.flex));
 // A modest bench benefit for injury/bye coverage; no points from bench counted as starts.
 const counts=[0,0,0,0,0];let reserve=0;
 bench.sort((a,b)=>b.p-a.p);
 for(const x of bench){if(counts[x.k]++<2)reserve+=Math.max(0,x.p-bases[x.k])}
 return {points,filled,reserve,utility:points+.10*reserve};
}
function parseADP(input,players){
 // Portable two-column CSV; accepts player_id or exact unique player name.
 const byId=new Map(players.map(p=>[String(p.id),String(p.id)])),byName=new Map();
 for(const p of players){const n=p.name.trim().toLowerCase();if(byName.has(n))byName.set(n,null);else byName.set(n,String(p.id))}
 const result={},errors=[];let unmatched=0;
 const split=line=>(line.match(/("(?:[^"]|"")*"|[^,]*)(,|$)/g)||[]).map(v=>v.replace(/,$/,"").trim()).map(v=>v.startsWith('"')?v.slice(1,-1).replace(/""/g,'"'):v);
 const lines=String(input||"").replace(/^\uFEFF/,"").split(/\r?\n/).filter(x=>x.trim());
 for(let i=0;i<lines.length;i++){
  const row=split(lines[i]),name=row[0]||"",adp=Number(row[1]);
  if(i===0&&/^(player_id|player|name|id)$/i.test(name)&&/adp/i.test(row[1]||""))continue;
  if(!name||!Number.isFinite(adp)||adp<=0||adp>2000){errors.push("Line "+(i+1)+": invalid name/ID or ADP");continue}
  const id=byId.get(name)||byName.get(name.toLowerCase());
  if(!id){unmatched++;continue}
  if(Object.prototype.hasOwnProperty.call(result,id)){errors.push("Line "+(i+1)+": duplicate player");continue}
  result[id]=adp;
 }
 return {adp:result,matched:Object.keys(result).length,unmatched,errors};
}
function simulate(players,cfg,marks,opts={}){
 const marked=new Map(marks),roster=POS.map(()=>[]),base=POS.map(k=>Number(opts.bases?.[k])||0);
 const list=players.filter(p=>POS.includes(p.position)&&Number.isFinite(p.ppg)).map(p=>({...p,id:String(p.id),k:POS.indexOf(p.position),ppg:Math.max(0,p.ppg)}));
 for(const p of list)if(marked.get(p.id)==="mine")roster[p.k].push(p.ppg);
 const mine=[...marked.values()].filter(x=>x==="mine").length, state=setup(cfg,marked.size,mine,opts);
 const available=list.filter(p=>!marked.has(p.id)), n=available.length;
 const result={}, trials=Math.max(32,Math.min(1024,Math.round(opts.trials||256)));
 if(!state.left||!n)return {result,state,trials,adpMatches:0,baseline:lineup(roster,cfg,base)};
 const allGroups=POS.map((k,i)=>list.filter(p=>p.k===i).sort((a,b)=>b.ppg-a.ppg||a.id.localeCompare(b.id)));
 // Approximate market behavior when no season-matched ADP is supplied.
 // Typical one-QB market starts RB/WR earlier and D/ST late; 2QB moves QBs up.
 // These are transparent assumptions about opponent behavior, NOT penalties to player utility.
 const starts=[cfg.QB>=2?2:22,1,2,cfg.TE>=2?8:24,Math.max(40,cfg.teams*(state.rounds-2))];
 const slopes=[cfg.QB>=2?3:5,2.7,2.7,5,2.5];
 const market=new Map();
 for(let k=0;k<5;k++)allGroups[k].forEach((p,j)=>market.set(p.id,starts[k]+slopes[k]*j));
 const adp=opts.adp||{};let adpMatches=0;
 for(const p of available){const a=Number(adp[p.id]);p.market=Number.isFinite(a)&&a>0?a:market.get(p.id);if(Number.isFinite(a)&&a>0)adpMatches++}
 // Respect fixed/flex eligibility for future own selections; no unused position picks.
 const eligible=available.map(p=>cfg[p.position]>0||(FLEX.includes(p.k)&&cfg.flex>0));
 const active=available.map((p,i)=>({...p,i}));const groups=POS.map((k,i)=>active.filter(p=>p.k===i).sort((a,b)=>b.ppg-a.ppg||a.id.localeCompare(b.id)));
 const allowed=new Set(opts.candidateIds||active.map(p=>p.id));
 const candidates=active.filter(p=>eligible[p.i]&&allowed.has(p.id));
 const sums=new Float64Array(n),lineupSums=new Float64Array(n),squares=new Float64Array(n),survive=new Uint32Array(n);
 const random=rng(20271214);
 const gaps=state.turns.slice(1).map((t,i)=>t-state.turns[i]-1);
 // Use common random draws for every candidate to reduce comparison noise.
 for(let trial=0;trial<trials;trial++){
  const marketOrder=active.map(p=>{const u=Math.max(1e-8,random()),v=random();const z=Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);return {i:p.i,key:p.market+z*(4+.14*p.market)}}).sort((a,b)=>a.key-b.key||a.i-b.i).map(x=>x.i);
  // Conditional availability if you choose a DIFFERENT player now.
  // Remove the next-pick gap opponents, with a conservative extra removal for the current pick.
  if(gaps.length){for(const i of marketOrder.slice(Math.min(n,gaps[0]+1)))survive[i]++}
  for(const candidate of candidates){
   const taken=new Uint8Array(n), own=roster.map(a=>a.slice());let cursor=0;
   taken[candidate.i]=1;own[candidate.k].push(candidate.ppg);
   for(let turn=0;turn<gaps.length;turn++){
    let count=gaps[turn];
    while(count>0&&cursor<n){const i=marketOrder[cursor++];if(!taken[i]){taken[i]=1;count--}}
    let best=null,bestGain=-Infinity;
    const before=lineup(own,cfg,base);
    for(let k=0;k<5;k++){
     if(!cfg[POS[k]]&&!(FLEX.includes(k)&&cfg.flex))continue;
     const p=groups[k].find(x=>!taken[x.i]);if(!p)continue;
     own[k].push(p.ppg);const after=lineup(own,cfg,base);own[k].pop();
     // Reserve replacement-level players still have tie-break value if bench is empty.
     const gain=after.utility-before.utility+.0001*p.ppg;
     if(gain>bestGain){best=p;bestGain=gain}
    }
    if(!best)break;
    taken[best.i]=1;own[best.k].push(best.ppg);
   }
   const score=lineup(own,cfg,base);
   sums[candidate.i]+=score.utility;lineupSums[candidate.i]+=score.points;squares[candidate.i]+=score.utility**2;
  }
 }
 const sorted=candidates.map(p=>{const mean=sums[p.i]/trials;return {id:p.id,mean,lineup:lineupSums[p.i]/trials,sd:Math.sqrt(Math.max(0,squares[p.i]/trials-mean**2)),chance:gaps.length?survive[p.i]/trials:null,market:p.market,realADP:Number(adp[p.id])>0}}).sort((a,b)=>b.mean-a.mean||a.id.localeCompare(b.id));
 const top=sorted[0]?.mean||0, bottom=sorted[sorted.length-1]?.mean||top;
 // 100 = best simulated option. Express lost team PPG on a common 0–100 range.
 // Use a floor of 1 PPG on spread so near ties are not exaggerated.
 const spread=Math.max(1,top-bottom);
 for(let i=0;i<sorted.length;i++){const p=sorted[i];p.priority=Math.max(0,100*(1-(top-p.mean)/spread));p.rank=i+1;p.regret=top-p.mean;result[p.id]=p}
 return {result,state,trials,adpMatches,baseline:lineup(roster,cfg,base)};
}
return {setup,lineup,parseADP,simulate};
})();
if(typeof module!=="undefined"&&module.exports)module.exports=DraftStrategy;
