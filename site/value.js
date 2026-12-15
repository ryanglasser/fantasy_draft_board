/* Cross-position draft value, based on existing projected PPG. */
const DraftValue=(()=>{
"use strict";
const POS=["QB","RB","WR","TE","DST"],FLEX=["RB","WR","TE"];
const defaults={teams:12,QB:1,RB:2,WR:2,TE:1,DST:1,flex:1};
function settings(v={}){
 const bounds={teams:[4,32],QB:[1,2],RB:[0,4],WR:[0,5],TE:[0,3],DST:[0,2],flex:[0,3]};
 return Object.fromEntries(Object.keys(defaults).map(k=>{const x=Number(v[k]??defaults[k]),[lo,hi]=bounds[k];return [k,Number.isFinite(x)?Math.min(hi,Math.max(lo,Math.round(x))):defaults[k]]}));
}
function calculate(players,points,league,drafted=new Map()){
 const cfg=settings(league),groups={},demand={},bases={},result=new Map();
 const cmp=(a,b)=>b.ppg-a.ppg||a.name.localeCompare(b.name)||String(a.id).localeCompare(String(b.id));
 for(const k of POS){groups[k]=players.filter(p=>p.position===k).map(p=>({...p,ppg:points(p)})).filter(p=>Number.isFinite(p.ppg)).sort(cmp);demand[k]=cfg.teams*cfg[k]}
 // Allocate league-wide FLEX slots from best remaining eligible players.
 for(const p of FLEX.flatMap(k=>groups[k].slice(demand[k])).sort(cmp).slice(0,cfg.teams*cfg.flex))demand[p.position]++;
 for(const k of POS){
  const rows=groups[k],eligible=demand[k]>0,replacement=rows[demand[k]],sufficient=!!replacement;
  const base=eligible&&rows.length?(replacement||rows[rows.length-1]).ppg:null;
  bases[k]={demand:demand[k],rank:demand[k]+1,ppg:base,sufficient,eligible,count:rows.length};
  const available=rows.filter(p=>!drafted.has(p.id));
  for(const p of rows){
   const isAvailable=!drafted.has(p.id),pool=(isAvailable?available:rows).filter(q=>cmp(p,q)<0).slice(0,3);
   const gap=pool.length?Math.max(0,.5*(p.ppg-pool[0].ppg)+.5*(p.ppg-pool.reduce((a,q)=>a+q.ppg,0)/pool.length)):0;
   const vor=base===null?0:Math.max(0,p.ppg-base),bonus=vor>0?.5*gap:0;
   result.set(p.id,{raw:vor+bonus,vor,gap,bonus,base,rank:demand[k]+1,available:isAvailable,sufficient,alternatives:pool.map(q=>q.name),rating:0,overall:0});
  }
 }
 const max=Math.max(0,...[...result.values()].map(v=>v.raw));
 const all=players.filter(p=>result.has(p.id)).sort((a,b)=>result.get(b.id).raw-result.get(a.id).raw||points(b)-points(a)||a.name.localeCompare(b.name));
 all.forEach((p,i)=>{const v=result.get(p.id);v.rating=max>0?100*v.raw/max:0;v.overall=i+1});
 return {values:result,bases,all,settings:cfg,max};
}
return {defaults,settings,calculate};
})();
if(typeof module!=="undefined"&&module.exports)module.exports=DraftValue;
