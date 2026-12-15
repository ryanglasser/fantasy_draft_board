"""Research only: opportunity and QB-context model, chronological 2022+ tests."""
import argparse, copy, io, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import model as m

ROOT=Path(__file__).resolve().parent
FIRST_EVAL=2022
EXTERNAL_CAP=.10
WEIGHTS=(0.,.025,.05,.075,.10)
DEPTH={"QB":32,"RB":80,"WR":80,"TE":32}
ADV=["receiving_air_yards","receiving_yards_after_catch","receiving_first_downs",
     "rushing_first_downs","passing_air_yards","passing_first_downs","air_yards_share","wopr"]
TEAM=["team_attempts","team_carries","team_targets","team_pass_yards","team_pass_tds",
      "team_pass_ints","team_completions","team_yards_per_attempt","team_completion_rate",
      "team_td_rate","other_targets"]
FEATS=m.FEATS+ADV+TEAM
# Actual statistical categories are separately supervised. Residual preserves nflverse scoring.
CATS=["receptions","passing_yards","passing_tds","targets","carries","attempts","completions",
      "rushing_yards","receiving_yards","rushing_tds","receiving_tds","interceptions"]
SCALE=np.array([4,8,250,2,10,20,35,25,80,100,1,1,1],dtype=np.float32)
SCORE_WEIGHTS=np.array([[1,0,.04,4,0,0,0,0,.1,.1,6,6,-2],
                        [1,.5,.04,4,0,0,0,0,.1,.1,6,6,-2],
                        [1,1,.04,4,0,0,0,0,.1,.1,6,6,-2],
                        [1,0,.10,6,0,0,0,0,.1,.1,6,6,-2],
                        [1,.5,.10,6,0,0,0,0,.1,.1,6,6,-2],
                        [1,1,.10,6,0,0,0,0,.1,.1,6,6,-2]],dtype=np.float32)
# Higher weight on touches/targets and passing volume while retaining scoring supervision.
LOSS_W=torch.tensor([1,1,1,1,1.7,1.7,1.5,1,1,1,1,1,1],dtype=torch.float32)
SW=torch.from_numpy(SCORE_WEIGHTS.T.copy())

def standard_to_scores(v):
    basic=m.scores(v)
    return np.column_stack([basic,basic+(.06*v[:,2]+2*v[:,3])[:,None]])

def category_scores(v):
    return v@SCORE_WEIGHTS.T

def four(v):
    return np.column_stack([category_scores(v)[:,0],v[:,1:4]])

def div(a,b):
    return np.divide(a,b,out=np.zeros(len(a),dtype=float),where=np.asarray(b)>0)

def load_stats(year):
    raw=pd.read_parquet(io.BytesIO(m.fetch(m.BASE+f"stats_player/stats_player_week_{year}.parquet").content))
    if "interceptions" not in raw and "passing_interceptions" in raw:raw=raw.rename(columns={"passing_interceptions":"interceptions"})
    required=set(m.STATS+["player_id","position","season","week","season_type","team","game_id"])
    if missing:=required-set(raw):raise ValueError(f"Missing base columns {missing}")
    d=raw[raw.position.isin(m.POS)&raw.season_type.eq("REG")].dropna(subset=["player_id","game_id","team"]).copy()
    d["player_id"]=d.player_id.astype(str);d["team"]=d.team.map(m.team)
    d["display_name"]=d.get("player_display_name",d.get("player_name",""))
    for c in ADV:
        if c not in d:d[c]=np.nan
    d[m.STATS]=d[m.STATS].fillna(0)
    if d.duplicated(["player_id","season","week"]).any():raise ValueError("Duplicate player-week")
    return d[["player_id","position","season","week","team","game_id","display_name"]+m.STATS+ADV]

def enrich(h):
    h=m.enrich(h)
    cols=["attempts","carries","targets","passing_yards","passing_tds","interceptions","completions"]
    a=h.groupby(["season","week","team"])[cols].transform("sum")
    for c,n in zip(cols,TEAM[:7]):h[n]=a[c]
    h["team_yards_per_attempt"]=div(a.passing_yards,a.attempts)
    h["team_completion_rate"]=div(a.completions,a.attempts)
    h["team_td_rate"]=div(a.passing_tds,a.attempts)
    h["other_targets"]=a.targets-h.targets
    # Exact residual includes fumbles, 2pt conversions and return TDs without inventing them.
    h["residual"]=h.fantasy_points-(.04*h.passing_yards+4*h.passing_tds-2*h.interceptions+
                   .1*(h.rushing_yards+h.receiving_yards)+6*(h.rushing_tds+h.receiving_tds))
    return h

def snapshot(h,g,year,cut):
    prev=year-1
    d=h[(h.season.eq(prev)&h.week.le(cut))|h.season.eq(prev-1)]
    out={}
    den1=m.avg_team_games(g,prev,cut);den2=m.avg_team_games(g,prev-1,18)
    for pid,a in d.groupby("player_id",sort=False):
        a=a.sort_values(["season","week"]);p=a[a.season.eq(prev)];o=a[a.season.eq(prev-1)]
        # Missing season is unknown, not zero. Impute from available season and add missing flag.
        # Only actually observed game rows enter recent form; no pre-NFL fake games.
        cols=m.FEATS+ADV
        def aggregate(b,den):
            if b.empty:return None
            return np.r_[b[cols].sum(min_count=1).to_numpy()/den,b[TEAM].mean().to_numpy()]
        v1=aggregate(p,den1);v2=aggregate(o,den2)
        if v1 is None:v1=v2.copy()
        if v2 is None:v2=v1.copy()
        seq=np.zeros((8,len(FEATS)+1),dtype=np.float32);recent=a[FEATS].tail(8).to_numpy(dtype=np.float32)
        seq[-len(recent):,:-1]=recent;seq[-len(recent):,-1]=1
        pos=a.position.iloc[-1]
        ctx=np.r_[v1,v2,a[FEATS].tail(3).mean().to_numpy(),a[FEATS].tail(8).mean().to_numpy(),
                  len(p)/den1 if len(p) else np.nan,len(o)/den2 if len(o) else np.nan,
                  float(len(p)>0),float(len(o)>0),len(a),[float(pos==k) for k in m.POS]]
        out[pid]=(seq,ctx.astype(np.float32),pos,a.display_name.iloc[-1])
    return out

def roster_ids(year):
    # Used ONLY for historical outcome membership, never as a predictive feature.
    # An absent player is not a zero unless there is evidence of NFL roster membership.
    try:
        d=pd.read_parquet(io.BytesIO(m.fetch(m.BASE+f"rosters/roster_{year}.parquet").content))
        if "gsis_id" not in d:raise ValueError("missing gsis_id")
        ids=set(d.gsis_id.dropna().astype(str))
        if len(ids)<500:raise ValueError("unexpectedly small roster")
        return ids
    except Exception as e:
        print(f"Roster outcome membership unavailable for {year}: {e}")
        return set()

def panel(h,g,years,cutoff):
    rows=[];coverage={}
    for year in years:
        cut=min(cutoff,18 if year-1>=2021 else 17)
        a=snapshot(h,g,year,cut);old=m.snapshot(h,year,cut,g)
        observed=h[h.season.eq(year)].groupby("player_id")[["residual"]+CATS].sum()
        membership=roster_ids(year)
        denom=17 if year>=2021 else 16
        missing=0;confirmed=0
        for pid,(seq,ctx,pos,name) in a.items():
            if pid in observed.index:
                y=observed.loc[pid].to_numpy(dtype=np.float32)/denom
            elif pid in membership:
                y=np.zeros(len(SCALE),dtype=np.float32);confirmed+=1
            else:
                missing+=1;continue
            s0,x0,b0,_=old[pid]
            rows.append((seq,ctx,s0,x0,b0,y,pos,year,pid,name))
        coverage[str(year)]={"eligible":len(a)-missing,"unknown_excluded":missing,
            "rostered_zero_stat_seasons":confirmed,"actual_players_without_prior_history":len(set(observed.index)-set(a))}
    return tuple(np.asarray(v) for v in zip(*rows)),coverage

class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.gru=nn.GRU(len(FEATS)+1,32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(32+n,128),nn.LayerNorm(128),nn.ReLU(),nn.Dropout(.2),
                                nn.Linear(128,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,32),nn.ReLU(),
                                nn.Linear(32,len(SCALE)))
    def forward(self,s,x):
        z=self.head(torch.cat([self.gru(s)[1][-1],x],1))
        return torch.cat([z[:,:1],nn.functional.softplus(z[:,1:])],1)

def preprocess(s,x,ids):
    seq=s[ids,:,:-1][s[ids,:,-1]>0]
    def params(a):
        med=np.nan_to_num(np.nanmedian(a,axis=0),nan=0.)
        v=np.where(np.isfinite(a),a,med)
        return med,v.mean(0),np.maximum(v.std(0),1e-3)
    sm,sa,ss=params(seq);xm,xa,xs=params(x[ids])
    return sm,sa,ss,xm,xa,xs

def tensorize(s,x,sc):
    sm,sa,ss,xm,xa,xs=sc;mask=s[:,:,-1:]
    v=np.where(np.isfinite(s[:,:,:-1]),s[:,:,:-1],sm)
    s=np.concatenate([((v-sa)/ss).clip(-10,10)*mask,mask],axis=2)
    x=((np.where(np.isfinite(x),x,xm)-xa)/xs).clip(-10,10)
    return torch.from_numpy(s.astype("float32")),torch.from_numpy(x.astype("float32"))

def infer(net,sc,s,x):
    net.eval()
    with torch.no_grad():v=net(*tensorize(s,x,sc)).numpy()*SCALE
    v[:,1]=np.minimum(v[:,1],v[:,4]) # receptions <= targets
    v[:,7]=np.minimum(v[:,7],v[:,6]) # completions <= attempts
    return v

def fit(s,x,y,ids,valid=None,epochs=100):
    torch.manual_seed(42);rng=np.random.default_rng(42)
    sc=preprocess(s,x,ids);st,xt=tensorize(s,x,sc)
    yt=torch.from_numpy((y/SCALE).astype("float32"));scale=torch.from_numpy(SCALE)
    net=Net(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    best=float("inf");chosen=0;state=None
    for ep in range(1,epochs+1):
        net.train();order=rng.permutation(ids)
        for i in range(0,len(order),256):
            j=order[i:i+256];opt.zero_grad();pred=net(st[j],xt[j])
            loss=(nn.functional.smooth_l1_loss(pred,yt[j],reduction="none",beta=.4)*LOSS_W).mean()
            loss+=.35*nn.functional.smooth_l1_loss((pred*scale)@SW/15,(yt[j]*scale)@SW/15,beta=.3)
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
        if valid is not None:
            score=float(np.abs(category_scores(infer(net,sc,s[valid],x[valid]))-category_scores(y[valid])).mean())
            if not np.isfinite(score):raise ValueError("Nonfinite validation")
            if score<best-1e-4:best=score;chosen=ep;state=copy.deepcopy(net.state_dict())
            if ep-chosen>=9:break
    if valid is not None:net.load_state_dict(state)
    return net,sc,chosen if valid is not None else epochs

def external(path,g):
    """Approved dated preseason stat projections, one GSIS ID/source/date row."""
    if not path.exists():return {}, "No verified preseason expert archive supplied; weight is zero."
    d=pd.read_csv(path,dtype={"player_id":str})
    cols=["season","player_id","source","as_of","standard_points","receptions","passing_yards","passing_tds"]
    if missing:=set(cols)-set(d):raise ValueError(f"Missing external columns: {missing}")
    d=d[cols].copy();d["as_of"]=pd.to_datetime(d.as_of,utc=True,errors="raise")
    numeric=cols[4:];d[numeric]=d[numeric].apply(pd.to_numeric,errors="raise")
    if not np.isfinite(d[numeric]).all().all() or (d[numeric[1:]]<0).any().any():raise ValueError("Invalid external values")
    if d[["player_id","source"]].isna().any().any():raise ValueError("Missing expert identity")
    # Game date bound prevents retrospective/rest-of-season projections leaking into historical tests.
    first=g.groupby("season").gameday.min().to_dict()
    for row in d.itertuples():
        if int(row.season) not in first or row.as_of>=pd.Timestamp(first[int(row.season)],tz="UTC"):
            raise ValueError("Expert snapshot must predate regular-season kickoff")
    d=d.sort_values("as_of").drop_duplicates(["season","player_id","source"],keep="last")
    # One consensus vector; total influence capped across all sources, never per source.
    d=d.groupby(["season","player_id"])[numeric].mean()
    return {(int(y),str(pid)):v.to_numpy(dtype=np.float32)/(17 if y>=2021 else 16)
            for (y,pid),v in d.iterrows()}, "Dated expert CSV supplied; provenance must be independently verified."

def expert_vectors(lookup,years,ids):
    v=np.full((len(ids),6),np.nan,dtype=np.float32)
    for i,(yr,pid) in enumerate(zip(years,ids)):
        if (int(yr),str(pid)) in lookup:v[i]=standard_to_scores(lookup[int(yr),str(pid)][None])[0]
    return v

def mix(base,expert,w):
    if not 0<=w<=EXTERNAL_CAP:raise ValueError("External influence exceeds cap")
    ok=np.isfinite(expert).all(axis=1)
    return np.where(ok[:,None],base*(1-w)+np.nan_to_num(expert)*w,base)

def choose_weight(actual,pred,ext):
    ok=np.isfinite(ext).all(axis=1)
    if ok.sum()<20:return 0.
    return min(WEIGHTS,key=lambda w:float(np.abs(actual[ok]-mix(pred[ok],ext[ok],w)).mean()))

def stats(actual,pred,base,pid,depth):
    err=pred-actual
    # Use each method's own projected top-N selection, not future actual ranking.
    order=np.argsort(-pred[:,5],kind="stable")[:depth]
    truth=np.argsort(-actual[:,5],kind="stable")[:depth]
    # Common cohort for model-to-model MAE: baseline forecast top-N, known before season.
    common=np.argsort(-base[:,5],kind="stable")[:depth]
    ranks=lambda a:pd.Series(a).rank().to_numpy()
    a,b=ranks(pred[:,5]),ranks(actual[:,5])
    corr=np.corrcoef(a,b)[0,1] if np.std(a)>0 and np.std(b)>0 else np.nan
    return dict(n=len(actual),mae=round(float(np.abs(err).mean()),4),
                rmse=round(float(np.sqrt((err**2).mean())),4),
                custom_ppr_mae=round(float(np.abs(err[:,5]).mean()),4),
                common_top_mae=round(float(np.abs(err[common,5]).mean()),4),
                own_top_mae=round(float(np.abs(err[order,5]).mean()),4),
                top_overlap=round(len(set(order)&set(truth))/max(1,len(truth)),4),
                rank_spearman=round(float(corr),4) if np.isfinite(corr) else None,
                top_bias=round(float(err[common,5].mean()),4))

def run(path):
    g=m.schedule();forecast=m.NOW.year+int(m.NOW.month>=9)
    cutoff=m.complete_week(g,forecast-1)
    years=[y for y in range(2018,forecast) if m.full_season(g,y)]
    if not years or years[-1]<FIRST_EVAL:raise ValueError("No evaluation seasons")
    raw=pd.concat([load_stats(y) for y in range(min(years)-2,forecast)],ignore_index=True)
    h=enrich(raw[raw.game_id.isin(set(g.loc[g.finished,"game_id"]))])
    arrays,coverage=panel(h,g,years,cutoff)
    s,x,s0,x0,b,y,pos,t,pid,name=arrays
    y4=four(y);actual=category_scores(y)
    lookup,note=external(path,g);ext=expert_vectors(lookup,t,pid)
    report={"scope":"Research only; production unchanged","cutoff":cutoff,
            "evaluation_years":[v for v in years if v>=FIRST_EVAL],"coverage":coverage,
            "external_cap":EXTERNAL_CAP,"external_status":note,"folds":[]}
    for yr in report["evaluation_years"]:
        valyr=max(v for v in years if v<yr)
        train=np.flatnonzero(t<valyr);val=np.flatnonzero(t==valyr);test=np.flatnonzero(t==yr)
        if min(len(train),len(val),len(test))==0:raise ValueError("Empty fold")
        # Same eligible cohort and cutoffs for old and candidate models.
        base,bs,ep0=m.fit(s0,x0,y4,train,val)
        new,ns,ep1=fit(s,x,y,train,val)
        v0=standard_to_scores(m.predict(base,bs,s0[val],x0[val]))
        v1=category_scores(infer(new,ns,s[val],x[val]))
        vb=standard_to_scores(b[val])
        # Choose independent source weights on validation only; test never tunes weights.
        # Refit neural networks on all strictly earlier seasons at chosen epoch.
        past=np.flatnonzero(t<yr)
        base,bs,_=m.fit(s0,x0,y4,past,epochs=ep0)
        new,ns,_=fit(s,x,y,past,epochs=ep1)
        t0=standard_to_scores(m.predict(base,bs,s0[test],x0[test]))
        t1=category_scores(infer(new,ns,s[test],x[test]))
        tb=standard_to_scores(b[test])
        fold={"year":yr,"internal_validation_year":valyr,"epochs":{"existing":ep0,"candidate":ep1},"positions":{}}
        for k in m.POS:
            vi=pos[val]==k;ti=pos[test]==k
            if not vi.any() or not ti.any():raise ValueError("Empty position")
            champion="existing_gru" if np.abs(actual[val][vi]-v0[vi]).mean()<np.abs(actual[val][vi]-vb[vi]).mean() else "historical"
            ch=t0[ti] if champion=="existing_gru" else tb[ti]
            weight=choose_weight(actual[val][vi],v1[vi],ext[val][vi])
            blended=mix(t1[ti],ext[test][ti],weight)
            result={"champion":champion,"expert_weight":weight,"expert_test_matches":int(np.isfinite(ext[test][ti]).all(axis=1).sum())}
            for label,pred in [("historical",tb[ti]),("existing_gru",t0[ti]),("champion",ch),("candidate",t1[ti]),("candidate_expert",blended)]:
                result[label]=stats(actual[test][ti],pred,ch,pid[test][ti],DEPTH[k])
            fold["positions"][k]=result
        report["folds"].append(fold)
        print("Completed evaluation",yr,flush=True)
    report["summary"]={}
    for k in m.POS:
        result={}
        for label in ["champion","candidate","candidate_expert"]:
            result[label]={metric:round(float(np.mean([f["positions"][k][label][metric] for f in report["folds"]])),4)
                           for metric in ["mae","rmse","custom_ppr_mae","common_top_mae","top_overlap","top_bias"]}
        report["summary"][k]=result
    out=ROOT/"research-output";out.mkdir(exist_ok=True)
    (out/"accuracy-report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report["summary"],indent=2))
    print(note)

def self_test():
    v=np.array([[0,4,250,2,8,5,30,20,20,40,1,0,1]],dtype=np.float32)
    assert np.isclose(category_scores(v)[0,0],28)
    assert np.isclose(category_scores(v)[0,5],51)
    assert np.allclose(standard_to_scores(four(v)),category_scores(v))
    a=np.zeros((2,6));e=np.array([[10]*6,[np.nan]*6])
    assert np.allclose(mix(a,e,.1),[[1]*6,[0]*6])
    try:mix(a,e,.11);raise AssertionError("cap not enforced")
    except ValueError:pass
    # Test absence without a fabricated zero season and explicit feature mask.
    sample=pd.DataFrame({"player_id":["rookie"],"season":[2023],"week":[1],"position":["WR"],"display_name":["Rookie"]})
    for c in FEATS:sample[c]=1.
    g=pd.DataFrame({"season":[2023,2022],"week":[1,1],"finished":[True,True]})
    assert not snapshot(sample,g,2023,18)
    seq,ctx,_,_=snapshot(sample,g,2024,18)["rookie"]
    assert seq[:,-1].sum()==1 and ctx[-7]==1 and ctx[-6]==0
    assert np.isnan(ctx[-8]) # prior-to-debut availability unknown, not zero
    rng=np.random.default_rng(42)
    s=rng.random((24,8,len(FEATS)+1)).astype("float32");s[:,:,-1]=1
    x=rng.random((24,20)).astype("float32");y=rng.random((24,len(SCALE))).astype("float32")
    net,sc,ep=fit(s,x,y,np.arange(16),np.arange(16,24),epochs=2)
    pred=infer(net,sc,s,x)
    assert pred.shape==y.shape and np.isfinite(pred).all() and (pred[:,1]<=pred[:,4]).all()
    print("Opportunity model, scoring, rookie masks and external cap smoke tests passed")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    p.add_argument("--expert-csv",type=Path,default=ROOT/"research"/"expert-preseason.csv")
    args=p.parse_args()
    if args.self_test:self_test()
    else:run(args.expert_csv)
