"""Ablations, starter weighting, calibration and ensembles; no production writes."""
import argparse, copy, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import model as m
import accuracy_research as r

ROOT=Path(__file__).resolve().parent
BLENDS=(0.,.25,.5,.75,1.)
SHRINK=(0.,.25,.5,1.)
# The candidate and direct-output experiments share the same missing-history treatment.
# The original champion is an additional control, not used as the ablation baseline.
SPECS={
    "direct_control":("base",False,False,False),
    "opportunity_only":("opportunity",False,False,False),
    "qb_context_only":("team",False,False,False),
    "individual_outputs_only":("base",True,False,False),
    "opportunity_weight_only":("base",True,True,False),
    "all_features_direct":("all",False,False,False),
    "enhanced":("all",True,True,False),
    "starter_weighted_direct":("base",False,False,True),
    "starter_weighted_enhanced":("all",True,True,True),
}
METRICS=["mae","rmse","custom_ppr_mae","common_top_mae","top_overlap","top_bias"]

def subset(s,x,kind):
    # Each context contains four feature blocks followed by availability flags and position.
    n=len(r.FEATS);base=len(m.FEATS);adv=len(r.ADV)
    if x.shape[1]!=4*n+9:raise ValueError("Unexpected context shape")
    keep=list(range(base))
    if kind in ("opportunity","all"):keep+=list(range(base,base+adv))
    if kind in ("team","all"):keep+=list(range(base+adv,n))
    return s[:,:,keep+[n]],x[:,[i+k*n for k in range(4) for i in keep]+list(range(4*n,4*n+9))]

class Net(nn.Module):
    def __init__(self,nseq,nctx,category):
        super().__init__()
        self.category=category
        self.gru=nn.GRU(nseq,32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(32+nctx,128),nn.LayerNorm(128),nn.ReLU(),
            nn.Dropout(.2),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.15),
            nn.Linear(64,32),nn.ReLU(),nn.Linear(32,len(r.SCALE) if category else 4))
    def forward(self,s,x):
        z=self.head(torch.cat([self.gru(s)[1][-1],x],1))
        # Signed residual for category model, otherwise original nonnegative outputs.
        return torch.cat([z[:,:1],nn.functional.softplus(z[:,1:])],1) if self.category else nn.functional.softplus(z)

def infer(net,sc,s,x):
    net.eval()
    with torch.no_grad():
        v=net(*r.tensorize(s,x,sc)).numpy()*(r.SCALE if net.category else m.SCALE)
    if net.category:
        v[:,1]=np.minimum(v[:,1],v[:,4]);v[:,7]=np.minimum(v[:,7],v[:,6])
        v=r.four(v)
    # Return component vector so blends remain consistent under any passing/PPR scoring.
    return v

def scoring(v):return r.standard_to_scores(v)

def objective(y,p,base,pos):
    # Equal position weighting; 50% all-player error, 50% common projected starters.
    vals=[]
    for k in m.POS:
        idx=np.flatnonzero(pos==k)
        if not len(idx):continue
        top=idx[np.argsort(-base[idx,5],kind="stable")[:r.DEPTH[k]]]
        vals.append(.5*np.abs(y[idx]-p[idx]).mean()+.5*np.abs(y[top,5]-p[top,5]).mean())
    return float(np.mean(vals))

def starter_weights(b,pos,t,ids):
    # Starter status uses only prior-season predictions, never target-year outcomes.
    w=np.ones(len(b),dtype=np.float32)
    for year in np.unique(t[ids]):
        for k in m.POS:
            ix=ids[(t[ids]==year)&(pos[ids]==k)]
            top=ix[np.argsort(-b[ix,5],kind="stable")[:r.DEPTH[k]]]
            w[top]=2.
    return w

def fit(s,x,y,b,pos,t,train,val,spec,epochs=100):
    kind,category,opportunity,starter=spec
    torch.manual_seed(42);rng=np.random.default_rng(42)
    sc=r.preprocess(s,x,train);st,xt=r.tensorize(s,x,sc)
    scale=torch.from_numpy(r.SCALE if category else m.SCALE)
    target=y if category else r.four(y)
    yt=torch.from_numpy((target/scale.numpy()).astype("float32"))
    weights=torch.from_numpy(starter_weights(b,pos,t,train) if starter else np.ones(len(y),dtype=np.float32))
    lw=r.LOSS_W if category and opportunity else torch.ones(len(scale))
    net=Net(s.shape[2],x.shape[1],category);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    best=float("inf");chosen=0;state=None
    for ep in range(1,epochs+1):
        net.train();order=rng.permutation(train)
        for start in range(0,len(order),256):
            j=order[start:start+256];opt.zero_grad();p=net(st[j],xt[j])
            loss=(nn.functional.smooth_l1_loss(p,yt[j],reduction="none",beta=.4)*lw).mean(1)
            if category:
                loss+=.35*nn.functional.smooth_l1_loss((p*scale)@r.SW/15,(yt[j]*scale)@r.SW/15,reduction="none",beta=.3).mean(1)
            loss=(loss*weights[j]).sum()/weights[j].sum()
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
        if val is not None:
            score=objective(r.category_scores(y[val]),scoring(infer(net,sc,s[val],x[val])),b[val],pos[val])
            if not np.isfinite(score):raise ValueError("Non-finite validation loss")
            if score<best-1e-4:best=score;chosen=ep;state=copy.deepcopy(net.state_dict())
            if ep-chosen>=9:break
    if val is not None:net.load_state_dict(state)
    return net,sc,chosen if val is not None else epochs

def local_loss(y,p,common):
    return float(.5*np.abs(y-p).mean()+.5*np.abs(y[common,5]-p[common,5]).mean())

def calibrate(v,delta,shrink):
    p=v+shrink*delta
    p[:,1:]=np.maximum(0,p[:,1:])
    return p

def pick_ensemble(y,valid,common):
    # Pairwise blends with the champion. No evaluation-season outcomes used.
    base=valid["champion"];best=("champion",0.);loss=local_loss(y,scoring(base),common)
    for name,v in valid.items():
        if name=="champion":continue
        for w in BLENDS[1:]:
            z=local_loss(y,scoring((1-w)*base+w*v),common)
            if z<loss-1e-8:best=(name,w);loss=z
    return best

def choose_calibration(y4,y,v,common):
    # Median component residuals; learn only from validation, shrink to avoid overcorrection.
    # Restrict correction to the cohort being drafted, leave nonstarters unchanged.
    delta=np.median(y4[common]-v[common],axis=0)
    # Keep calibration small even with an unusually poor validation season.
    delta=np.clip(delta,[-3,-1,-30,-.25],[3,1,30,.25])
    def apply(w):
        z=v.copy();z[common]=calibrate(v[common],delta,w)
        return z
    w=min(SHRINK,key=lambda q:local_loss(y,scoring(apply(q)),common))
    return delta,w

def common_indices(v,k):
    return np.argsort(-scoring(v)[:,5],kind="stable")[:r.DEPTH[k]]

def external_asof(path,g,forecast,cutoff):
    # Prevent summer forecasts from being compared with a previous-December forecast.
    # Require source date no later than end of the corresponding previous-season cutoff.
    if not path.exists():return {}, "No verified expert CSV; 0% external weight"
    d=pd.read_csv(path,dtype={"player_id":str})
    stamp=pd.to_datetime(d.as_of,utc=True,errors="raise")
    ok=[]
    for yr,dt in zip(d.season,stamp):
        q=g[g.season.eq(int(yr)-1)&g.week.le(cutoff)&g.finished]
        boundary=pd.to_datetime(q.gameday,utc=True).max()+pd.Timedelta(days=2)
        ok.append(pd.notna(boundary) and dt<=boundary)
    if not any(ok):return {}, "No expert snapshots at matching historical forecast dates; 0% external weight"
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        file=Path(folder)/"matched.csv";d.loc[ok].to_csv(file,index=False)
        return r.external(file,g)

def run(path):
    g=m.schedule();forecast=m.NOW.year+int(m.NOW.month>=9);cutoff=m.complete_week(g,forecast-1)
    years=[y for y in range(2018,forecast) if m.full_season(g,y)]
    raw=pd.concat([r.load_stats(y) for y in range(min(years)-2,forecast)],ignore_index=True)
    h=r.enrich(raw[raw.game_id.isin(set(g.loc[g.finished,"game_id"]))])
    arrays,coverage=r.panel(h,g,years,cutoff)
    s,x,s0,x0,b,y,pos,t,pid,name=arrays
    bscore=scoring(b);y4=r.four(y);actual=r.category_scores(y)
    lookup,note=external_asof(path,g,forecast,cutoff)
    ext=r.expert_vectors(lookup,t,pid)
    report={"scope":"Research only; production unchanged","evaluation_years":[v for v in years if v>=2022],
        "cutoff":cutoff,"coverage":coverage,"external_cap":r.EXTERNAL_CAP,"external_status":note,
        "selection_objective":"50% all-player MAE across six scoring formats + 50% custom full PPR MAE on champion-projected top N",
        "specs":SPECS,"folds":[]}
    for yr in report["evaluation_years"]:
        valyr=max(v for v in years if v<yr)
        tr=np.flatnonzero(t<valyr);va=np.flatnonzero(t==valyr);te=np.flatnonzero(t==yr);past=np.flatnonzero(t<yr)
        base,bs,ep=m.fit(s0,x0,y4,tr,va)
        valid={"existing_gru":m.predict(base,bs,s0[va],x0[va]),"historical":b[va]}
        base,bs,_=m.fit(s0,x0,y4,past,epochs=ep)
        test={"existing_gru":m.predict(base,bs,s0[te],x0[te]),"historical":b[te]}
        epochs={"existing_gru":ep}
        for label,spec in SPECS.items():
            ss,xx=subset(s,x,spec[0])
            net,sc,n=fit(ss,xx,y,bscore,pos,t,tr,va,spec)
            valid[label]=infer(net,sc,ss[va],xx[va])
            net,sc,_=fit(ss,xx,y,bscore,pos,t,past,None,spec,epochs=n)
            test[label]=infer(net,sc,ss[te],xx[te]);epochs[label]=n
            print("Finished",yr,label,n,flush=True)
        fold={"year":yr,"validation_year":valyr,"epochs":epochs,"positions":{}}
        for k in m.POS:
            vi=pos[va]==k;ti=pos[te]==k
            yy=actual[va][vi];yt=actual[te][ti];y4v=y4[va][vi]
            vv={l:v[vi] for l,v in valid.items()};tt={l:v[ti] for l,v in test.items()}
            ch=min(("existing_gru","historical"),key=lambda l:np.abs(yy-scoring(vv[l])).mean())
            vv["champion"]=vv[ch];tt["champion"]=tt[ch]
            common=common_indices(vv["champion"],k);common_t=common_indices(tt["champion"],k)
            label,w=pick_ensemble(yy,vv,common)
            vv["ensemble"]=(1-w)*vv["champion"]+w*vv[label]
            tt["ensemble"]=(1-w)*tt["champion"]+w*tt[label]
            # Isolate bias correction on the champion, and test it on the ensemble separately.
            calibration={}
            for source in ("champion","ensemble"):
                delta,shrink=choose_calibration(y4v,yy,vv[source],common)
                name2=source+"_calibrated"
                vv[name2]=vv[source].copy();tt[name2]=tt[source].copy()
                vv[name2][common]=calibrate(vv[source][common],delta,shrink)
                tt[name2][common_t]=calibrate(tt[source][common_t],delta,shrink)
                calibration[source]={"delta":delta.tolist(),"shrink":shrink}
            # Select internal champion vs candidate by past validation only.
            choices=["champion",*SPECS.keys(),"ensemble","champion_calibrated","ensemble_calibrated"]
            selected=min(choices,key=lambda l:local_loss(yy,scoring(vv[l]),common))
            vv["selected_internal"]=vv[selected];tt["selected_internal"]=tt[selected]
            # External consensus already capped collectively; weight selected by validation only.
            ev=ext[va][vi];et=ext[te][ti];ok=np.isfinite(ev).all(1)
            weight=0.
            if ok.sum()>=20:
                weight=min(r.WEIGHTS,key=lambda z:local_loss(yy,r.mix(scoring(vv[selected]),ev,z),common))
            result={"champion_method":ch,"ensemble_method":label,"ensemble_weight":w,
                    "calibration":calibration,"selected_method":selected,"expert_weight":weight,
                    "expert_validation_matches":int(ok.sum()),"expert_test_matches":int(np.isfinite(et).all(1).sum())}
            preds={l:scoring(v) for l,v in tt.items()}
            preds["selected_with_expert"]=r.mix(preds["selected_internal"],et,weight)
            for l,p in preds.items():result[l]=r.stats(yt,p,preds["champion"],pid[te][ti],r.DEPTH[k])
            fold["positions"][k]=result
        report["folds"].append(fold)
        print("Completed ablation evaluation",yr,flush=True)
    labels=["champion",*SPECS.keys(),"ensemble","champion_calibrated","ensemble_calibrated","selected_internal","selected_with_expert"]
    report["summary"]={k:{l:{metric:round(float(np.mean([f["positions"][k][l][metric] for f in report["folds"]])),4)
         for metric in METRICS} for l in labels} for k in m.POS}
    out=ROOT/"research-output";out.mkdir(exist_ok=True)
    (out/"ablation-report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("SUMMARY",json.dumps(report["summary"],indent=2),flush=True)
    print("FOLD CHOICES",json.dumps([{"year":f["year"],"positions":{k:{a:v[a] for a in ("selected_method","ensemble_method","ensemble_weight","expert_weight")} for k,v in f["positions"].items()}} for f in report["folds"]]),flush=True)
    print(note)

def self_test():
    r.self_test()
    rng=np.random.default_rng(42);n=len(r.FEATS)
    s=rng.random((32,8,n+1)).astype("float32");s[:,:,-1]=1
    x=rng.random((32,4*n+9)).astype("float32");y=rng.random((32,len(r.SCALE))).astype("float32")
    pos=np.array(m.POS*8);t=np.array([2022]*16+[2023]*16);b=scoring(r.four(y))
    a,c=subset(s,x,"base");assert a.shape[2]==len(m.FEATS)+1 and c.shape[1]==4*len(m.FEATS)+9
    for label in ("direct_control","individual_outputs_only","starter_weighted_enhanced"):
        spec=SPECS[label];a,c=subset(s,x,spec[0])
        net,sc,ep=fit(a,c,y,b,pos,t,np.arange(24),np.arange(24,32),spec,epochs=2)
        assert infer(net,sc,a,c).shape==(32,4)
    assert np.all(starter_weights(b,pos,t,np.arange(16))[16:]==1)
    p=np.ones((3,4),dtype=np.float32);q=scoring(p)
    assert pick_ensemble(q,{"champion":p,"bad":p*2},np.arange(3))==("champion",0.)
    delta,w=choose_calibration(p,q,p,np.arange(3));assert w==0 and np.allclose(delta,0)
    print("Ablation, starter weighting, calibration, ensemble smoke tests passed")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    p.add_argument("--expert-csv",type=Path,default=ROOT/"research"/"expert-preseason.csv")
    args=p.parse_args()
    if args.self_test:self_test()
    else:run(args.expert_csv)
