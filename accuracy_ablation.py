"""Ablations, starter weighting, calibration and ensembles; no production writes."""
# READING GUIDE: Ablation studies compare related model variants by changing inputs,
# outputs or weighting. These helpers are also used by hybrid.py in production.
import argparse, copy, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import model as m
import accuracy_research as r

ROOT=Path(__file__).resolve().parent
# Discrete candidate mixture weights and calibration strengths constrain the search.
# A grid search tests each allowed value rather than optimizing unrestricted weights.
BLENDS=(0.,.25,.5,.75,1.)
SHRINK=(0.,.25,.5,1.)
# The candidate and direct-output experiments share the same missing-history treatment.
# The original champion is an additional control, not used as the ablation baseline.
# Each specification is (feature family, individual-stat output?, opportunity loss
# weighting?, starter-example weighting?). Nine combinations test distinct hypotheses.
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

# Extract only the chosen feature families from both sequence and context arrays.
# Preserve the mask, availability information and position indicators in every variant.
def subset(s,x,kind):
    # Each context contains four feature blocks followed by availability flags and position.
    n=len(r.FEATS);base=len(m.FEATS);adv=len(r.ADV)
    if x.shape[1]!=4*n+9:raise ValueError("Unexpected context shape")
    # All variants use the original base features; append optional groups by experiment.
    keep=list(range(base))
    if kind in ("opportunity","all"):keep+=list(range(base,base+adv))
    if kind in ("team","all"):keep+=list(range(base+adv,n))
    return s[:,:,keep+[n]],x[:,[i+k*n for k in range(4) for i in keep]+list(range(4*n,4*n+9))]

# A configurable GRU with the same dense architecture but variable input widths and
# output dimension (4 direct outputs or 13 individual-stat outputs).
class Net(nn.Module):
    def __init__(self,nseq,nctx,category):
        super().__init__()
        self.category=category
        # The sequence width depends on selected features, but the recurrent state has 32 units.
        self.gru=nn.GRU(nseq,32,batch_first=True)
        # Concatenate the final recurrent state and static context before three dense layers.
        self.head=nn.Sequential(nn.Linear(32+nctx,128),nn.LayerNorm(128),nn.ReLU(),
            nn.Dropout(.2),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.15),
            nn.Linear(64,32),nn.ReLU(),nn.Linear(32,len(r.SCALE) if category else 4))
    def forward(self,s,x):
        z=self.head(torch.cat([self.gru(s)[1][-1],x],1))
        # Signed residual for category model, otherwise original nonnegative outputs.
        return torch.cat([z[:,:1],nn.functional.softplus(z[:,1:])],1) if self.category else nn.functional.softplus(z)

# Restore prediction units after inference. For category models enforce basic count
# constraints, then reduce to four common components to support comparison and blending.
def infer(net,sc,s,x):
    net.eval()
    with torch.no_grad():
        v=net(*r.tensorize(s,x,sc)).numpy()*(r.SCALE if net.category else m.SCALE)
    if net.category:
        v[:,1]=np.minimum(v[:,1],v[:,4]);v[:,7]=np.minimum(v[:,7],v[:,6])
        v=r.four(v)
    # Return component vector so blends remain consistent under any passing/PPR scoring.
    return v

# Translate a four-component forecast into six scoring-format point predictions.
def scoring(v):return r.standard_to_scores(v)

# Validation error gives equal weight to each represented position. For each position,
# half the score is all-player MAE and half is top-N custom full-PPR MAE.
# This reduces the dominance of numerous lower-ranked players in model selection.
def objective(y,p,base,pos):
    # Equal position weighting; 50% all-player error, 50% common projected starters.
    vals=[]
    # The best combination can differ across positions even though the candidate networks
    # are trained across all offensive positions.
    for k in m.POS:
        idx=np.flatnonzero(pos==k)
        if not len(idx):continue
        # The top group is chosen by baseline predictions, not by actual future fantasy points.
        top=idx[np.argsort(-base[idx,5],kind="stable")[:r.DEPTH[k]]]
        vals.append(.5*np.abs(y[idx]-p[idx]).mean()+.5*np.abs(y[top,5]-p[top,5]).mean())
    return float(np.mean(vals))

# This is example weighting during training, distinct from weighting output categories.
# Projected draft-relevant rows receive twice the loss weight of other training rows.
def starter_weights(b,pos,t,ids):
    # Starter status uses only prior-season predictions, never target-year outcomes.
    w=np.ones(len(b),dtype=np.float32)
    for year in np.unique(t[ids]):
        for k in m.POS:
            ix=ids[(t[ids]==year)&(pos[ids]==k)]
            top=ix[np.argsort(-b[ix,5],kind="stable")[:r.DEPTH[k]]]
            w[top]=2.
    return w

# TRAINING: Each specification changes the data/target representation or loss,
# while retaining a common training procedure for reasonably comparable experiments.
def fit(s,x,y,b,pos,t,train,val,spec,epochs=100):
    # Unpack the four switches defining a particular ablation.
    kind,category,opportunity,starter=spec
    torch.manual_seed(42);rng=np.random.default_rng(42)
    sc=r.preprocess(s,x,train);st,xt=r.tensorize(s,x,sc)
    # Choose target dimensions and scale factors consistently with the network output.
    scale=torch.from_numpy(r.SCALE if category else m.SCALE)
    target=y if category else r.four(y)
    yt=torch.from_numpy((target/scale.numpy()).astype("float32"))
    # Choose weights per training example (starter emphasis) and per output column
    # (opportunity emphasis). These are two independent ways to modify the loss.
    weights=torch.from_numpy(starter_weights(b,pos,t,train) if starter else np.ones(len(y),dtype=np.float32))
    lw=r.LOSS_W if category and opportunity else torch.ones(len(scale))
    net=Net(s.shape[2],x.shape[1],category);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    best=float("inf");chosen=0;state=None
    # Train for up to 100 epochs with shuffled mini-batches and optional early stopping.
    for ep in range(1,epochs+1):
        net.train();order=rng.permutation(train)
        for start in range(0,len(order),256):
            j=order[start:start+256];opt.zero_grad();p=net(st[j],xt[j])
            # Compute category/direct-output loss separately for each training row.
            loss=(nn.functional.smooth_l1_loss(p,yt[j],reduction="none",beta=.4)*lw).mean(1)
            # Category models also learn the resulting fantasy points via the auxiliary scoring loss.
            if category:
                loss+=.35*nn.functional.smooth_l1_loss((p*scale)@r.SW/15,(yt[j]*scale)@r.SW/15,reduction="none",beta=.3).mean(1)
            # Weight the example losses and normalize by the sum of weights in this mini-batch.
            loss=(loss*weights[j]).sum()/weights[j].sum()
            # Calculate gradients, clip their norm, and use AdamW to update parameters.
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
        # Evaluate the candidate with the common draft-oriented objective, rather than using
        # training loss to select the epoch.
        if val is not None:
            score=objective(r.category_scores(y[val]),scoring(infer(net,sc,s[val],x[val])),b[val],pos[val])
            if not np.isfinite(score):raise ValueError("Non-finite validation loss")
            if score<best-1e-4:best=score;chosen=ep;state=copy.deepcopy(net.state_dict())
            if ep-chosen>=9:break
    if val is not None:net.load_state_dict(state)
    return net,sc,chosen if val is not None else epochs

# POSITION-SPECIFIC SELECTION: The same 50/50 all-player versus top-N error tradeoff
# for a single position, using a preselected comparison cohort.
def local_loss(y,p,common):
    return float(.5*np.abs(y-p).mean()+.5*np.abs(y[common,5]-p[common,5]).mean())

# Add a fraction of the estimated systematic component error; clamp nonnegative
# count outputs so calibration cannot produce negative receptions or passing counts.
def calibrate(v,delta,shrink):
    p=v+shrink*delta
    p[:,1:]=np.maximum(0,p[:,1:])
    return p

# Combine two predictions with a convex combination: (1-w)*champion + w*candidate.
# This is a mathematical combination of independently trained models, not another GRU.
# The weight and candidate are chosen on the validation data.
def pick_ensemble(y,valid,common):
    # Pairwise blends with the champion. No evaluation-season outcomes used.
    base=valid["champion"];best=("champion",0.);loss=local_loss(y,scoring(base),common)
    for name,v in valid.items():
        if name=="champion":continue
        for w in BLENDS[1:]:
            z=local_loss(y,scoring((1-w)*base+w*v),common)
            if z<loss-1e-8:best=(name,w);loss=z
    return best

# Calibration uses the median actual-minus-predicted component error, which is less
# sensitive to outliers than the mean. A bounded grid of shrinkage factors is tested.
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

# Select the draft-relevant cohort by the champion's custom full-PPR forecast.
def common_indices(v,k):
    return np.argsort(-scoring(v)[:,5],kind="stable")[:r.DEPTH[k]]

# Reject expert data published after the matching forecast cutoff. This is stricter
# than checking only whether data preceded the beginning of the target season.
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

# ROLLING BACKTEST: Evaluate the entire model-selection procedure using seasons 2022+
# without writing production projections.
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
    # Set up a new chronological fold for each target season.
    for yr in report["evaluation_years"]:
        valyr=max(v for v in years if v<yr)
        tr=np.flatnonzero(t<valyr);va=np.flatnonzero(t==valyr);te=np.flatnonzero(t==yr);past=np.flatnonzero(t<yr)
        # Train the original comparison network using older data and a preceding validation year.
        base,bs,ep=m.fit(s0,x0,y4,tr,va)
        valid={"existing_gru":m.predict(base,bs,s0[va],x0[va]),"historical":b[va]}
        # Refit on every season before the test year with the chosen epoch count.
        base,bs,_=m.fit(s0,x0,y4,past,epochs=ep)
        test={"existing_gru":m.predict(base,bs,s0[te],x0[te]),"historical":b[te]}
        epochs={"existing_gru":ep}
        # Train each independently specified model, save its validation prediction, then refit
        # and predict the held-out target season. Keep both sets of predictions separate.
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
            # Slice prediction dictionaries to just the current position; vv is validation, tt test.
            vv={l:v[vi] for l,v in valid.items()};tt={l:v[ti] for l,v in test.items()}
            # Select the original comparison champion by validation error: GRU or historical rate.
            ch=min(("existing_gru","historical"),key=lambda l:np.abs(yy-scoring(vv[l])).mean())
            vv["champion"]=vv[ch];tt["champion"]=tt[ch]
            common=common_indices(vv["champion"],k);common_t=common_indices(tt["champion"],k)
            # Use validation outcomes to pick the strongest pairwise blend, then apply exactly
            # the same weight to test predictions without consulting their realized results.
            label,w=pick_ensemble(yy,vv,common)
            vv["ensemble"]=(1-w)*vv["champion"]+w*vv[label]
            tt["ensemble"]=(1-w)*tt["champion"]+w*tt[label]
            # Isolate bias correction on the champion, and test it on the ensemble separately.
            calibration={}
            # Fit calibration separately to the champion and the blend; evaluate both alternatives.
            for source in ("champion","ensemble"):
                delta,shrink=choose_calibration(y4v,yy,vv[source],common)
                name2=source+"_calibrated"
                vv[name2]=vv[source].copy();tt[name2]=tt[source].copy()
                vv[name2][common]=calibrate(vv[source][common],delta,shrink)
                tt[name2][common_t]=calibrate(tt[source][common_t],delta,shrink)
                calibration[source]={"delta":delta.tolist(),"shrink":shrink}
            # Select internal champion vs candidate by past validation only.
            choices=["champion",*SPECS.keys(),"ensemble","champion_calibrated","ensemble_calibrated"]
            # Choose the final internal method by validation loss; the test set has no vote.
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
            # Calculate all reported historical metrics only after the choices are fixed.
            preds={l:scoring(v) for l,v in tt.items()}
            preds["selected_with_expert"]=r.mix(preds["selected_internal"],et,weight)
            for l,p in preds.items():result[l]=r.stats(yt,p,preds["champion"],pid[te][ti],r.DEPTH[k])
            fold["positions"][k]=result
        report["folds"].append(fold)
        print("Completed ablation evaluation",yr,flush=True)
    labels=["champion",*SPECS.keys(),"ensemble","champion_calibrated","ensemble_calibrated","selected_internal","selected_with_expert"]
    # Summarize the rolling out-of-sample evaluation by averaging each metric over years.
    report["summary"]={k:{l:{metric:round(float(np.mean([f["positions"][k][l][metric] for f in report["folds"]])),4)
         for metric in METRICS} for l in labels} for k in m.POS}
    out=ROOT/"research-output";out.mkdir(exist_ok=True)
    (out/"ablation-report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("SUMMARY",json.dumps(report["summary"],indent=2),flush=True)
    print("FOLD CHOICES",json.dumps([{"year":f["year"],"positions":{k:{a:v[a] for a in ("selected_method","ensemble_method","ensemble_weight","expert_weight")} for k,v in f["positions"].items()}} for f in report["folds"]]),flush=True)
    print(note)

# Small numerical tests check feature shapes, training and inference interfaces,
# example weights, and that blending/calibration do not alter a perfect prediction.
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

# Standalone research entry point; importing the module exposes its reusable helpers.
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    p.add_argument("--expert-csv",type=Path,default=ROOT/"research"/"expert-preseason.csv")
    args=p.parse_args()
    if args.self_test:self_test()
    else:run(args.expert_csv)
