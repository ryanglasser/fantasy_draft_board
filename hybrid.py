"""Production hybrid: validated selection policy for QB/RB/WR, original TE/DST."""
# READING GUIDE: This is the daily production entry point. It calls the original
# pipeline, fits the candidate models, selects methods by position and writes
# projections.json. Draft value and simulated draft priority are computed separately
# in the browser; this module forecasts football performance.
import argparse,json
import free_data
from pathlib import Path
import numpy as np
import pandas as pd
import model as m
import accuracy_research as r
import accuracy_ablation as a

# Only QB, RB and WR are replaced by the optimized selection policy.
# TE and D/ST remain outputs of the original production pipeline.
OPT=("QB","RB","WR")
# Verified rolling 2022–25 out-of-sample results from run 49429861257.
# These describe the selection POLICY, not a fixed architecture or a 2027 forecast.
# These numbers are a stored reference report, not training labels or live model
# performance. They let the website distinguish historical test results from today's
# validation-based choices.
REFERENCE={
    "QB":{"existing_mae":4.8186,"optimized_mae":4.5348,"existing_top_mae":9.7043,"optimized_top_mae":9.2464,"existing_custom_ppr_mae":6.3618,"optimized_custom_ppr_mae":6.0264},
    "RB":{"existing_mae":2.2157,"optimized_mae":2.1941,"existing_top_mae":3.5501,"optimized_top_mae":3.4766,"existing_custom_ppr_mae":2.4247,"optimized_custom_ppr_mae":2.4037},
    "WR":{"existing_mae":1.8075,"optimized_mae":1.7396,"existing_top_mae":3.6562,"optimized_top_mae":3.5120,"existing_custom_ppr_mae":2.1716,"optimized_custom_ppr_mae":2.0910},
    "TE":{"existing_mae":1.2664,"optimized_mae":1.2802,"existing_top_mae":2.5879,"optimized_top_mae":2.7187,"existing_custom_ppr_mae":1.5486,"optimized_custom_ppr_mae":1.5588}
}

# ENSEMBLE: Inputs are dictionaries of candidate predictions (vv = validation;
# tt = future), validation scoring labels yy, four-component labels y4v, and position k.
def select_position(vv,tt,yy,y4v,k):
    """Same selection and calibration rule as the historical ablation experiment."""
    # Compare the two original methods using validation MAE to establish a champion.
    ch=min(("existing_gru","historical"),key=lambda l:np.abs(yy-a.scoring(vv[l])).mean())
    # Copy the dictionaries so adding new ensemble entries does not change the caller's keys.
    vv=dict(vv);tt=dict(tt)
    vv["champion"]=vv[ch];tt["champion"]=tt[ch]
    # Identify the champion's top-N players for validation and the future forecast
    # separately. Selection uses observed validation outcomes, never future outcomes.
    common=a.common_indices(vv["champion"],k)
    common_t=a.common_indices(tt["champion"],k)
    # Select one candidate and a mixing weight by validation error. Apply that exact
    # weight to both sets of predictions. The models remain independently trained.
    label,w=a.pick_ensemble(yy,vv,common)
    vv["ensemble"]=(1-w)*vv["champion"]+w*vv[label]
    tt["ensemble"]=(1-w)*tt["champion"]+w*tt[label]
    # Calibration estimates systematic component errors from validation predictions.
    # Store correction strengths and residuals so the choice is inspectable.
    calibration={}
    # Consider bias correction for the original champion and for the blend. Apply the
    # correction to each dataset's own projected top-N group.
    for source in ("champion","ensemble"):
        delta,shrink=a.choose_calibration(y4v,yy,vv[source],common)
        dest=source+"_calibrated"
        vv[dest]=vv[source].copy();tt[dest]=tt[source].copy()
        vv[dest][common]=a.calibrate(vv[source][common],delta,shrink)
        tt[dest][common_t]=a.calibrate(tt[source][common_t],delta,shrink)
        calibration[source]={"delta":delta.tolist(),"shrink":float(shrink)}
    # The final selection may be a single network, historical champion, a mixture,
    # or a calibrated version. There is no requirement to use an ensemble if it loses.
    choices=["champion",*a.SPECS.keys(),"ensemble","champion_calibrated","ensemble_calibrated"]
    # The selected method minimizes the draft-oriented validation objective for this position.
    chosen=min(choices,key=lambda l:a.local_loss(yy,a.scoring(vv[l]),common))
    # Record the decision and validation errors. No external expert points enter production.
    info={"selected_method":chosen,"champion_method":ch,"ensemble_method":label,
          "ensemble_weight":float(w),"calibration":calibration,
          "selection_validation_loss":a.local_loss(yy,a.scoring(vv[chosen]),common),
          "champion_validation_loss":a.local_loss(yy,a.scoring(vv["champion"]),common),
          "external_weight":0.}
    return tt[chosen],info

# Convert the selected four-component vector into the website's existing data schema.
# Keep passing components separate so the browser can recompute custom scoring.
def apply_rate(p,rate,g,year):
    # Validate numerical shape and values before writing them. Count outputs must be nonnegative.
    if rate.shape!=(4,) or not np.isfinite(rate).all() or (rate[1:]<0).any():
        raise ValueError("Invalid forecast component vector")
    # The component vector, not a multiplier, drives the existing custom scoring UI.
    points=m.scores(rate[None])[0]
    # The per-game expectation is multiplied by 17 to obtain the season projection;
    # weekly_schedule handles actual bye weeks when the schedule is available.
    per=[round(float(v),3) for v in points]
    p.update(per_game=per,total=[round(v*17,3) for v in per],
             passing_yards=round(float(rate[2]),4),passing_tds=round(float(rate[3]),4),
             weekly=m.weekly_schedule(g,year,p["team"],per))

# PRODUCTION WORKFLOW: Run the original pipeline first and then replace only the
# three approved positions with outputs of the validated selection procedure.
def fit_fold(arrays,valyr,target):
    """Reuse the production selection procedure in every historical fold."""
    s,x,s0,x0,b,y,pos,t,pid,name=arrays
    fs,fx,fs0,fx0,fb=target
    tr=np.flatnonzero(t<valyr);va=np.flatnonzero(t==valyr);past=np.flatnonzero(t<=valyr)
    y4=r.four(y);bscore=a.scoring(b)
    # Fit the original GRU on the chronological training subset to obtain validation outputs.
    base,bs,ep=m.fit(s0,x0,y4,tr,va)
    valid={"existing_gru":m.predict(base,bs,s0[va],x0[va]),"historical":b[va]}
    # Refit the original comparison network on all completed target seasons at its chosen epoch.
    base,bs,_=m.fit(s0,x0,y4,past,epochs=ep)
    future={"existing_gru":m.predict(base,bs,fs0,fx0),"historical":fb}
    epochs={"existing_gru":ep}
    # Repeat for all nine candidate specifications. Each has its own trained parameters,
    # feature selection, preprocessing and validation-selected training duration.
    for label,spec in a.SPECS.items():
        # Apply the same feature family to historical training inputs and future inputs.
        ss,xx=a.subset(s,x,spec[0]);sf,xf=a.subset(fs,fx,spec[0])
        net,sc,n=a.fit(ss,xx,y,bscore,pos,t,tr,va,spec)
        # Save validation predictions before refitting so they can be used for method selection.
        valid[label]=a.infer(net,sc,ss[va],xx[va])
        # Refit with all eligible labels, then predict the upcoming season from its input snapshot.
        net,sc,_=a.fit(ss,xx,y,bscore,pos,t,past,None,spec,epochs=n)
        future[label]=a.infer(net,sc,sf,xf);epochs[label]=n
        print("Production candidate fitted:",label,n,flush=True)
    return valid,future,epochs


def run(year):
    # Original model generates the exact same TE and D/ST forecasts as before.
    # Staged Pages output is not published until this entire hybrid build succeeds.
    m.run(year)
    # Load the original JSON as a starting point for the hybrid projection file.
    file=m.SITE/"projections.json"
    data=json.loads(file.read_text())
    # Save the exact original records for all other positions; compare them again at the end.
    untouched={p["id"]:json.dumps(p,sort_keys=True) for p in data["players"] if p["position"] not in OPT}
    # Verify that both stages use the same completed-week cutoff so forecasts cannot
    # mix data from two different points in time.
    g=m.schedule();cutoff=m.complete_week(g,year-1)
    if cutoff!=data["prior_cutoff_week"]:raise ValueError("Data changed mid-build; rerun with consistent cutoff")
    # Only completed seasons contribute supervised target labels; recent unfinished seasons
    # can provide input features but not a full-season label.
    years=[y for y in range(2018,year) if m.full_season(g,y)]
    if len(years)<4:raise ValueError("Not enough historical seasons")
    raw=pd.concat([r.load_stats(y) for y in range(min(years)-2,year)],ignore_index=True)
    h=r.enrich(raw[raw.game_id.isin(set(g.loc[g.finished,"game_id"]))])
    # Build aligned original and enhanced feature representations and coverage metadata.
    arrays,coverage=r.panel(h,g,years,cutoff)
    s,x,s0,x0,b,y,pos,t,pid,name=arrays
    # Derive the six scoring-format baseline, four-component target and actual scoring vectors.
    y4=r.four(y);actual=r.category_scores(y)
    # Use the most recent completed season to select current models; use earlier seasons
    # for initial fitting. The final refit includes the validation year.
    valyr=years[-1];va=np.flatnonzero(t==valyr)
    # Production validation is the latest completed season; refit includes it.
    # Prior rolling metrics remain separate, never describe validation as untouched test.
    # Build current forecast inputs with both feature representations.
    snap=r.snapshot(h,g,year,cutoff);old=m.snapshot(h,year,cutoff,g)
    # Restrict replacements to currently ranked players in the three optimized positions.
    rows=[p for p in data["players"] if p["position"] in OPT]
    if not rows or any(p["id"] not in snap or p["id"] not in old for p in rows):
        raise ValueError("Missing optimized-player snapshot")
    ids=[p["id"] for p in rows];fp=np.array([p["position"] for p in rows])
    # Stack player snapshots into batched arrays in identical player-ID order.
    fs=np.stack([snap[i][0] for i in ids]);fx=np.stack([snap[i][1] for i in ids])
    fs0=np.stack([old[i][0] for i in ids]);fx0=np.stack([old[i][1] for i in ids])
    fb=np.stack([old[i][2] for i in ids])
    valid,future,epochs=fit_fold(arrays,valyr,(fs,fx,fs0,fx0,fb))
    # Optional feeds must never prevent the original forecast from publishing.
    try:
        reference={}
        report,trial=free_data.upgrade(m,a,arrays,year,cutoff,ids,fp,fs,fx,fit_fold,select_position,OPT,reference)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        report,trial={"enabled":[],"error":str(exc)[:250]},None
        print("Tracking skipped:",exc,flush=True)
    data["tracking"]=report
    # A failed optional source leaves the already validated projections intact.
    additions={}
    if "folds" in report:
        try:
            import opportunity
            data["opportunity"],additions=opportunity.experiment(
                m,a,arrays,h,year,cutoff,reference,report["enabled"],rows,snap,data["players"])
            for position,method in data["opportunity"]["selected"].items():
                folds=data["opportunity"]["folds"][position]
                for label in dict.fromkeys(["Baseline",method]):
                    average=np.mean([scores[label] for scores in folds.values()],axis=0)
                    print("Opportunity MAE",position,label,average.tolist(),flush=True)
            data["sources"].append("nflverse snap counts, weekly rosters, birthdays and play-by-play")
        except Exception as exc:
            import traceback
            traceback.print_exc()
            additions={}
            print("::warning::Opportunity comparison skipped",str(exc)[:200],flush=True)
            data["opportunity"]={"error":"Comparison unavailable. Previous models retained."}
    choices={}
    # Choose a model or blend separately for quarterbacks, running backs and wide receivers.
    for k in OPT:
        vi=pos[va]==k;fi=fp==k
        if not vi.any() or not fi.any():raise ValueError("Missing position")
        vv={l:v[vi] for l,v in valid.items()};tt={l:v[fi] for l,v in future.items()}
        rates,info=select_position(vv,tt,actual[va][vi],y4[va][vi],k)
        if k in report["enabled"]:
            rates=.75*rates+.25*trial[fi]
            info["tracking_weight"]=.25
        choices[k]=info
        # Maintain alignment between output vectors and current roster records.
        for p,rate in zip([rows[i] for i in np.flatnonzero(fi)],rates):
            if p["id"] in additions:
                rate=.75*rate+.25*additions[p["id"]]
                info["opportunity_method"]=data["opportunity"]["selected"][k]
            apply_rate(p,rate,g,year)
            p["model"]="Optimized: "+info["selected_method"].replace("_"," ")
            if k in report["enabled"]:p["model"]+=" + tracking"
            if p["id"] in additions:p["model"]+=" + "+info["opportunity_method"]
        print("Production selection",k,json.dumps(info),flush=True)
    # An integration invariant: the hybrid must not modify any original TE or D/ST record.
    assert untouched=={p["id"]:json.dumps(p,sort_keys=True) for p in data["players"] if p["position"] not in OPT}
    if len([p for p in data["players"] if p["position"]=="DST"])!=32:raise ValueError("Defense count changed")
    # Attach current model-selection metadata and the separate rolling backtest reference.
    data["hybrid"]={"version":"validated-hybrid-v1","validation_season":valyr,
        "training_target_seasons":years,"epochs":epochs,"choices":choices,"external_weight":0.,
        "reference_years":[2022,2023,2024,2025],"reference_run":49429861257,
        "reference_metrics":REFERENCE,"coverage":coverage,
        "note":"Reference results are historical out-of-sample averages for the selection policy; latest validation chooses today's models. TE/DST retain the original pipeline."}
    data["sources"].append("nflverse advanced player and historical team usage statistics")
    # Audit actual final draft-board rank using all six scoring formats.
    for p in data["players"]:
        if m.roster_name_key(p["name"],True)=="travisetienne":
            for reception in (0,1,2):
                for custom in (False,True):
                    def score(q):
                        return q["per_game"][reception]+(.06*q.get("passing_yards",0)+2*q.get("passing_tds",0) if custom else 0)
                    group=sorted((q for q in data["players"] if q["position"]==p["position"]),key=lambda q:(-score(q),q["name"]))
                    rank=next(i+1 for i,q in enumerate(group) if q["id"]==p["id"])
                    print("Etienne final audit:",p["name"],p["team"],"reception_format",reception,"custom_passing",custom,"rank",rank,"PPG",round(score(p),3),flush=True)
    for p in data["unranked"]:
        if m.roster_name_key(p["name"],True)=="travisetienne":print("Etienne still unranked:",json.dumps(p),flush=True)
    free_data.market(m,data,year)
    data["updated"]=m.NOW.isoformat()
    # Serialize to a temporary file and replace the output only after successful writing.
    # The GitHub Actions workflow publishes the website only if the build succeeds.
    tmp=file.with_suffix(".tmp");tmp.write_text(json.dumps(data,allow_nan=False,separators=(",",":")))
    tmp.replace(file)
    print("Hybrid ready:",len(rows),"optimized players; unchanged TE/DST:",len(untouched),flush=True)

# Integration smoke tests exercise the underlying modules and verify selection,
# custom scoring conversion and bye-week handling with small deterministic examples.
def self_test():
    import unittest
    m.self_test();a.self_test()
    tests = unittest.defaultTestLoader.loadTestsFromNames(["test_opportunity","test_free_data"])
    if not unittest.TextTestRunner().run(tests).wasSuccessful():
        raise AssertionError("Forecast input checks failed")
    v=np.array([[12.,2.,200.,1.],[8.,1.,100.,.5]],dtype=np.float32)
    vv={l:v.copy() for l in ("existing_gru","historical",*a.SPECS)}
    pred,info=select_position(vv,vv,a.scoring(v),v,"QB")
    assert np.allclose(pred,v) and info["external_weight"]==0 and info["selected_method"]=="champion"
    g=pd.DataFrame({"season":[2027]*17,"home_team":["KC"]*17,"away_team":["BUF"]*17,
                    "week":[w for w in range(1,19) if w!=8]})
    p={"team":"KC","position":"QB"}
    apply_rate(p,np.array([15.,2.,250.,2.]),g,2027)
    assert p["per_game"]==[15.,16.,17.] and p["total"]==[255.,272.,289.]
    assert p["weekly"][7]["opponent"]=="BYE"
    print("Production hybrid selection and scoring tests passed")

# The --self-test option runs small tests; normal execution performs the daily forecast.
# The default forecast-year rule advances to the next season from September onward.
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    p.add_argument("--season",type=int,default=m.NOW.year+int(m.NOW.month>=9))
    args=p.parse_args()
    if args.self_test:self_test()
    else:run(args.season)
