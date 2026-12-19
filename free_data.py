"""Optional free sources. No accounts, credentials, subscriptions or paid fallbacks."""
import io
import re
import json
import numpy as np
import pandas as pd

# Weekly measures, not season totals. Only observed weeks can contribute.
FEEDS = {
    "nextgen_stats/ngs_passing": ["completion_percentage_above_expectation", "avg_time_to_throw", "avg_intended_air_yards"],
    "nextgen_stats/ngs_rushing": ["rush_yards_over_expected_per_att", "efficiency", "percent_attempts_gte_eight_defenders"],
    "nextgen_stats/ngs_receiving": ["avg_separation", "avg_cushion", "avg_yac_above_expectation"],
    "espn_data/qbr_week_level": ["qbr_total"],
}


def weekly(frame, columns, cutoff):
    keys = frame.rename(columns={"player_gsis_id":"gsis_id", "game_week":"week"}).copy()
    keys["week"] = pd.to_numeric(keys.week.astype(str).str.extract(r"(?i)^\s*(?:week\s*)?(\d+)\s*$", expand=False), errors="coerce")
    # Week zero contains season summaries, including games after an early cutoff.
    keys = keys[keys.season_type.str.lower().isin(["regular","reg","regular season"]) &
                keys.week.between(1, cutoff)].dropna(subset=["gsis_id"]).copy()
    for col in columns:
        keys[col] = pd.to_numeric(keys[col], errors="coerce").replace([np.inf,-np.inf], np.nan)
    return keys.groupby(["season","gsis_id"])[columns].mean()


def tracking(m, cutoff):
    blocks = []
    for source, columns in FEEDS.items():
        raw = pd.read_parquet(io.BytesIO(m.fetch(m.BASE+source+".parquet").content))
        block = weekly(raw, columns, cutoff)
        if block.empty:
            raise ValueError("No weekly observations for "+source)
        print("Tracking coverage",source,block.groupby(level=0).size().to_dict(),flush=True)
        blocks.append(block)
    return pd.concat(blocks, axis=1)


def features(table, seasons, ids):
    # Each target year uses only the preceding season. Missing measurements are
    # marked explicitly and imputed by the network from training rows only.
    keys = pd.MultiIndex.from_arrays([np.asarray(seasons)-1,ids])
    values = table.reindex(keys).to_numpy(dtype=np.float32)
    return np.column_stack([values,np.isfinite(values).astype(np.float32)])


def decision(folds):
    # Equal weight per season. Both broad errors and errors for the top draft
    # options must improve. The control isolates the effect of the new inputs.
    if sorted(folds) != [2022,2023,2024,2025]:
        return False
    errors = np.array(list(folds.values()),dtype=float)
    if errors.shape != (4,3,2) or not np.isfinite(errors).all():
        return False
    base, control, candidate = errors.mean(axis=0)
    return bool((candidate < base).all() and (candidate < control).all()
                and (errors[:,2,0] < errors[:,0,0]).sum() >= 3)


def evaluate(m, a, arrays, table, fit_fold, select, positions, reference=None):
    s,x,s0,x0,b,y,pos,t,pid,_ = arrays
    extra = features(table,t,pid)
    truth = a.r.category_scores(y)
    report = {}
    # One held-out season at a time. Earlier years train and choose the
    # models. Only after making predictions do we score against that season.
    for year in range(2022,2026):
        va,te = np.flatnonzero(t==year-1),np.flatnonzero(t==year)
        if not len(va) or not len(te):
            raise ValueError("Missing historical season")
        target = (s[te],x[te],s0[te],x0[te],b[te])
        valid,test,_ = fit_fold(arrays, year-1, target)
        trial = candidate(a,arrays,year-1,s[te],x[te],extra,extra[te])
        if reference is not None:
            reference[year] = {}
        for k in positions:
            vi,ti = pos[va]==k,pos[te]==k
            vv = {label:v[vi] for label,v in valid.items()}
            tt = {label:v[ti] for label,v in test.items()}
            baseline,_ = select(vv,tt,truth[va][vi],a.r.four(y[va][vi]),k)
            # Compare a fixed 25% blend against both the existing policy and
            # the very same blend trained without tracking and QBR inputs.
            control = .75*baseline + .25*tt["enhanced"]
            proposed = .75*baseline + .25*trial[ti]
            if reference is not None:
                reference[year][k] = (baseline,proposed)
            top = a.common_indices(baseline,k)
            def score(pred):
                error = np.abs(a.scoring(pred)-truth[te][ti])
                return [float(error.mean()),float(error[top,5].mean())]
            row = [score(pred) for pred in (baseline,control,proposed)]
            report.setdefault(k,{})[year] = row
            print("Tracking fold",year,k,row,flush=True)
    return report


def candidate(a,arrays,valyr,fs,fx,extra,fextra):
    s,x,_,_,b,y,pos,t,_,_ = arrays
    tr,va,past = np.flatnonzero(t<valyr),np.flatnonzero(t==valyr),np.flatnonzero(t<=valyr)
    spec = a.SPECS["enhanced"]
    ss,xx = a.subset(s,x,spec[0])
    sf,xf = a.subset(fs,fx,spec[0])
    xx = np.column_stack([xx,extra])
    args = ss,xx,y,a.scoring(b),pos,t
    _,_,epochs = a.fit(*args,tr,va,spec)
    net,sc,_ = a.fit(*args,past,None,spec,epochs=epochs)
    return a.infer(net,sc,sf,np.column_stack([xf,fextra]))


def upgrade(m,a,arrays,year,cutoff,ids,fp,fs,fx,fit_fold,select,positions,reference=None):
    table = tracking(m,cutoff)
    t,pid = arrays[7:9]
    extra = features(table,t,pid)
    current = features(table,np.full(len(ids),year),ids)
    # Do not activate on missing historical feeds or a stale current season.
    for yr in [2022,2023,2024,2025,year]:
        values = current if yr==year else extra[t==yr]
        if (np.isfinite(values[:,:10]).sum(axis=0)<5).any():
            raise ValueError("Insufficient tracking or QBR coverage for "+str(yr))
    folds = evaluate(m,a,arrays,table,fit_fold,select,positions,reference)
    use = [k for k in positions if decision(folds[k])]
    report = {"folds":folds,"enabled":use,"order":["current","control","tracking"],
              "errors":["six-format MAE","top custom PPR MAE"]}
    print("TRACKING RESULTS",json.dumps(report),flush=True)
    if not use:
        return report,None
    trial = candidate(a,arrays,int(t.max()),fs,fx,extra,current)
    if not np.isfinite(trial).all() or (trial[:,1:]<0).any():
        raise ValueError("Invalid tracking predictions")
    return report,trial


def match_adp(m,players,payload,year,teams):
    meta = payload.get("meta",{})
    # Some responses have no explicit season. In that case require a dated
    # draft sample so an endpoint returning last year's data cannot slip in.
    sample = re.search(r"\b20[0-9]{2}\b", str(meta.get("end_date","")))
    returned_year = meta.get("year",sample.group() if sample else 0)
    if int(returned_year)!=year or int(meta.get("teams",teams))!=teams:
        return {}
    if sample and int(sample.group())!=year:
        return {}
    index = {}
    for p in players:
        key = (m.roster_name_key(p["name"],True),p["position"])
        index.setdefault(key,[]).append(p)
    out = {}
    for row in payload["players"]:
        try:
            value = float(row["adp"])
            key = (m.roster_name_key(row["name"],True),row["position"].upper())
        except (KeyError,TypeError,ValueError,AttributeError):
            continue
        matches = index.get(key,[])
        if len(matches)==1 and 0<value<=2000:
            out[matches[0]["id"]] = value
    return out


def market(m,data,year):
    # Only request the board's season, never substitute last year's draft.
    # The provider updates daily. One request per format for 12-team leagues.
    data["ffc"] = {}
    for mode,slug in enumerate(["standard","half-ppr","ppr"]):
        try:
            url = f"https://fantasyfootballcalculator.com/api/v1/adp/{slug}?teams=12&year={year}"
            payload = m.fetch(url).json()
            meta = payload.get("meta",{})
            if meta.get("type",slug) != slug:
                print("FFC: mismatched format",slug,meta.get("type"))
                continue
            print("FFC sample",slug,meta.get("year"),meta.get("end_date"),flush=True)
            picks = match_adp(m,data["players"],payload,year,12)
            if picks:
                data["ffc"][str(mode)] = {"season":year,"teams":12,"adp":picks}
            print("Fantasy Football Calculator",year,slug,len(picks),flush=True)
        except Exception as exc:
            print("Optional ADP unavailable",slug,str(exc),flush=True)
