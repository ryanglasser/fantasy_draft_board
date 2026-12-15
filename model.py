"""Preseason / next-season expected fantasy scoring. No expert rankings used."""
import argparse, io, json, os, copy
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import torch
from torch import nn
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
BASE = "https://github.com/nflverse/nflverse-data/releases/download/"
POS = ["QB","RB","WR","TE"]
STATS = ["targets","carries","receptions","receiving_yards","rushing_yards",
         "receiving_tds","rushing_tds","attempts","completions","passing_yards",
         "passing_tds","interceptions","fantasy_points","fantasy_points_ppr"]
EXTRA = ["target_share","carry_share","pass_share","yards_per_target","yards_per_carry"]
FEATS = STATS + EXTRA
SCORING = np.array([0., .5, 1.], dtype=np.float32)
TARGETS = ["fantasy_points","receptions","passing_yards","passing_tds"]
SCALE = np.array([20., 8., 250., 2.], dtype=np.float32)
NOW = datetime.now(timezone.utc)
SESSION = requests.Session()
SESSION.mount("https://", HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,
              status_forcelist=[429,500,502,503,504])))
torch.set_num_threads(2)

def fetch(url):
    r = SESSION.get(url, timeout=(15,120))
    r.raise_for_status()
    return r

def team(t):
    return {"JAC":"JAX","WSH":"WAS","LA":"LAR","OAK":"LV","SD":"LAC","STL":"LAR"}.get(t,t)

def stats(year):
    d = pd.read_parquet(io.BytesIO(fetch(BASE+f"stats_player/stats_player_week_{year}.parquet").content))
    if "interceptions" not in d and "passing_interceptions" in d:
        d = d.rename(columns={"passing_interceptions":"interceptions"})
    required = set(STATS+["player_id","position","season","week","season_type","team","game_id"])
    if missing := required-set(d.columns):
        raise ValueError(f"Missing stats columns: {missing}")
    d = d[d.position.isin(POS)&d.season_type.eq("REG")].dropna(subset=["player_id","game_id","team"]).copy()
    d[STATS] = d[STATS].fillna(0)
    d["team"] = d.team.map(team)
    if d.duplicated(["player_id","season","week"]).any():
        raise ValueError("Duplicate player-week records")
    d["display_name"] = d.get("player_display_name",d.get("player_name",""))
    d["player_id"] = d.player_id.astype(str)
    return d[["player_id","position","season","week","team","game_id","display_name"]+STATS]

def schedule():
    g = pd.read_csv(io.BytesIO(fetch(BASE+"schedules/games.csv").content))
    g = g[g.game_type.eq("REG")].copy()
    g["home_team"] = g.home_team.map(team)
    g["away_team"] = g.away_team.map(team)
    g["finished"] = g.home_score.notna()&g.away_score.notna()
    return g

def complete_week(g, year):
    q = g[g.season.eq(year)]
    n = 0
    for w, a in q.groupby("week",sort=True):
        if int(w)!=n+1 or not a.finished.all(): break
        n=int(w)
    return n

def full_season(g, year):
    return complete_week(g,year) >= (18 if year>=2021 else 17)

def avg_team_games(g, year, cutoff):
    # Two team appearances per completed game, across the 32 clubs.
    return max(1., len(g[g.season.eq(year)&g.week.le(cutoff)&g.finished])*2/32)

def enrich(d):
    d = d.copy()
    totals = d.groupby(["season","week","team"])[["targets","carries","attempts"]].transform("sum")
    for col, numerator, denominator in [
        ("target_share",d.targets,totals.targets),("carry_share",d.carries,totals.carries),
        ("pass_share",d.attempts,totals.attempts),("yards_per_target",d.receiving_yards,d.targets),
        ("yards_per_carry",d.rushing_yards,d.carries)]:
        d[col] = np.divide(numerator,denominator,out=np.zeros(len(d)),where=denominator.to_numpy()>0)
    return d.sort_values(["player_id","season","week"])

def snapshot(h, year, cutoff, g):
    """Only games known before target season; include older history after injury."""
    prev = year-1
    d = h[(h.season.eq(prev)&h.week.le(cutoff)) | h.season.eq(prev-1)]
    pden = avg_team_games(g,prev,cutoff)
    oden = avg_team_games(g,prev-1,18)
    out = {}
    for pid,a in d.groupby("player_id",sort=False):
        a = a.sort_values(["season","week"])
        p = a[a.season.eq(prev)]
        o = a[a.season.eq(prev-1)]
        recent = a[FEATS].tail(8).to_numpy(dtype=np.float32)
        seq = np.zeros((8,len(FEATS)+1),dtype=np.float32)
        seq[-len(recent):,:-1]=recent
        seq[-len(recent):,-1]=1
        pos = a.position.iloc[-1]
        pp = p[TARGETS].sum().to_numpy()/pden
        op = o[TARGETS].sum().to_numpy()/oden
        # Context explicitly includes opportunity, usage trends, availability and position.
        context = np.r_[p[FEATS].sum().to_numpy()/pden,
                       o[FEATS].sum().to_numpy()/oden,
                       a[FEATS].tail(3).mean().to_numpy(),
                       a[FEATS].tail(8).mean().to_numpy(),
                       len(p)/pden,len(o)/oden,len(a),
                       [float(pos==v) for v in POS]]
        baseline = np.maximum(0, pp)
        out[str(pid)] = (seq,context.astype(np.float32),baseline.astype(np.float32),pos)
    return out

def dataset(h,g,years,cutoff):
    s,x,b,y,p,t = [],[],[],[],[],[]
    for year in years:
        old_cut = min(cutoff,18 if year-1>=2021 else 17)
        snap = snapshot(h,year,old_cut,g)
        actual = h[h.season.eq(year)].groupby("player_id")[TARGETS].sum()
        denom = 17 if year>=2021 else 16
        # Keep players who stop appearing: missing target-season stats are zero.
        for pid,(seq,ctx,base,pos) in snap.items():
            target = actual.loc[pid].to_numpy()/denom if pid in actual.index else np.zeros(len(TARGETS))
            s.append(seq);x.append(ctx);b.append(base);y.append(target);p.append(pos);t.append(year)
    return tuple(np.asarray(v) for v in (s,x,b,y,p,t))

class DraftGRU(nn.Module):
    def __init__(self,ncontext):
        super().__init__()
        self.encoder = nn.GRU(len(FEATS)+1,32,batch_first=True)
        self.head = nn.Sequential(nn.Linear(32+ncontext,128),nn.LayerNorm(128),nn.ReLU(),
                                  nn.Dropout(.20),nn.Linear(128,64),nn.ReLU(),
                                  nn.Dropout(.15),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,len(TARGETS)),
                                  nn.Softplus())
    def forward(self,s,x):
        return self.head(torch.cat([self.encoder(s)[1][-1],x],dim=1))

def scalers(s,x):
    a = s[:,:,:-1][s[:,:,-1]>0]
    return (a.mean(0),np.maximum(a.std(0),1e-3),x.mean(0),np.maximum(x.std(0),1e-3))

def tensors(s,x,sc):
    sm,ss,xm,xs=sc
    mask=s[:,:,-1:]
    z=np.concatenate([((s[:,:,:-1]-sm)/ss).clip(-10,10)*mask,mask],axis=2)
    return torch.from_numpy(z.astype("float32")),torch.from_numpy(((x-xm)/xs).clip(-10,10).astype("float32"))

def scores(v):
    return v[:,0,None]+v[:,1,None]*SCORING

def metric(y,pred):
    standard = np.abs(scores(y)-scores(pred)).mean()
    custom = np.abs((scores(y)+(.06*y[:,2]+2*y[:,3])[:,None])-(scores(pred)+(.06*pred[:,2]+2*pred[:,3])[:,None])).mean()
    return float((standard+custom)/2)

def predict(net,sc,s,x):
    net.eval()
    with torch.no_grad():
        return net(*tensors(s,x,sc)).numpy()*SCALE

def fit(s,x,y,train,valid=None,epochs=100):
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    sc=scalers(s[train],x[train])
    st,xt=tensors(s,x,sc)
    target=torch.from_numpy((y/SCALE).astype("float32"))
    net=DraftGRU(x.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    loss_fn=nn.SmoothL1Loss(beta=.4)
    best=float("inf"); chosen=0; state=None
    for epoch in range(1,epochs+1):
        net.train()
        order=rng.permutation(train)
        for start in range(0,len(order),256):
            idx=order[start:start+256]
            opt.zero_grad()
            loss=loss_fn(net(st[idx],xt[idx]),target[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        if valid is not None:
            value=metric(y[valid],predict(net,sc,s[valid],x[valid]))
            if not np.isfinite(value): raise ValueError("Non-finite validation score")
            if value<best-1e-4:
                best=value;chosen=epoch;state=copy.deepcopy(net.state_dict())
            if epoch-chosen>=9: break
    if valid is not None:
        net.load_state_dict(state)
    return net,sc,chosen if valid is not None else epochs

def roster_clean(v):
    return "" if v is None or pd.isna(v) else str(v).strip()

def roster_name_key(name, strip_suffix=False):
    import re, unicodedata
    n=unicodedata.normalize("NFKD",str(name)).encode("ascii","ignore").decode().lower()
    if strip_suffix:
        n=re.sub(r"\s*,?\s+(?:jr\.?|sr\.?|ii|iii|iv|v)\s*$","",n)
    return re.sub(r"[^a-z0-9]","",n)

def roster_identity(h, previous):
    # Use all known name variants for each ID, not just the last observed name.
    # Team changes do not affect identity; suffix aliases are only used when unique.
    hist=h[h.season.ge(previous-1)]
    exact={}; aliases={}
    for p in hist[["player_id","position","display_name"]].drop_duplicates().itertuples():
        name=roster_clean(p.display_name)
        if name:
            exact.setdefault((roster_name_key(name),p.position),set()).add(str(p.player_id))
            aliases.setdefault((roster_name_key(name,True),p.position),set()).add(str(p.player_id))
    return set(hist.player_id.astype(str)),exact,aliases

def resolve_roster_id(p,name,pos,identity,crosswalk):
    ids,exact,aliases=identity
    clean=roster_clean
    # Known NFL IDs take precedence over names and source-specific IDs.
    supplied=[clean(p.get(k)) for k in ("gsis_id","player_id","nfl_id")]
    direct={i for i in supplied if i in ids}
    if len(direct)==1:return next(iter(direct)),"NFL ID"
    if len(direct)>1:return supplied[0],"Conflicting NFL IDs"
    links=set()
    for field in ("sleeper_id","espn_id","pfr_id","sportradar_id","yahoo_id"):
        v=clean(p.get(field))
        if v:
            links.update(crosswalk.get((field,v),set()))
    links &= ids
    if len(links)==1:return next(iter(links)),"Cross-source ID"
    if len(links)>1:return supplied[0],"Conflicting cross-source IDs"
    for index,key,label in [(exact,roster_name_key(name),"Exact name"),(aliases,roster_name_key(name,True),"Unique suffix-normalized name")]:
        candidates=index.get((key,pos),set())
        if len(candidates)==1:return next(iter(candidates)),label
        if len(candidates)>1:return supplied[0],"Ambiguous name"
    return supplied[0] or next((i for i in supplied if i.startswith("00-")),""),"No recent history match"

def roster(h, previous):
    clean=roster_clean
    identity=roster_identity(h,previous)
    hist_ids=identity[0]
    crosswalk={}
    result={}; counts={}; inactive={"RET","CUT","UFA","FA","RETIRED","RELEASED","FREE AGENT","WAV","WA","TRD"}
    feeds=[]
    for source,url in [("season_roster",BASE+f"rosters/roster_{previous}.parquet"),("weekly_roster",BASE+f"weekly_rosters/roster_weekly_{previous}.parquet")]:
        try:
            d=pd.read_parquet(io.BytesIO(fetch(url).content))
            if source=="weekly_roster" and "week" in d:
                if "game_type" in d and d.game_type.eq("REG").any():d=d[d.game_type.eq("REG")]
                d=d[d.week.eq(d.week.max())]
            feeds.append((source,d.to_dict("records")))
        except Exception as e:print(f"Roster warning {source}: {e}")
    try:
        d=pd.read_parquet(io.BytesIO(fetch(BASE+"players/players.parquet").content))
        cross_records=d.to_dict("records")
    except Exception as e:
        print(f"Player crosswalk warning: {e}");cross_records=[]
    # Crosswalk source-specific identifiers using official player data plus roster records.
    # No crosswalk is trusted when an ID is linked to multiple recent-history players.
    for p in cross_records+[p for _,rows in feeds for p in rows]:
        pid=clean(p.get("gsis_id"))
        if pid not in hist_ids:continue
        for field in ("sleeper_id","espn_id","pfr_id","sportradar_id","yahoo_id"):
            v=clean(p.get(field))
            if v:crosswalk.setdefault((field,v),set()).add(pid)
    try:
        sleeper=[]
        for sid,p in fetch("https://api.sleeper.app/v1/players/nfl").json().items():
            if p.get("active") is not False:sleeper.append(dict(p,sleeper_id=sid))
        feeds.append(("sleeper",sleeper))
    except Exception as e:print(f"Roster warning sleeper: {e}")
    for source,rows in feeds:
        for p in rows:
            pos=clean(p.get("position"))
            if pos not in POS:continue
            club=team(clean(p.get("team")))
            status=clean(p.get("injury_status")) or clean(p.get("status"))
            if not club or status.upper() in inactive:continue
            name=clean(p.get("full_name")) or clean(p.get("display_name")) or " ".join(filter(None,[clean(p.get("first_name")),clean(p.get("last_name"))]))
            if not name:continue
            pid,match=resolve_roster_id(p,name,pos,identity,crosswalk)
            key=pid or "name:"+roster_name_key(name)+":"+pos
            order=None
            if source=="sleeper" and pos=="QB":
                try:
                    n=float(p.get("depth_chart_order"))
                    if np.isfinite(n) and n>=1 and n.is_integer():order=int(n)
                except (TypeError,ValueError):pass
            result[key]={"id":key,"name":name,"team":club,"position":pos,"status":status,"source":source,
                         "depth_order":order,"last_name":clean(p.get("last_name")),"history_match":match}
        counts[source]=len(result)
    # Remove duplicate *unmatched* roster entries only if a single ranked identity has
    # the same suffix-normalized full name and position. Keep ambiguous records visible.
    matched={}
    for key,p in result.items():
        if key in hist_ids:matched.setdefault((roster_name_key(p["name"],True),p["position"]),set()).add(key)
    for key,p in list(result.items()):
        if key not in hist_ids and p["history_match"]=="No recent history match":
            candidates=matched.get((roster_name_key(p["name"],True),p["position"]),set())
            if len(candidates)==1:
                canonical=next(iter(candidates))
                print("Removed duplicate unmatched roster entry:",p["name"],key,"->",canonical)
                del result[key]
    print("Roster source counts:",counts,"matched to history:",sum(k in hist_ids for k in result))
    if len(result)<100:raise ValueError("Roster feeds unexpectedly small")
    # Coverage audit for the user-reported player; no hard-coded forecast or rank.
    for pid,p in result.items():
        if roster_name_key(p["name"],True)=="travisetienne":
            print("Etienne roster audit:",json.dumps(p), "recent_history_rows",int((h.player_id.eq(pid)&h.season.ge(previous-1)).sum()))
    return result

def quarterback_labels(h, roster_records, previous, cutoff):
    """Provisional team QB: explicit depth chart first, then recorded passing usage."""
    recent=h[h.position.eq("QB")&h.season.eq(previous)&h.week.le(cutoff)]
    all_usage=recent.groupby(["team","player_id"]).attempts.sum().to_dict()
    short_usage=recent[recent.week.gt(cutoff-8)].groupby(["team","player_id"]).attempts.sum().to_dict()
    old_usage=h[h.position.eq("QB")&h.season.eq(previous-1)].groupby("player_id").attempts.sum().to_dict()
    candidates={}
    for pid,r in roster_records.items():
        if r["position"]=="QB" and r["team"]:
            candidates.setdefault(r["team"],[]).append(r)
    result={}
    for club,rows in candidates.items():
        def usage(r):
            k=(club,r["id"])
            return (short_usage.get(k,0),all_usage.get(k,0),old_usage.get(r["id"],0))
        starters=[r for r in rows if r.get("depth_order")==1]
        if starters:
            chosen=max(starters,key=usage)
            source="Current roster depth chart"
        else:
            # Do not assert a starter when there is no meaningful same-team evidence.
            observed=[r for r in rows if all_usage.get((club,r["id"]),0)>0]
            if not observed:continue
            chosen=max(observed,key=usage)
            source="Estimated from recent team passing attempts"
        name=chosen["name"]
        parts=name.split()
        if len(parts)>1 and parts[-1].rstrip(".").upper() in {"JR","SR","II","III","IV","V"}:parts.pop()
        surname=chosen.get("last_name") or (parts[-1] if parts else name)
        result[club]={"name":name,"last_name":surname,"source":source}
    return result

def weekly_schedule(g,year,club,rate):
    q=g[g.season.eq(year)&(g.home_team.eq(club)|g.away_team.eq(club))]
    # Don't invent precise bye or opponent information for unreleased schedules.
    if len(q)!=17 or q.week.nunique()!=17 or q.week.min()<1 or q.week.max()>18:
        return None
    lookup={int(r.week):(r.away_team if r.home_team==club else r.home_team) for r in q.itertuples()}
    return [{"week":w,"opponent":lookup.get(w,"BYE"),"points":rate if w in lookup else [0.,0.,0.]}
            for w in range(1,19)]

DEF_FIELDS = ["def_sacks","def_interceptions","fumble_recovery_opp","def_tds",
              "special_teams_tds","def_safeties","def_punt_blocks","def_fg_blocks","def_pat_blocks"]
CLUBS = dict(zip("ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LAC LAR LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS".split(),
    ["Arizona Cardinals","Atlanta Falcons","Baltimore Ravens","Buffalo Bills","Carolina Panthers","Chicago Bears","Cincinnati Bengals","Cleveland Browns","Dallas Cowboys","Denver Broncos","Detroit Lions","Green Bay Packers","Houston Texans","Indianapolis Colts","Jacksonville Jaguars","Kansas City Chiefs","Los Angeles Chargers","Los Angeles Rams","Las Vegas Raiders","Miami Dolphins","Minnesota Vikings","New England Patriots","New Orleans Saints","New York Giants","New York Jets","Philadelphia Eagles","Pittsburgh Steelers","Seattle Seahawks","San Francisco 49ers","Tampa Bay Buccaneers","Tennessee Titans","Washington Commanders"]))

def allowed_points(pa):
    return np.select([pa==0,pa<=6,pa<=13,pa<=20,pa<=27,pa<=34],[10,7,4,1,0,-1],default=-4)

def defense_history(g,season,cutoff):
    d=pd.read_parquet(io.BytesIO(fetch(BASE+f"stats_team/stats_team_week_{season}.parquet").content))
    needed=set(["season","week","team","season_type"]+DEF_FIELDS)
    if missing:=needed-set(d.columns):raise ValueError(f"Missing D/ST fields: {missing}")
    d=d[d.season_type.eq("REG")&d.week.le(cutoff)].copy()
    d["team"]=d.team.map(team)
    d[DEF_FIELDS]=d[DEF_FIELDS].fillna(0)
    q=g[g.season.eq(season)&g.week.le(cutoff)&g.finished]
    a=q[["season","week","home_team","away_team","away_score"]].rename(columns={"home_team":"team","away_team":"opponent","away_score":"allowed"})
    b=q[["season","week","away_team","home_team","home_score"]].rename(columns={"away_team":"team","home_team":"opponent","home_score":"allowed"})
    base=pd.concat([a,b],ignore_index=True)
    d=base.merge(d[["season","week","team"]+DEF_FIELDS],on=["season","week","team"],how="left",validate="one_to_one")
    if d[DEF_FIELDS].isna().any().any():raise ValueError(f"Incomplete team statistics for {season}")
    # Scoreboard points are a documented approximation of fantasy points allowed.
    d["points"]=d.def_sacks+2*(d.def_interceptions+d.fumble_recovery_opp+d.def_safeties+
                 d.def_punt_blocks+d.def_fg_blocks+d.def_pat_blocks)+6*(d.def_tds+d.special_teams_tds)+allowed_points(d.allowed.to_numpy())
    return d

def defenses(g,year,cutoff):
    recent=defense_history(g,year-1,cutoff)
    old=defense_history(g,year-2,18)
    if set(recent.team)!=set(CLUBS) or set(old.team)!=set(CLUBS):raise ValueError("Expected all 32 NFL teams")
    league=float(pd.concat([recent,old]).points.mean())
    # Regress to league mean with four pseudo-games to reduce noisy turnover/TD effects.
    def rate(d,club):
        v=d.loc[d.team.eq(club),"points"]
        return (v.sum()+4*league)/(len(v)+4)
    result=[]
    for club,name in CLUBS.items():
        r=round(float(.6*rate(recent,club)+.4*rate(old,club)),3)
        result.append(dict(id="DST:"+club,name=name,team=club,position="DST",status="",
                           model="Two-season regressed D/ST average",per_game=[r]*3,total=[round(r*17,3)]*3,
                           passing_yards=0.,passing_tds=0.,weekly=weekly_schedule(g,year,club,[r]*3)))
    print("Ranked all 32 D/ST units")
    return result

def run(year):
    g=schedule()
    previous=year-1
    cutoff=complete_week(g,previous)
    if cutoff<1: raise ValueError("No completed games in prior season")
    years=[v for v in range(max(2018,year-9),year) if full_season(g,v)]
    if len(years)<4: raise ValueError("Insufficient completed seasons")
    frames=[stats(v) for v in range(min(years)-2,year)]
    h=enrich(pd.concat(frames,ignore_index=True))
    finished=set(g.loc[g.finished,"game_id"])
    h=h[h.game_id.isin(finished)]
    s,x,b,y,p,t=dataset(h,g,years,cutoff)
    test_year=years[-1];val_year=years[-2]
    train=np.flatnonzero(t<val_year);val=np.flatnonzero(t==val_year);test=np.flatnonzero(t==test_year)
    net,sc,epochs=fit(s,x,y,train,val)
    val_pred=predict(net,sc,s[val],x[val]); test_pred=predict(net,sc,s[test],x[test])
    metrics={}; choices={}
    for pos in POS:
        v=p[val]==pos; z=p[test]==pos
        if not v.any() or not z.any(): raise ValueError("Position absent from evaluation")
        vnet=metric(y[val][v],val_pred[v]); vb=metric(y[val][v],b[val][v])
        choices[pos]="GRU" if vnet<vb else "Historical baseline"
        selected=test_pred[z] if choices[pos]=="GRU" else b[test][z]
        metrics[pos]={"model":choices[pos],"validation_gru_mae":round(vnet,3),
                      "validation_baseline_mae":round(vb,3),
                      "test_gru_mae":round(metric(y[test][z],test_pred[z]),3),
                      "test_baseline_mae":round(metric(y[test][z],b[test][z]),3),
                      "test_selected_mae":round(metric(y[test][z],selected),3),
                      "test_players":int(z.sum())}
    # Refit using the validation-selected epoch count, after untouched test reporting.
    net,sc,_=fit(s,x,y,np.arange(len(y)),epochs=epochs)
    snap=snapshot(h,year,cutoff,g)
    players=[]; unranked=[]
    roster_records=roster(h,previous)
    team_qbs=quarterback_labels(h,roster_records,previous,cutoff)
    print(f"Provisional quarterback labels for {len(team_qbs)} teams")
    for pid,r in roster_records.items():
        if pid not in snap:
            unranked.append(dict(r,unranked_reason="No matching game statistics in the two-season forecast window"));continue
        seq,ctx,base,oldpos=snap[pid]
        if oldpos!=r["position"]:
            unranked.append(dict(r,unranked_reason="Position differs from historical statistics: "+oldpos));continue
        method=choices[r["position"]]
        rate=predict(net,sc,seq[None],ctx[None])[0] if method=="GRU" else base
        if oldpos!="QB" and base[2]==0 and base[3]==0:
            rate=rate.copy();rate[2:]=0
        points=np.maximum(0,scores(rate[None])[0])
        # Quantize only at display precision; maintain weekly / season consistency.
        per_game=[round(float(v),3) for v in points]
        total=[round(float(v)*17,3) for v in per_game]
        weekly=weekly_schedule(g,year,r["team"],per_game)
        players.append(dict(r,model=method,per_game=per_game,total=total,weekly=weekly,
                            passing_yards=round(float(rate[2]),4),passing_tds=round(float(rate[3]),4),
                            history_games=int(seq[:,-1].sum())))
    if len(players)<100: raise ValueError(f"Too few rostered players matched to historical data: {len(players)} ranked, {len(unranked)} unranked")
    players.extend(defenses(g,year,cutoff))
    data={"schema":2,"season":year,"updated":NOW.isoformat(),"prior_cutoff_week":cutoff,
          "prior_season":previous,"games":17,"validation_season":val_year,
          "test_season":test_year,"epochs":epochs,"metrics":metrics,
          "players":players,"unranked":unranked,"team_qbs":team_qbs,
          "schedule_available":any(v["weekly"] is not None for v in players),
          "sources":["nflverse historical regular-season stats and schedule","nflverse season and weekly rosters; Sleeper roster","nflverse weekly team stats for D/ST"]}
    SITE.mkdir(exist_ok=True)
    tmp=SITE/"projections.tmp"
    tmp.write_text(json.dumps(data,allow_nan=False,separators=(",",":")),encoding="utf-8")
    tmp.replace(SITE/"projections.json")
    print(json.dumps({k:data[k] for k in ("season","prior_cutoff_week","epochs","metrics")},indent=2))
    print(f"Ranked {len(players)}; unranked {len(unranked)}")

def self_test():
    rng=np.random.default_rng(42)
    s=rng.random((32,8,len(FEATS)+1)).astype("float32");s[:,:,-1]=1
    x=rng.random((32,80)).astype("float32"); y=rng.random((32,4)).astype("float32")*10
    net,sc,ep=fit(s,x,y,np.arange(24),np.arange(24,32),epochs=2)
    v=predict(net,sc,s,x)
    assert v.shape==(32,4) and np.isfinite(v).all() and (v>=0).all()
    a=scores(v)
    assert (a[:,0]<=a[:,1]).all() and (a[:,1]<=a[:,2]).all()
    g=pd.DataFrame({"season":[2027]*17,"home_team":["KC"]*17,"away_team":["BUF"]*17,
                    "week":[w for w in range(1,19) if w!=8]})
    q=weekly_schedule(g,2027,"KC",[10.,12.,14.])
    assert q[7]["opponent"]=="BYE" and sum(r["points"][1] for r in q)==204.
    assert weekly_schedule(g,2028,"KC",[1.,2.,3.]) is None
    assert list(allowed_points(np.array([0,6,13,20,27,34,35])))==[10,7,4,1,0,-1,-4]
    v=np.array([[15.,2.,250.,2.]])
    assert abs(float(scores(v)[0,2]+.06*v[0,2]+2*v[0,3])-36)<1e-6
    qb_history=pd.DataFrame({"position":["QB"]*4,"season":[2026,2026,2026,2025],
        "week":[13,13,13,18],"team":["CIN","CIN","KC","CIN"],
        "player_id":["burrow","backup","former","burrow"],"attempts":[20,35,40,500]})
    qb_roster={"burrow":{"id":"burrow","name":"Joe Burrow","team":"CIN","position":"QB","depth_order":1},
        "backup":{"id":"backup","name":"Backup QB","team":"CIN","position":"QB","depth_order":2},
        "former":{"id":"former","name":"Former QB","team":"BUF","position":"QB","depth_order":None},
        "rookie":{"id":"rookie","name":"New QB","team":"KC","position":"QB","depth_order":None}}
    labels=quarterback_labels(qb_history,qb_roster,2026,13)
    assert labels["CIN"]["last_name"]=="Burrow" and "KC" not in labels and "BUF" not in labels
    qb_roster["burrow"]["depth_order"]=None
    assert quarterback_labels(qb_history,qb_roster,2026,13)["CIN"]["name"]=="Backup QB"
    identity_history=pd.DataFrame({"player_id":["00-test1","00-test1","00-test2","00-test3"],
        "position":["RB"]*4,"display_name":["Travis Etienne","Travis Etienne Jr.","Other Player Jr.","Other Player Sr."],
        "season":[2025,2026,2026,2026]})
    ids=roster_identity(identity_history,2026)
    assert resolve_roster_id({},"Travis Etienne Jr","RB",ids,{})[0]=="00-test1"
    assert resolve_roster_id({},"Travis Etienne Sr.","RB",ids,{})[0]=="00-test1"
    assert resolve_roster_id({},"Other Player","RB",ids,{})[0]==""
    assert resolve_roster_id({"sleeper_id":"123"},"Different Name","RB",ids,{("sleeper_id","123"):{"00-test1"}})[0]=="00-test1"
    assert resolve_roster_id({"gsis_id":"00-test2"},"Travis Etienne","RB",ids,{})[0]=="00-test2"
    print("Roster ID, name suffix, collision and crosswalk tests passed")
    print("Synthetic model, scoring, schedule and QB-label smoke tests passed")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--season",type=int,default=NOW.year+(NOW.month>=9))
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test: self_test()
    else: run(args.season)
