"""CPU-only challengers. All observations in a prediction predate its target year."""
import io
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

TEST_YEARS = (2022, 2023, 2024, 2025)
VOLUME = ["targets", "carries", "attempts"]
# Expected workload per game in which a player participates, followed by
# catch rate, yardage and touchdown rates. Separate scales keep yards from
# dominating the loss.
SCALE = np.array([1, 9, 18, 35, 1, 9, 5, 9, .1, .1, .1, .06, 3], np.float32)


def fetch_table(m, path, columns=None):
    return pd.read_parquet(io.BytesIO(m.fetch(m.BASE+path+".parquet").content),columns=columns)


def red_zone(plays, cutoff):
    # Remove nullified plays. Count a target even if the receiver didn't catch it.
    plays = plays[plays.season_type.eq("REG") & plays.week.between(1,cutoff) &
                  plays.yardline_100.between(1,20) & plays.play_type.isin(["run","pass"]) &
                  plays.two_point_attempt.fillna(0).eq(0)]
    counts = {}
    for role in ("receiver","rusher","passer"):
        key = role+"_player_id"
        counts[role+"_red"] = plays[key].value_counts()
        counts[role+"_five"] = plays.loc[plays.yardline_100.le(5),key].value_counts()
    return pd.DataFrame(counts)


def latest_rosters(roster, cutoff):
    # Teams on bye can be absent from the final week. Use each club's own
    # most recent snapshot. Ignore stale rosters and resolve trades by date.
    roster = roster[roster.week.between(max(1,cutoff-2),cutoff)].copy()
    roster = roster[roster.week.eq(roster.groupby("team").week.transform("max"))]
    roster = roster.drop_duplicates(["team","gsis_id","week"])
    roster = roster[roster.week.eq(roster.groupby("gsis_id").week.transform("max"))]
    return roster.drop_duplicates("gsis_id",keep=False)


def team_context(stats, roster):
    # Measure opportunities left by players absent from this team's latest
    # known roster, including trades. No target-year transaction data is used.
    by_player = stats.groupby(["team","player_id"])[VOLUME].sum()
    games = stats.groupby("team").week.nunique()
    volume = by_player.groupby(level=0).sum().div(games,axis=0)
    current = pd.MultiIndex.from_frame(roster[["team","gsis_id"]])
    left = by_player[~by_player.index.isin(current)].groupby(level=0).sum()
    vacated = left.reindex(volume.index,fill_value=0).div(games,axis=0)
    return volume,vacated


def history(m,h,cutoff):
    people = fetch_table(m,"players/players",["gsis_id","pfr_id","birth_date"])
    people = people.dropna(subset=["gsis_id"]).drop_duplicates("gsis_id")
    born = pd.to_datetime(people.set_index("gsis_id").birth_date,errors="coerce",utc=True)
    cross = people.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id",keep=False).set_index("pfr_id").gsis_id
    context,active = {},{}
    for season,all_games in h[h.season.ge(2017)].groupby("season"):
        yr = int(season)
        games = all_games[all_games.week.le(cutoff)]
        if games.empty:
            continue
        roster = fetch_table(m,f"weekly_rosters/roster_weekly_{yr}")
        if "game_type" in roster:
            roster = roster[roster.game_type.eq("REG")]
        roster = roster[roster.week.between(1,cutoff)].dropna(subset=["gsis_id","team"]).copy()
        roster["team"] = roster.team.map(m.team)
        roster = latest_rosters(roster,cutoff)
        volume,vacated = team_context(games,roster)
        known = roster.groupby("team").gsis_id.nunique().reindex(volume.index,fill_value=0)
        # Missing teams must not be interpreted as losing every player.
        vacated.loc[known<35,:] = np.nan
        print("Teams with roster coverage",yr,int((known>=35).sum()),flush=True)
        snaps = fetch_table(m,f"snap_counts/snap_counts_{yr}")
        snaps = snaps[snaps.game_type.eq("REG") & snaps.offense_snaps.gt(0)].copy()
        snaps["pid"] = snaps.pfr_player_id.map(cross)
        # Full-season games with offensive snaps are labels only. Count each
        # player-week once even when sources overlap. Zero stat lines count.
        observed = all_games[["player_id","week"]].rename(columns={"player_id":"pid"})
        active[yr] = pd.concat([observed,snaps[["pid","week"]]]).groupby("pid").week.nunique()
        played = snaps[snaps.week.le(cutoff)].sort_values("week")
        participation = played.groupby("pid")
        if participation.ngroups<100:
            raise ValueError(f"Insufficient snap matches {yr}")
        snap = pd.DataFrame({"share":participation.offense_pct.mean(),
                             "recent_share":played.groupby("pid").tail(4).groupby("pid").offense_pct.mean(),
                             "snaps":participation.offense_snaps.mean()})
        columns = ["season_type","week","yardline_100","play_type","two_point_attempt","receiver_player_id","rusher_player_id","passer_player_id"]
        rz = red_zone(fetch_table(m,f"pbp/play_by_play_{yr}",columns),cutoff)
        last = games.sort_values("week").drop_duplicates("player_id",keep="last").set_index("player_id").team
        team = roster.set_index("gsis_id").team.combine_first(last)
        age = (pd.Timestamp(f"{yr+1}-09-01",tz="UTC")-born).dt.days/365.25
        context[yr] = team,volume,vacated,age,snap,rz
        print("Opportunity inputs",yr,len(snap),len(rz),len(roster),flush=True)
    return context,active


def inputs(context,t,ids,live=None):
    rows,teams,caps = [],[],[]
    for i,(year,pid) in enumerate(zip(t,ids)):
        club,volume,vacated,age,snap,rz = context[year-1]
        team = live[i] if live is not None else club.get(pid)
        def lookup(frame,key,default):
            return frame.loc[key].to_list() if key in frame.index else [default]*len(frame.columns)
        rows.append([age.get(pid,np.nan)]+lookup(snap,pid,np.nan)+lookup(rz,pid,0.)
                    +lookup(vacated,team,np.nan)+lookup(volume,team,np.nan))
        teams.append(team if team in volume.index else "unknown-"+str(pid))
        caps.append(lookup(volume,team,np.inf))
    return np.asarray(rows,np.float32),np.array(teams),np.asarray(caps,float)


def factor_targets(y,t,pid,active):
    # y is per scheduled game. Recover usage when active and model separately
    # the fraction of the schedule in which the player participates.
    availability = np.array([active[yr].get(i,0)/(17 if yr>=2021 else 16)
                             for yr,i in zip(t,pid)]).clip(0,1)
    volume = y[:,[4,5,6]]
    rates = y[:,[1,2,8,9,3,10,11,12]]
    denominators = y[:,[4,6,5,4,6,5,4,6]]
    factors = np.column_stack([availability,volume/np.maximum(availability[:,None],.001),
                               rates/np.maximum(denominators,.001),y[:,0]])
    weights = np.column_stack([np.ones(len(y)),np.repeat((availability>0)[:,None],3,1),
                               np.minimum(1,denominators*2),np.ones(len(y))])
    # Rare one-play outliers should have limited leverage on the loss.
    return (factors/SCALE).clip(-4,4).astype("float32"),weights.astype("float32")


def budget(volume,teams,caps):
    # Each team's estimated targets, carries and attempts are separate budgets.
    # Never inflate an underfilled group (rookies may not have forecasts).
    out = volume.copy()
    for team in np.unique(teams):
        ix = teams==team
        limit = caps[ix][0].copy()
        limit[0] = min(limit[0],limit[2])
        out[ix] *= np.minimum(1,limit/np.maximum(volume[ix].sum(0),1e-8))
    return out


def compose(factors,teams=None,caps=None):
    f = factors*SCALE
    volume = f[:,1:4].clip(0)*f[:,0:1].clip(0,1)
    if teams is not None:
        volume = budget(volume,teams,caps)
    targets,carries,attempts = volume.T
    rec = targets*f[:,4].clip(0,1)
    yards = attempts*f[:,5].clip(0)
    td = attempts*f[:,8].clip(0,1)
    standard = (f[:,12]+.04*yards+4*td-2*attempts*f[:,11].clip(0,1)
                +.1*(carries*f[:,6]+targets*f[:,7])
                +6*(carries*f[:,9]+targets*f[:,10]))
    return np.column_stack([standard,rec,yards,td])


def trees(x,y,train,out):
    # Shallow boosted trees provide a nonlinear tabular alternative to the GRU.
    answers = []
    with threadpool_limits(limits=2):
        for column in y.T:
            model = HistGradientBoostingRegressor(max_iter=55,max_leaf_nodes=9,
                min_samples_leaf=25,l2_regularization=5,learning_rate=.07,
                early_stopping=False,random_state=42)
            model.fit(x[train],column[train])
            answers.append(model.predict(out))
    return np.column_stack(answers).clip(0)


def neural(kind,s,x,target,weights,train,fs,fx):
    import torch
    from torch import nn
    import accuracy_research as r

    class SequenceModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(s.shape[2],32)
            if kind=="Transformer":
                self.order = nn.Parameter(torch.randn(1,s.shape[1],32)*.05)
                self.encoder = nn.TransformerEncoderLayer(32,4,64,dropout=.1,batch_first=True)
            elif kind=="TCN":
                # Left padding keeps each temporal convolution causal. Dilation
                # doubles at each layer so the final step can see all 8 games.
                layers=[]
                for d in [1,2,4]:
                    layers.extend([nn.ConstantPad1d((d,0),0),nn.Conv1d(32,32,2,dilation=d),nn.GELU()])
                self.encoder = nn.Sequential(*layers)
            else:
                self.encoder = nn.GRU(32,32,batch_first=True)
            self.head = nn.Sequential(nn.Linear(32+x.shape[1],96),nn.LayerNorm(96),nn.GELU(),
                                      nn.Dropout(.12),nn.Linear(96,48),nn.GELU(),nn.Linear(48,target.shape[1]))

        def forward(self,seq,ctx):
            mask = seq[:,:,-1:]
            z = self.projection(seq)*mask
            if kind=="Transformer":
                state = self.encoder(z+self.order,src_key_padding_mask=mask[:,:,0].eq(0))[:,-1]
            elif kind=="TCN":
                state = self.encoder(z.transpose(1,2))[:,:,-1]
            else:
                state = self.encoder(z)[0][:,-1]
            out = self.head(torch.cat([state,ctx],1))
            if kind=="Factors":
                return torch.cat([out[:,:1].sigmoid(),nn.functional.softplus(out[:,1:12]),out[:,12:]],1)
            return nn.functional.softplus(out)

    # Every normalization statistic and gradient comes only from earlier seasons.
    torch.manual_seed(123)
    rng = np.random.default_rng(123)
    sc = r.preprocess(s,x,train)
    seq,ctx = r.tensorize(s,x,sc)
    yt,wt = torch.from_numpy(target),torch.from_numpy(weights)
    model = SequenceModel()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002)
    for epoch in range(22):
        order = rng.permutation(train)
        for start in range(0,len(train),192):
            ix = order[start:start+192]
            optimizer.zero_grad()
            pred = model(seq[ix],ctx[ix])
            loss = nn.functional.smooth_l1_loss(pred,yt[ix],reduction="none",beta=.25)
            ((loss*wt[ix]).sum()/wt[ix].sum()).backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(*r.tensorize(fs,fx,sc)).numpy()


def challengers(m,r,arrays,extra,active,year,fs,fx,fcontext):
    s,x,_,_,_,y,pos,t,pid,_ = arrays
    train = np.flatnonzero(t<year)
    raw = r.four(y)
    target = (raw/m.SCALE).astype("float32")
    weights = np.ones_like(target)
    extended = np.column_stack([x,extra])
    fextra,teams,caps = fcontext
    future = np.column_stack([fx,fextra])
    out = {}
    # Paired runs separate the new data from architecture changes.
    for suffix,ctx,test in [("",x,fx),(" + usage",extended,future)]:
        for kind in ("GRU","Transformer","TCN"):
            out[kind+suffix] = neural(kind,s,ctx,target,weights,train,fs,test)*m.SCALE
        out["Trees"+suffix] = trees(ctx,raw,train,test)
    fact,wt = factor_targets(y,t,pid,active)
    for suffix,ctx,test in [("",x,fx),(" + usage",extended,future)]:
        components = neural("Factors",s,ctx,fact,wt,train,fs,test)
        out["Factors"+suffix] = compose(components)
        out["Budget"+suffix] = compose(components,teams,caps)
    out["Combined"] = np.mean([out[k+" + usage"] for k in ("Transformer","TCN","Trees","Budget")],axis=0)
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Invalid challenger outputs")
    return out


def choose(folds):
    # Selection is conservative because these four years are reused for tuning.
    # 2026 is deliberately absent and stays available for later evaluation.
    if sorted(folds)!=list(TEST_YEARS):
        return "Baseline"
    names = list(folds[2022])
    errors = np.array([[folds[y][k] for y in TEST_YEARS] for k in names])
    mean = errors.mean(axis=1)
    base = names.index("Baseline")
    valid = [i for i in range(len(names)) if (mean[i]<mean[base]).all()
             and (errors[i,:,0]<errors[base,:,0]).sum()>=3]
    if not valid:
        return "Baseline"
    return names[min(valid,key=lambda i:float(mean[i].mean()))]


def experiment(m,a,arrays,h,year,cutoff,reference,tracking,rows,snap,players):
    s,x,_,_,_,y,pos,t,pid,_ = arrays
    truth = a.r.category_scores(y)
    context,active = history(m,h,cutoff)
    extra,teams,caps = inputs(context,t,pid)
    reports = {k:{} for k in reference[2022]}
    for yr in TEST_YEARS:
        te = t==yr
        proposals = challengers(m,a.r,arrays,extra,active,yr,s[te],x[te],
                                (extra[te],teams[te],caps[te]))
        for k in reports:
            baseline,tracked = reference[yr][k]
            if k in tracking:
                baseline = tracked
            mask = pos[te]==k
            top = a.common_indices(baseline,k)
            def grade(rates):
                diff = np.abs(a.scoring(rates)-truth[te][mask])
                return [float(diff.mean()),float(diff[top,5].mean())]
            result = {"Baseline":grade(baseline)}
            for label,values in proposals.items():
                result[label] = grade(.75*baseline+.25*values[mask])
            reports[k][yr] = result
            print("Opportunity fold",yr,k,json.dumps(result),flush=True)
    selected = {k:choose(folds) for k,folds in reports.items()}
    summary = {"selected":selected,"folds":reports}
    print("OPPORTUNITY SELECTED",json.dumps(selected),flush=True)
    if all(label=="Baseline" for label in selected.values()):
        return summary,{}
    # Include tight ends for target competition even though the TE forecasts
    # themselves remain on the original pipeline.
    pool = rows+[p for p in players if p["position"]=="TE" and p["id"] in snap]
    ids = [p["id"] for p in pool]
    live = inputs(context,np.full(len(ids),year),ids,[p["team"] for p in pool])
    fs = np.stack([snap[i][0] for i in ids])
    fx = np.stack([snap[i][1] for i in ids])
    out = challengers(m,a.r,arrays,extra,active,year,fs,fx,live)
    return summary,{p["id"]:out[selected[p["position"]]][i] for i,p in enumerate(rows)
                    if selected[p["position"]]!="Baseline"}
