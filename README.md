# Fantasy Draft Board

A standalone preseason draft sheet with four positional columns, projected points per scheduled game, and 17-game season totals. Includes full PPR, half PPR, standard, search, drafted-player tracking (local storage), CSV, and print. Click a player for schedule details when the next season's schedule is available.

## Local run
Python 3.11 recommended. In this directory:
    python -m venv .venv
    # activate the environment for your operating system
    pip install -r requirements.txt
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
    python model.py --self-test
    python model.py
    python -m http.server 8000 --directory site
Open http://localhost:8000. No API key required. Override the forecast season with --season 2027 (data and roster are always as of run time; this is not a historical draft simulator). The default is next calendar year from September onward, otherwise the current calendar year.

## Standalone GitHub Pages setup
This repository is independent of the start/sit comparison site. In Settings > Pages choose GitHub Actions. The schedule retrains daily and republishes, subject to GitHub Actions availability and usage limits.

## Model and data
The model is separate from the weekly start/sit GRU because long-term draft forecasts need long-term training labels. It uses an eight-game, 20-channel sequence (including history mask) with a 32-unit GRU, then dense layers 128/64/32 with dropout. Context includes two years of usage, recent target and rushing opportunity, shares, yards, TDs, passing volume, historical scoring, missed-game frequency proxies, and position. It predicts standard points and receptions per scheduled team game (including missed games), allowing consistent scoring transforms. AdamW, Huber loss, max 100 epochs with early stopping on a chronological validation season. The most recent fully completed season is an untouched test; a previous-season per-team-game baseline competes with the GRU by position using validation only. Selected models are refit using all completed target seasons after evaluation. The UI reports held-out errors and selected method. This is not yet empirically validated on live data.

Data: nflverse public weekly stats and schedule, nflverse season and weekly rosters plus Sleeper current team roster. The training rows use only games preceding each target season and truncate the previous season at the same completed week as the forecast. Missing target-season stat rows count as zero. Pre-2021 labels use 16 games; modern labels use 17. Training candidate population includes prior players who leave the NFL; current inference roster is not identical, and evaluation may favor conservative projections. The model does not use current injuries explicitly, ADP, future depth charts, matchup-specific adjustments, or external expert projections. Status shown is from Sleeper. Players without an NFL history in the last two seasons are listed as unranked; incoming rookies are not yet predictable. A known bye is zero; other weekly estimates are constant, not opponent-specific. No weekly distribution is generated for an unreleased schedule.

PPG is expected points per scheduled team game, including statistical availability risk. Season total equals 17 times PPG; calendar-week averages would be total divided by 18. The board is for positional projected-scoring ranks, not auction values, VORP or optimal cross-position draft order.

No fabricated player rankings are bundled. Training must succeed before the site displays rankings. A failed job will not publish a replacement for an existing deployed site. Synthetic smoke tests do not establish real-data accuracy. 

## Custom passing and D/ST
The GRU now predicts standard points, receptions, passing yards and passing touchdowns independently; the UI applies differences from 4 points per passing touchdown and 0.04 per yard. Default custom rules: 6 and 0.10. Validation averages standard and custom scoring errors. D/ST uses all 32 units and a separate 60/40 two-season mean with four league-average pseudo-games per season; points allowed approximate opponent scoreboard points. The fixed scoring is sack 1, interception/recovery/safety/block 2, defensive/ST TD 6, and PA bands 0/1–6/7–13/14–20/21–27/28–34/35+ = 10/7/4/1/0/-1/-4. D/ST is not a neural forecast and is not tuned to individual league rules.

## WR quarterback labels
Each WR shows the surname of the team's current depth-chart QB1 when available; otherwise the label estimates the starter using recent same-team passing attempts among currently rostered QBs. No reliable candidate is shown as QB TBD. Labels refresh with the daily pipeline and are provisional for next season, not a change to the neural scoring model.

## Validated production hybrid
Daily workflow now runs hybrid.py. QB/RB/WR use the same chronological validation-selected ablation/ensemble/calibration policy tested in 2022–2025 (Actions run 49429861257). The latest completed season selects components and epochs, then all completed target seasons refit; 2026 season-to-date and full 2025 feed the current 2027 forecast. TE and D/ST are retained verbatim from the original pipeline. No external projections are applied. The old model's historical metrics are displayed separately from the verified rolling policy results; those are not fresh test results for the current model. Unknown pre-career history is masked/imputed in the experimental feature path; the original champion remains a possible ensemble component as tested. No rookie projection without NFL history. All daily builds run integration smoke tests before Pages deployment. Revert hybrid workflow to model.py for rollback.

## Cross-position draft value
Browser-side VOR + scarcity: projected PPG above the first player outside league starting demand, plus 0.5 times the equally weighted immediate and mean-next-three available drop (positive VOR only). FLEX allocation uses the highest projected remaining RB/WR/TE. Default 12 teams, 1 QB, 2 RB, 2 WR, 1 TE, 1 FLEX, 1 D/ST; configurable and saved locally. All ranked projections, not display caps, determine replacements; if depth is insufficient use last projected player and flag limited data. Rating is normalized by maximum raw value across positions (including drafted players); drafted rows use original alternatives, available rows exclude drafted alternatives. Overall value rank and best available shortlist, filter by need, CSV and details. Not a trained draft optimizer, ADP prediction or exact next-round forecast; no bench or superflex demand. Neural model and season predictions unchanged.

## Draft strategy (Monte Carlo)
Separate Value and Draft Priority. 256 common-random-number simulated snake drafts per available displayed candidate in a dedicated browser worker. Opponent order sampled from imported season/format-matched ADP or explicitly labeled estimated market (positional rank heuristics, wider noise later). No historical 2026 ADP silently used for 2027. ADP CSV header player_id,adp or player,adp; exact unique names/IDs. Stored locally per season. Each candidate is selected now, opponents remove players according to sampled order, future own picks greedily maximize lineup/bench utility. Fixed starters and FLEX allocated correctly; utility is expected starting PPG + 0.10 of up to two backup players per position's positive replacement value. Priority 100 is best simulated candidate, other ratings reflect relative opportunity cost. Next-pick availability is an approximate simulation estimate assuming current pick is another player, not calibrated. Set snake slot and bench slots; mark all actual picks before each turn. Cross-offs, own picks, undo, scoring, settings and ADP trigger recalculation; drafted players are not recommended. The simulator does not model every opponent's roster needs, injury distributions, or traded picks, and is not validated against real drafts. Neural forecasts unchanged. No external ADP influences point predictions.
