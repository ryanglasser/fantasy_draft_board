# Fantasy Draft Board

A standalone preseason draft sheet with four positional columns, projected points per game played, and 17-game season totals. Includes full PPR, half PPR, standard, search, drafted-player tracking (local storage), CSV, and print. Click a player for schedule details when the next season's schedule is available.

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
Offensive PPG is conditional on playing. All season totals assume 17 appearances. A missed week contributes no row and a season without appearances provides no training label. A player with offensive snaps and no production receives a real zero. A partial appearance still counts. D/ST scoring is unchanged.

The board combines nflverse weekly player stats with positive offensive snap counts using player IDs. Recorded offensive production also counts when a snap match is missing. Recent form uses the last eight appearances across the two-season window, extending the earliest observation for short histories. An absent season borrows the other season’s rates. Current injury labels are informational. Weeks on bye contribute zero to the calendar schedule.

No fabricated player rankings are bundled. Training must succeed before the site displays rankings. A failed job will not publish a replacement for an existing deployed site. Synthetic smoke tests do not establish real-data accuracy. 

## Custom passing and D/ST
The GRU now predicts standard points, receptions, passing yards and passing touchdowns independently; the UI applies differences from 4 points per passing touchdown and 0.04 per yard. Default custom rules: 6 and 0.10. Validation averages standard and custom scoring errors. D/ST uses all 32 units and a separate 60/40 two-season mean with four league-average pseudo-games per season; points allowed approximate opponent scoreboard points. The fixed scoring is sack 1, interception/recovery/safety/block 2, defensive/ST TD 6, and PA bands 0/1–6/7–13/14–20/21–27/28–34/35+ = 10/7/4/1/0/-1/-4. D/ST is not a neural forecast and is not tuned to individual league rules.

## WR quarterback labels
Each WR shows the surname of the team's current depth-chart QB1 when available; otherwise the label estimates the starter using recent same-team passing attempts among currently rostered QBs. No reliable candidate is shown as QB TBD. Labels refresh with the daily pipeline and are provisional for next season, not a change to the neural scoring model.

## Validated production hybrid
The daily hybrid.py build compares QB, RB and WR models using historical per-appearance error across six scoring rules and custom full-PPR top picks. TE uses the per-appearance GRU or historical rate. Optional tracking and opportunity experiments use the same scoring basis. The 2022–2025 comparisons guide model selection. Their errors cannot be compared directly with previous injury-adjusted results.

## Cross-position draft value
Browser-side VOR + scarcity: projected PPG above the first player outside league starting demand, plus 0.5 times the equally weighted immediate and mean-next-three available drop (positive VOR only). FLEX allocation uses the highest projected remaining RB/WR/TE. Default 12 teams, 1 QB, 2 RB, 2 WR, 1 TE, 1 FLEX, 1 D/ST; configurable and saved locally. All ranked projections, not display caps, determine replacements; if depth is insufficient use last projected player and flag limited data. Rating is normalized by maximum raw value across positions (including drafted players); drafted rows use original alternatives, available rows exclude drafted alternatives. Overall value rank and best available shortlist, filter by need, CSV and details. Not a trained draft optimizer, ADP prediction or exact next-round forecast; no bench or superflex demand. Neural model and season predictions unchanged.

## Draft strategy (Monte Carlo)
Separate Value and Draft Priority. 256 common-random-number simulated snake drafts per available displayed candidate in a dedicated browser worker. Opponent order sampled from imported season/format-matched ADP or explicitly labeled estimated market (positional rank heuristics, wider noise later). No historical 2026 ADP silently used for 2027. ADP CSV header player_id,adp or player,adp; exact unique names/IDs. Stored locally per season. Each candidate is selected now, opponents remove players according to sampled order, future own picks greedily maximize lineup/bench utility. Fixed starters and FLEX allocated correctly; utility is expected starting PPG + 0.10 of up to two backup players per position's positive replacement value. Priority 100 is best simulated candidate, other ratings reflect relative opportunity cost. Next-pick availability is an approximate simulation estimate assuming current pick is another player, not calibrated. Set snake slot and bench slots; mark all actual picks before each turn. Cross-offs, own picks, undo, scoring, settings and ADP trigger recalculation; drafted players are not recommended. The simulator does not model every opponent's roster needs, injury distributions, or traded picks, and is not validated against real drafts. Neural forecasts unchanged. No external ADP influences point predictions.
