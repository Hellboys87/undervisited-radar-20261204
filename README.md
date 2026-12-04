[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Hellboys87/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Hellboys87/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

A forecaster that reads one snapshot of Roblox game records and ranks the
games under 25,000 total visits most likely to pass 100,000 visits within
the next 30 days, likeliest first.

## How it works

`main.py` (Python 3.13, standard library only) scores every eligible game
with a logistic model fitted on the competition's 12 public practice
snapshots. The features are built from each game's 14 days of history:

- robust recent level (median of the last 7 daily visits, so a one-day
  spike cannot inflate it) and robust growth (log change of the 7-day
  median across the window);
- a "sweet spot" of sustained growth (~0.08–0.30/day), with favorites
  share and session length as staying-power signals;
- trend consistency (R² of the log-linear fit, share of day-to-day
  increases) and a spike penalty;
- new-launch handling (few nonzero days) and headroom to 100k visits;
- platform drift (median growth of the established games) to classify
  the week: a no-breakout-looking week returns an empty list, a quiet
  week at most 4 picks, a normal week at most 8, a viral week at most 10.

Only games with model probability ≥ 0.15 are picked.

## How to run it

The grader mounts one snapshot at `/input/<id>.in`; the program writes
its ranked list to `/output/<id>.out`:

```sh
python3 main.py
```

To try it locally on a practice snapshot:

```sh
mkdir -p /tmp/radar/in /tmp/radar/out
cp <snapshot>.in /tmp/radar/in/
# run inside a namespace that binds those dirs to /input and /output, or
# adapt the paths in main() for a local run
python3 main.py
cat /tmp/radar/out/*.out
```

## Practice results

Leave-one-snapshot-out on the 12 public practice snapshots: mean score
0.60, 10 of 12 at or above the 0.4 bar, all 3 no-breakout weeks answered
with an empty list, and the brief's example answered exactly `["g114"]`.
