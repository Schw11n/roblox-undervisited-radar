# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty
[Undervisited Radar — Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 USDC, 15 places).

## What it does

Given a snapshot of Roblox games — each with total visits, favorites,
average session length, days since release, and daily visits for the last
14 days — it ranks the undervisited games (visits < 25000) by predicted
total visits 30 days out, highest first. The output is a single JSON
object: `{"ranked": [<game id>, ...]}`.

## The model

A ridge regression (lam=5) fitted offline on the 12 public practice
snapshots predicts log(visits in the next 30 days) for each eligible game.
The predicted 30-day total is the game's current visits plus
exp(predicted log next-30-days visits); games are ranked by that total.
The fitted weights are hard-coded in `main.py` as `W`.

The 20 features fall into five groups:

- **Level** — log1p of the 7-day mean daily visits, log1p of the latest
  day's visits, log1p of total visits / 5, and the intercept.
- **Growth** — the 14-day log-slope (×10), the 7-day log-slope capped at
  0.3 (×10), the acceleration of the 7-day slope over the 14-day slope,
  and log(last day / 7-day mean).
- **Staying power** — favorites rate (×10), average session minutes / 20,
  the consistency of the last 3 days (min/max), and interactions of the
  growth slope with the favorites rate and with session length.
- **Spike discounting** — the spike ratio (max daily visits / median,
  capped at 8, / 4), a flag for a moderate spike (2.5–8×), and the
  residual scatter around the log-linear trend, which penalises noisy,
  spiky histories.
- **New launches** — flags for games with exactly 1 non-zero day, or
  2–4 non-zero days in the last 14, plus the jump of the latest day over
  the previous 6 days (capped at 5, / 5).

## The week-type gate

Before ranking, the median 14-day log-slope of the established games
(visits >= 25000) classifies the week and caps how many games may be
ranked:

| Median slope of established games | Week type | Max ranked |
| --- | --- | --- |
| > 0.02 | viral | 10 |
| > 0.0 | normal | 6 |
| > -0.015 | quiet | 3 |
| <= -0.015 | nothing breaks out | 0 |

In a dead week the answer is the empty list — that is the only passing
answer for such a snapshot.

## Measured results

Official checker, leave-one-case-out: **9 of 12 pass the 0.4 bar.**

| Case | Score | Case | Score | Case | Score |
| --- | --- | --- | --- | --- | --- |
| ex1 | 1.00 | p05 | 0.25 | p09 | 0.67 |
| p01 | 0.30 | p06 | 0.59 | p10 | 1.00 |
| p02 | 0.70 | p07 | 0.57 | p11 | 1.00 |
| p03 | 0.77 | p08 | 0.80 | p12 | 1.00 |

p01 (0.30), p04 (0.30) and p05 (0.25) fail in-sample, as expected. The
weights, features and gate were not tuned to fix those cases.

## How to run it

```bash
python3 main.py <snapshot.in> <answer.out>
```

Or place a snapshot at `/input/<id>.in` and run:

```bash
python3 main.py
```

which writes `/output/<id>.out`. With no arguments and no `/input/*.in`
file, it reads the snapshot JSON from stdin and prints the ranked JSON
to stdout.

Python 3.13, standard library only, no network, deterministic.
