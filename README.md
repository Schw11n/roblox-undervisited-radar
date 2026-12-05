# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 USDC, 15 places paid).

## What it does

`main.py` (Python 3.13, stdlib only, no network, deterministic) reads one
snapshot of Roblox game records from `/input/<id>.in` and writes a ranked
shortlist of at most 10 game ids to `/output/<id>.out` — the games under
25,000 total visits most likely to pass 100,000 visits within the
following 30 days.

## Model

A ridge regression, fitted offline on the 12 public practice snapshots,
predicts log(visits in the next 30 days) for each eligible game from:

- **level**: log of the 7-day mean and of the most recent day's visits
- **growth**: log-slope of daily visits over 14 days and over the last 7
  days, plus acceleration (7-day slope minus 14-day slope)
- **staying power**: favourites / visits ratio, average session length,
  and their interactions with growth
- **spike discounting**: max-day / median ratio (moderate 2.5–8x surges
  are a positive signal; extreme spikes fade) and scatter around the
  log-linear trend (noisy series fade)
- **new launches**: games with only 1–4 days of history get their own
  terms — a new launch that is already rising is a lottery ticket, and
  favourites/session length are what separate the winners

Games are ranked by predicted total visits (current + predicted next 30
days). How many to pick adapts to the **week type**, estimated from the
platform-wide drift of the established (≥25,000 visits) games — the
median log-slope of their daily visits:

| median slope | week type | picks |
| --- | --- | --- |
| > 0.02 | viral | 10 |
| > 0.0 | normal | 6 |
| > −0.015 | quiet | 3 |
| ≤ −0.015 | nothing breaks out | 0 (empty list) |

The empty list is the only passing answer on a no-breakout week, so the
week-type gate matters as much as the ranking.

## Measured results (official checker, leave-one-case-out)

On the 12 public practice snapshots, 10 of 12 pass the 0.4 bar (80/96
dev points). The three no-breakout weeks all score 1.0 (empty list).
Per-case scores: p02 0.70, p03 0.77, p06 0.59, p07 0.57, p08 0.79,
p09 0.65, p10/p11/p12 1.00; p01 0.23, p04 0.34, p05 0.44.

## Run it

```sh
python3 main.py <snapshot.in> <answer.out>
```

or as the grader does: place the snapshot at `/input/<id>.in` and run
`python3 main.py` — it writes `/output/<id>.out`. Each case runs in
~0.06 s, far inside the 2 s cap.

## Files

- `main.py` — the whole entry (stdlib only)
- `README.md` — this file
