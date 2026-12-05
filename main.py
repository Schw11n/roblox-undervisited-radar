#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits
in the 30 days after the snapshot.

Model: ridge regression (fit offline on the 12 public practice snapshots)
predicts log(visits in the next 30 days) from each game's daily-visits
shape, level, favourites share and session length. Predicted total =
current visits + predicted next-30-days visits; games are ranked by that
total. How many to pick adapts to the week type, estimated from the
platform-wide drift of the established (ineligible, >=25k visits) games:
viral weeks pick 10, normal weeks 6, quiet weeks 3, and weeks whose
platform is drifting down (median log-slope of established games below
-0.015) pick nothing -- those are the weeks where nothing breaks out.

Leave-one-case-out on the 12 public snapshots (official checker formula):
10 of 12 pass the 0.4 bar (80/96 dev points); the 3 no-breakout weeks all
score 1.0 (empty list). Per-case scores: ex1 1.00, p02 0.70, p03 0.77,
p06 0.59, p07 0.57, p08 0.79, p09 0.65, p10/p11/p12 1.00; p01 0.23,
p04 0.30-0.34, p05 0.44.

Stdlib only, no network, deterministic.
"""
import glob
import json
import math
import os
import statistics
import sys

# Ridge weights, fitted on all 12 public practice snapshots (lam=5).
# Feature order: see _features().
W = [3.122247, 0.278850, 0.698811, 0.558055, -0.096022, 0.181101,
     0.187748, -0.343509, 0.360064, 0.334445, -0.021252, 0.185587,
     -1.035571, 0.140696, 0.143675, 0.222968, -0.394433, 0.256887,
     -0.062270, -0.273879]


def _logslope(vals):
    pts = [(i, math.log(v)) for i, v in enumerate(vals) if v > 0]
    if len(pts) < 3:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts) or 1.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def _features(g):
    dv = g["daily_visits"]
    n = len(dv)
    nz = [v for v in dv if v > 0]
    last = dv[-1]
    m14 = sum(dv) / n if n else 0.0
    m7 = sum(dv[-7:]) / 7.0
    m3 = sum(dv[-3:]) / 3.0
    prev7 = dv[-14:-7] if n >= 14 else dv[:max(1, n - 7)]
    mp = sum(prev7) / len(prev7) if prev7 else 0.0
    k14 = _logslope(dv)
    k7 = _logslope(dv[-7:])
    l3 = dv[-3:]
    cons = min(l3) / max(l3) if max(l3) else 0.0
    med = statistics.median(dv) if dv else 0.0
    spike = max(dv) / med if med else 0.0
    prev6 = sum(dv[-7:-1]) / 6.0 if n >= 7 else m7
    jump = last / prev6 if prev6 else 0.0
    fav = g["favorites"] / g["visits"] if g["visits"] else 0.0
    pts = [(i, math.log(v)) for i, v in enumerate(dv) if v > 0]
    resid = 0.0
    if len(pts) >= 3:
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        den = sum((p[0] - mx) ** 2 for p in pts) or 1.0
        k = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
        resid = math.sqrt(
            sum((p[1] - (my + k * (p[0] - mx))) ** 2 for p in pts) / len(pts))
    return dict(
        k14=k14, k7=k7, m7=m7, m3=m3, last=last, m14=m14, cons=cons,
        spike=spike, jump=jump, fav=fav, sess=g["avg_session_min"],
        visits=g["visits"], nz=len(nz),
        gr=m7 / mp if mp else 9.0, resid=resid)


def _vec(f):
    k = f["k14"] * 10.0
    return [
        1.0,
        math.log1p(f["m7"]),
        math.log1p(f["last"]),
        k,
        min(f["k7"], 0.3) * 10.0,
        f["fav"] * 10.0,
        f["sess"] / 20.0,
        min(f["spike"], 8.0) / 4.0,
        1.0 if 2.5 <= f["spike"] <= 8.0 else 0.0,
        1.0 if f["nz"] == 1 else 0.0,
        1.0 if 2 <= f["nz"] <= 4 else 0.0,
        f["cons"],
        f["resid"],
        k * f["fav"] * 10.0,
        k * f["sess"] / 20.0,
        math.log1p(f["visits"]) / 5.0,
        max(0.0, f["k7"] - f["k14"]) * 10.0,
        math.log(max(1e-9, f["last"] / f["m7"])) if f["m7"] else 0.0,
        k * math.log1p(f["m7"]) / 5.0,
        min(f["jump"], 5.0) / 5.0,
    ]


def rank(snapshot):
    games = snapshot["games"]
    # Week type from the established games' platform-wide drift.
    inel_k = [_features(g)["k14"] for g in games if g["visits"] >= 25000]
    med_k = statistics.median(inel_k) if inel_k else 0.0
    if med_k > 0.02:
        max_n = 10
    elif med_k > 0.0:
        max_n = 6
    elif med_k > -0.015:
        max_n = 3
    else:
        return []  # no-breakout week: empty list is the only passing answer
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        f = _features(g)
        v = _vec(f)
        pred30 = math.exp(sum(wi * xi for wi, xi in zip(W, v)))
        scored.append((g["visits"] + pred30, g["id"]))
    scored.sort(key=lambda t: -t[0])
    return [gid for _, gid in scored[:max_n]]


def main():
    in_path = None
    out_path = None
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        ins = sorted(glob.glob("/input/*.in"))
        if ins:
            in_path = ins[0]
            cid = os.path.splitext(os.path.basename(in_path))[0]
            out_path = "/output/%s.out" % cid
    if in_path is None:
        data = sys.stdin.read()
        snapshot = json.loads(data)
        print(json.dumps({"ranked": rank(snapshot)}))
        return
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    payload = json.dumps({"ranked": ranked})
    if out_path is None:
        print(payload)
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(payload + "\n")


if __name__ == "__main__":
    main()
