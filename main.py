"""Undervisited Radar: rank the next Roblox breakout.

Reads every *.in snapshot in INPUT_DIR (default /input) and writes a
{"ranked": [...]} answer with the same stem to OUTPUT_DIR (default /output).

Model (fitted offline on the 12 public practice snapshots, weights embedded
below as constants):
  * Per eligible game (visits < 25000) we build 25 features from the daily
    visit series and the quality signals: level (log of recent daily means),
    log-linear growth slopes over the whole window / recent half / first
    half, acceleration (recent slope minus early slope), the recent-vs-week
    level ratio, favorites ratio, average session length, one-day spike
    ratio, total visits, log distance to the 100,000 line, age, share of
    up-days, days of history, and interactions of growth with level,
    newness, favorites and session length.
  * A logistic model turns the features into a breakout probability
    (a breakout needs visits + next-30-days >= 100000). A ridge model
    fitted to the log of the visits gained over the next 30 days provides
    a second view; the final ranking blends the two by percentile rank
    (0.7 logistic / 0.3 ridge).
  * The snapshot's week kind is estimated from the established games
    (visits >= 25000), which carry the platform drift but cannot be picked:
    the median per-game second-half/first-half daily ratio and the
    log-slope of their total daily series. A clearly falling platform
    (median ratio < 0.90 and slope < -0.005) means a no-breakout week and
    the answer is the empty list. A strongly rising platform means a viral
    week (target ~13 breakouts), a mildly rising one a normal week (~6),
    otherwise a quiet week (~3).
  * The list length k (0..10) maximises the expected contest score given
    the ranked probabilities and the week's target breakout count:
    expected numerator sum p_i / log2(i+1) over the denominator for
    max(k, min(target, 10)) ranks.

Deterministic, offline, standard library only.
"""

import json
import math
import os

# Logistic model fitted on the practice snapshots (standardised features).
# v2: extended feature set (acceleration, recent-vs-week level ratio, log
# distance to the 100k line, favorites*session interaction).
BIAS = -5.110966431365282
MU = [4.7122, 4.6248, 0.1494, 0.1425, 0.06, 1.0493, 1.3899, 1.9647, 8.0603,
      3.2573, 0.9114, 0.8523, 4.7275, 0.0974, 0.1273, 0.7028, 0.17, 0.1323,
      0.0398, 0.0529, 0.0825, 0.0874, 11.447, 1.7356, 0.0729]
SD = [1.5461, 1.5022, 0.8596, 1.4197, 0.9967, 0.5969, 0.7748, 1.4993, 1.315,
      4.3352, 0.3878, 0.2877, 1.571, 0.5039, 0.3333, 1.8836, 0.5228, 0.412,
      0.0797, 0.1041, 1.4917, 0.3996, 0.0715, 1.6858, 0.4136]
W = [0.3031, 0.0227, 0.1748, -0.2573, 0.0889, 0.485, 0.2807, -0.8009,
     0.1095, -0.1995, 0.0701, 0.483, 1.0855, 0.73, -0.0994, -0.3047,
     0.2412, -0.0399, 0.1243, 0.0776, -0.3043, 1.0873, 0.1612, -0.2735,
     -0.3625]

# Ridge weights (raw B features -> log1p of the visits gained in the next
# 30 days), fitted on the same practice snapshots with lambda 30. Used as a
# second ranking view, blended with the logistic probability by percentile
# rank (0.7 logistic / 0.3 ridge); the blend was more robust than either
# model alone in leave-one-snapshot-out checks.
RIDGE_W = [0.2905, -0.1252, 0.4994, -0.1207, 0.0224, 0.1288, 0.0878,
           -0.2812, 0.0199, -0.0231, 0.1857, 0.3513, 0.8088, -0.0081,
           0.1919, -0.1407, 0.1856, 0.1302, 0.1978, 0.2182, -0.143,
           0.4157, 0.2727, -0.0321, -0.0669]

RANK_W = [1.0 / math.log2(i + 1) for i in range(1, 11)]


def _slope(vals):
    """Log-linear slope of a series of positive counts."""
    if len(vals) < 3:
        return 0.0
    ys = [math.log(x + 1.0) for x in vals]
    n = len(ys)
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def features(g):
    d = [float(x) for x in g.get("daily_visits", [])]
    nz = [x for x in d if x > 0]
    m = len(nz)
    s_all = _slope(nz)
    s7 = _slope(nz[-7:])
    sf = _slope(nz[:max(3, m // 2)])
    last3 = sum(d[-3:]) / 3.0 if d else 0.0
    last7 = sum(d[-7:]) / 7.0 if d else 0.0
    last1 = d[-1] if d else 0.0
    visits = float(g.get("visits", 0))
    fav = float(g.get("favorites", 0)) / max(1.0, visits)
    sess = float(g.get("avg_session_min", 0.0))
    spike = (max(d) / max(1.0, sum(nz) / max(1, m))) if d else 0.0
    inc = (sum(1 for a, b in zip(nz, nz[1:]) if b > a) / max(1, m - 1)) if m else 0.0
    age = float(g.get("days_since_release", 1))
    new = 1.0 if age <= 4 else 0.0
    return [
        math.log1p(last3),
        math.log1p(last7),
        s_all * 10.0,
        s7 * 10.0,
        sf * 10.0,
        fav * 20.0,
        sess / 10.0,
        spike,
        math.log1p(visits),
        age / 30.0,
        inc * 2.0,
        m / 14.0,
        math.log1p(last1),
        s_all * math.log1p(last3),
        new,
        new * math.log1p(last3),
        (sess / 10.0) * new,
        fav * 20.0 * new,
        max(0.0, s_all) * (fav * 20.0),
        max(0.0, s_all) * (sess / 10.0),
        (s7 - sf) * 10.0,
        math.log((last3 + 1.0) / (last7 + 1.0)),
        math.log1p(max(0.0, 100000.0 - visits)),
        fav * sess * 2.0,
        max(0.0, s_all) * math.log((last3 + 1.0) / (last7 + 1.0)) * 10.0,
    ]


def probability(g):
    x = features(g)
    z = BIAS + sum(W[i] * (x[i] - MU[i]) / SD[i] for i in range(len(W)))
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def week_target(games):
    """Estimate the week's breakout-count target from established games."""
    big = [g for g in games if float(g.get("visits", 0)) >= 25000]
    if not big:
        return 4
    n = min(len(g.get("daily_visits", [])) for g in big)
    if n < 4:
        return 4
    half = n // 2
    tot = [sum(float(g["daily_visits"][i]) for g in big) for i in range(n)]
    slope = _slope([max(1.0, x) for x in tot]) if all(x > 0 for x in tot) else 0.0
    ratios = []
    for g in big:
        d = g["daily_visits"]
        f = sum(d[:half])
        s = sum(d[half:])
        if f > 200:
            ratios.append(s / f)
    if not ratios:
        return 4
    ratios.sort()
    med = ratios[len(ratios) // 2]
    if med < 0.90 and slope < -0.005:
        return 0  # platform falling: a week where nothing breaks out
    if med >= 1.15:
        return 13  # viral week
    if med >= 1.00:
        return 6  # normal week
    return 3  # quiet week (2-4 breakouts; the midpoint shortens the list)


def _percentiles(pairs):
    """pairs: list of (value, game_id). Returns {game_id: percentile 0..1}."""
    order = sorted(pairs, key=lambda t: (t[0], t[1]))
    n = len(order)
    if n == 1:
        return {order[0][1]: 1.0}
    return {gid: i / (n - 1) for i, (_, gid) in enumerate(order)}


def rank_snapshot(games):
    target = week_target(games)
    if target == 0:
        return []
    probs = {}
    ridge = {}
    for g in games:
        if float(g.get("visits", 0)) >= 25000:
            continue
        gid = str(g["id"])
        probs[gid] = probability(g)
        x = features(g)
        ridge[gid] = sum(RIDGE_W[i] * x[i] for i in range(len(RIDGE_W)))
    if not probs:
        return []
    pct_p = _percentiles([(v, k) for k, v in probs.items()])
    pct_r = _percentiles([(v, k) for k, v in ridge.items()])
    scored = [(0.7 * pct_p[gid] + 0.3 * pct_r[gid], gid) for gid in probs]
    scored.sort(key=lambda t: (-t[0], t[1]))
    best_k, best_e = 0, 0.0
    for k in range(1, min(10, len(scored)) + 1):
        num = sum(probs[scored[i][1]] * RANK_W[i] for i in range(k))
        den = sum(RANK_W[:max(k, min(10, target))])
        e = num / den if den else 0.0
        if e > best_e:
            best_e, best_k = e, k
    return [gid for _, gid in scored[:best_k]]


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap.get("games", []))
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
