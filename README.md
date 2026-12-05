# Undervisited Radar

A program for the make.fun bounty "Undervisited Radar: Rank the Next
Roblox Breakout" ($500).

For each snapshot in `INPUT_DIR` (default `/input`) it writes a
`{"ranked": [...]}` answer to `OUTPUT_DIR` (default `/output`): the games
with fewer than 25,000 visits most likely to reach 100,000 visits within
the 30 days after the snapshot, likeliest first, at most 10 of them.

## How it works

1. **Per-game features.** From each eligible game's 14 daily visit counts
   it derives the recent level (log means of the last 3 and 7 days),
   log-linear growth slopes (whole window, recent half, first half), the
   one-day spike ratio (a single spike that fades is penalised), and the
   staying-power signals: favorites per visit and average session length.
   Age, history length, up-day share and interactions of growth with
   level, newness, favorites and session length complete the feature set.
2. **Breakout probability.** A logistic model fitted on the 12 public
   practice snapshots (weights embedded in `main.py` as constants) maps
   the features to a breakout probability.
3. **Week classification.** Established games (25,000+ visits) cannot be
   picked but reveal the platform drift: the median per-game
   second-half/first-half daily ratio and the slope of their total daily
   series classify the week. A clearly falling platform means a week
   where nothing breaks out, answered with an empty list; a strongly
   rising platform means a viral week, a mildly rising one a normal week,
   and the rest a quiet week.
4. **List length.** The number of picks maximises the expected contest
   score (discounted 1/log2(rank+1) gains) given the ranked probabilities
   and the week's estimated breakout count, so quiet weeks get short
   lists and viral weeks get the full ten.

The program is deterministic, offline, and uses only the Python 3.13
standard library. It handles the short public example format (7 daily
counts, no creator field) as well as full snapshots.

## Running

```sh
INPUT_DIR=/path/to/inputs OUTPUT_DIR=/path/to/outputs python3 main.py
```

Every `*.in` file in the input directory produces a same-stem `.out`
file in the output directory.
