#!/usr/bin/env python3
"""Undervisited Radar: rank small Roblox games by breakout potential.

Reads snapshot JSON files, scores every game that still sits below
25,000 lifetime visits by how much of the remaining distance to
100,000 visits a 30-day projection covers, then outputs a short
ranked shortlist.  The projection blends recent growth, engagement
quality and a platform-wide drift estimate, and the final list
length is chosen so quiet weeks can legitimately produce an
empty answer instead of forced guesses.

Standard library only, no network access, fully deterministic.
"""

import bisect
import json
import math
import os
import statistics
import sys

# ---------------------------------------------------------------------------
# Tuned constants (fitted offline against labelled snapshots).
# ---------------------------------------------------------------------------
W_FAV = 0.355          # weight of favourite-rate percentile in "staying"
JUMP_S = 5.694         # jump ratio above which a spike branch is used
TAIL_F = 0.409         # fraction of a spike kept as one-off tail visits
YOUNG_LVL = 0.729      # level blend weight on the last day for young games
GP0 = -0.054           # young-game growth: intercept
GP1 = 0.07             # young-game growth: staying coefficient
GP2 = -0.151           # young-game growth: drift coefficient
GY_SLOPE = -0.036      # young-game growth: raw-slope coefficient
W_REC = 0.141          # growth weight on the recent (7d) slope
W3 = -0.052            # growth weight on the 3d slope
W_PRED = 1.044         # level blend weight on the trend prediction
SHRINK_K = 4.103       # shrinkage strength toward platform drift
G_CAP = 0.277          # upper clamp for daily log growth
RESID_PEN = 0.093      # growth penalty per unit of excess residual
T0 = 0.013             # persistence: intercept (days)
T1 = 23.083            # persistence: staying coefficient
T_AGE = -4.149         # persistence: freshness term coefficient
T_DRIFT = 215.7        # persistence: drift coefficient
AGE0 = 30.753          # age (days) where extra persistence decay starts
AGE_TAU = 65.164       # decay scale for older games
DRIFT_W = 1.956        # post-persistence drift weight
DEC = 0.015            # post-persistence decay for low staying power
SEL_A = 1.6222         # selection logistic: slope on log ratio
SEL_B = 0.1024         # selection logistic: intercept
SEL_C = 1.8508         # selection logistic: drift coefficient
SEL_FLOOR = 0.3965     # minimum probability for the last pick

VISIT_CAP = 25000      # only games below this many visits may be picked
TARGET = 100000        # breakout threshold
HORIZON = 30           # projection length in days
MAX_PICKS = 10


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def sigmoid(z):
    """Logistic function, written to avoid overflow for extreme z."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def median(values):
    return statistics.median(values) if values else 0.0


def theil_sen(ys):
    """Median of all pairwise slopes; robust trend for short series."""
    n = len(ys)
    if n < 2:
        return 0.0
    slopes = []
    for i in range(n):
        yi = ys[i]
        for j in range(i + 1, n):
            slopes.append((ys[j] - yi) / (j - i))
    return statistics.median(slopes)


def percentile_ranks(values):
    """For each value, the fraction of the sample less than or equal to it."""
    ordered = sorted(values)
    total = len(ordered)
    if total == 0:
        return []
    return [bisect.bisect_right(ordered, v) / total for v in values]


def platform_drift(games):
    """Typical daily log drift among established games in the snapshot."""
    drifts = []
    for g in games:
        daily = g.get("daily_visits") or []
        age = g.get("days_since_release", 0)
        if g.get("visits", 0) >= VISIT_CAP and age >= 14 and len(daily) >= 14:
            recent = sum(daily[-7:]) / 7.0
            early = sum(daily[:7]) / 7.0
            drifts.append(math.log((recent + 1.0) / (early + 1.0)) / 7.0)
    return statistics.median(drifts) if drifts else 0.0


def project_ratio(game, favr_pct, sess_pct, drift):
    """Projected 30-day visits divided by visits still needed for 100k."""
    visits = game.get("visits", 0)
    need = max(TARGET - visits, 1)
    daily = [float(v) for v in (game.get("daily_visits") or [])]
    age = max(game.get("days_since_release", len(daily)) or 0, 0)

    if age < len(daily):
        active = daily[len(daily) - age:] if age > 0 else []
    else:
        active = list(daily)
    n = len(active)
    if n == 0:
        return 0.0

    ys = [math.log1p(v) for v in active]
    slope_all = theil_sen(ys)
    slope_recent = theil_sen(ys[-7:]) if n >= 3 else slope_all
    slope_3 = theil_sen(ys[-3:]) if n >= 2 else 0.0

    intercept = median([ys[i] - slope_all * i for i in range(n)])
    predicted = math.expm1(intercept + slope_all * n)
    if n >= 5:
        residual = median(
            [abs(ys[i] - (intercept + slope_all * i)) for i in range(n)]
        )
    else:
        residual = 0.0

    # Largest day-over-baseline jump and where it happened.
    jump = 0.0
    jump_day = -1
    for t in range(2, n):
        baseline = max(median(active[max(0, t - 4):t]), 1.0)
        ratio_t = active[t] / baseline
        if ratio_t > jump:
            jump = ratio_t
            jump_day = t

    if jump_day >= 2:
        pre = active[:jump_day]
        base_level = median(pre[-3:])
        slope_pre = theil_sen([math.log1p(v) for v in pre])
    else:
        base_level = median(active[-3:])
        slope_pre = slope_all

    staying = W_FAV * favr_pct + (1.0 - W_FAV) * sess_pct
    last = active[-1]

    if jump > JUMP_S and jump_day >= 2 and n >= 5:
        # Spike branch: trust the pre-spike level, keep part of the excess.
        level = base_level
        growth = slope_pre
        tail = max(last - base_level, 0.0) * TAIL_F
    elif n <= 3:
        # Very young game: level from the few observed days, growth
        # driven mostly by engagement quality and platform drift.
        level = YOUNG_LVL * last + (1.0 - YOUNG_LVL) * (sum(active) / n)
        growth = (
            GP0
            + GP1 * staying
            + GP2 * drift * 10.0
            + GY_SLOPE * clamp(slope_all, -0.3, 0.3)
        )
        tail = 0.0
    else:
        growth = (
            W_REC * slope_recent
            + W3 * slope_3
            + (1.0 - W_REC - W3) * slope_all
        )
        level = math.expm1(
            W_PRED * math.log1p(max(predicted, 0.0))
            + (1.0 - W_PRED) * math.log1p(median(active[-3:]))
        )
        growth -= RESID_PEN * max(0.0, residual - 0.30)
        tail = 0.0

    # Shrink the game's own growth toward the platform drift; games
    # with more observed days keep more of their own signal.
    growth = growth * n / (n + SHRINK_K) + drift * SHRINK_K / (n + SHRINK_K)
    growth = clamp(growth, -0.08, G_CAP)

    persist = T0 + T1 * staying + T_AGE * math.exp(-age / 25.0) + T_DRIFT * drift
    persist *= math.exp(-max(0.0, age - AGE0) / AGE_TAU)
    persist = clamp(persist, 0.0, 30.0)

    post = clamp(drift * DRIFT_W - DEC * (1.0 - staying), -0.08, 0.08)

    total = tail
    for t in range(1, HORIZON + 1):
        exponent = growth * min(t, persist) + post * max(0.0, t - persist)
        total += level * math.exp(clamp(exponent, -3.0, 6.0))
    return total / need


def choose_shortlist(scored, drift):
    """Pick how many of the top games to output.

    Each candidate gets a breakout probability from its ratio.
    The list length maximises expected discounted hits relative
    to the expected number of breakouts, which naturally yields
    short or empty lists in weeks with no strong candidates.
    """
    if not scored:
        return []

    probs = []
    for _gid, ratio in scored:
        z = SEL_A * math.log(max(ratio, 1e-9)) + SEL_B + SEL_C * drift * 30.0
        probs.append(sigmoid(z))

    expected = min(sum(probs), float(MAX_PICKS))
    weights = [1.0 / math.log2(i + 1) for i in range(1, MAX_PICKS + 1)]
    # Prefix sums of the rank weights: weight_prefix[k] = W(k).
    weight_prefix = [0.0]
    for w in weights:
        weight_prefix.append(weight_prefix[-1] + w)

    limit = min(MAX_PICKS, len(scored))
    best_len = 0
    best_value = 0.0
    hits = 0.0
    for length in range(1, limit + 1):
        hits += probs[length - 1] * weights[length - 1]
        denom = weight_prefix[max(length, round(expected))]
        value = hits / denom if denom > 0 else 0.0
        if value > best_value:
            best_value = value
            best_len = length

    while best_len > 0 and probs[best_len - 1] < SEL_FLOOR:
        best_len -= 1

    return [gid for gid, _ratio in scored[:best_len]]


def rank_games(snapshot):
    games = snapshot.get("games") or []
    if not games:
        return []

    fav_rates = [
        (g.get("favorites", 0) or 0) / max(g.get("visits", 0) or 0, 1)
        for g in games
    ]
    sessions = [g.get("avg_session_min", 0) or 0 for g in games]
    fav_pcts = percentile_ranks(fav_rates)
    sess_pcts = percentile_ranks(sessions)
    drift = platform_drift(games)

    scored = []
    seen = set()
    for idx, game in enumerate(games):
        gid = game.get("id")
        if gid is None or gid in seen:
            continue
        seen.add(gid)
        if (game.get("visits", 0) or 0) >= VISIT_CAP:
            continue
        ratio = project_ratio(game, fav_pcts[idx], sess_pcts[idx], drift)
        scored.append((gid, ratio))

    scored.sort(key=lambda item: (-item[1], str(item[0])))
    return choose_shortlist(scored, drift)


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


def main(argv):
    if len(argv) >= 3:
        src, dst = argv[1], argv[2]
        if os.path.isdir(src):
            run_directory(src, dst)
        else:
            process_file(src, dst)
        return 0

    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    run_directory(in_dir, out_dir)
    return 0


def run_directory(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(
        name for name in os.listdir(in_dir) if name.endswith(".in")
    )
    for name in names:
        out_name = name[:-3] + ".out"
        process_file(os.path.join(in_dir, name), os.path.join(out_dir, out_name))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
