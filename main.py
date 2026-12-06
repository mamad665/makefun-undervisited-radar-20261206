"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot of game records from each /input/<id>.in file and
writes a ranked shortlist of at most 10 game ids to /output/<id>.out as
{"ranked": [...]}. Only games below 25,000 total visits may be picked.

Method (offline, deterministic, no network):
  * Estimate each eligible game's recent daily-visit level and its sustained
    log-growth rate with Theil-Sen slopes over log1p(daily visits) since
    release (full window, recent 7 days, and last 3 days), which are robust
    to one noisy day. Short series shrink toward the platform drift.
  * Detect one-day spikes: a day that jumps several times above the median
    of the four days before it. A spiked game is projected from its
    pre-spike baseline plus a small decaying tail, not from the spike.
  * Project the next 30 days: growth persists for a number of days that
    rises with the game's staying power (its favorites-per-visit share and
    average session length, as percentiles inside the snapshot) and with
    the platform drift measured from established games, then settles to
    that drift. Older games get a shorter persistence window; very young
    games use a staying-power prior instead of a noisy slope.
  * Score = projected 30-day visits / visits still needed to reach 100,000,
    converted to a breakout probability. The shortlist length is chosen to
    maximize the expected ranking score: in a viral week that means ten
    picks, in a quiet week a few, and in a week where nothing is breaking
    out the best list is empty.
"""

import json
import math
import os
import statistics
import sys

# Model parameters, fitted on the kit's 12 practice snapshots.
PARAMS = {
    "w_fav": 0.355,      # weight of favorites percentile in staying power
    "jump_s": 5.694,     # spike jump ratio over the prior-4-day median
    "tail_f": 0.409,     # decaying-tail credit per excess visit on the last day
    "young_lvl": 0.729,  # level weight on the last day for games aged <= 3 days
    "gp0": -0.054,       # young-game prior growth: base
    "gp1": 0.07,         # young-game prior growth: per unit of staying power
    "gp2": -0.151,       # young-game prior growth: per unit of platform drift
    "gy_slope": -0.036,  # young-game prior growth: weight on observed slope
    "w_rec": 0.141,      # weight of the recent-7-day slope
    "w3": -0.052,        # weight of the last-3-day slope
    "w_pred": 1.044,     # level weight on the trend prediction vs median of last 3
    "shrink_k": 4.103,   # shrink growth toward platform drift for short series
    "g_cap": 0.277,      # cap on daily log-growth
    "resid_pen": 0.093,  # growth penalty per unit of trend residual above 0.30
    "t0": 0.013,         # growth persistence days: base
    "t1": 23.083,        # growth persistence days: per unit of staying power
    "t_age": -4.149,     # growth persistence days: youth term scale
    "t_drift": 215.7,    # growth persistence days: per unit of platform drift
    "age0": 30.753,      # age after which persistence decays
    "age_tau": 65.164,   # persistence decay scale in days of age
    "drift_w": 1.956,    # post-growth daily drift weight
    "dec": 0.015,        # post-growth decay for low staying power
    "sel_a": 1.6222,     # probability calibration: slope on log ratio
    "sel_b": 0.1024,     # probability calibration: intercept
    "sel_c": 1.8508,     # probability calibration: per unit of 30-day drift
    "sel_floor": 0.3965, # minimum breakout probability for the last pick
}

ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000
HORIZON_DAYS = 30
MAX_PICKS = 10
RANK_WEIGHTS = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
WEIGHT_SUMS = [sum(RANK_WEIGHTS[:i]) for i in range(MAX_PICKS + 1)]


def median(values):
    return statistics.median(values) if values else 0.0


def theil_sen_slope(ys):
    """Median pairwise slope; robust to a single outlying day."""
    n = len(ys)
    if n < 2:
        return 0.0
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((ys[j] - ys[i]) / (j - i))
    return median(slopes)


def percentile_rank(sorted_values, value):
    """Fraction of sorted_values less than or equal to value."""
    lo, hi = 0, len(sorted_values)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_values[mid] <= value:
            lo = mid + 1
        else:
            hi = mid
    return lo / max(len(sorted_values), 1)


def platform_drift(games):
    """Median daily log-growth of established games (the week's drift)."""
    drifts = []
    for game in games:
        daily = game["daily_visits"]
        if game["visits"] >= ELIGIBLE_VISITS and game["days_since_release"] >= 14 and len(daily) >= 14:
            first = sum(daily[:7]) / 7.0
            last = sum(daily[-7:]) / 7.0
            drifts.append(math.log((last + 1) / (first + 1)) / 7.0)
    return median(drifts) if drifts else 0.0


def game_features(game, favr_sorted, sess_sorted):
    daily = game["daily_visits"]
    length = len(daily)
    age = game["days_since_release"]
    active = daily[max(0, length - age):] if age < length else list(daily)
    if not active:
        active = list(daily)
    ys = [math.log1p(x) for x in active]
    slope_all = theil_sen_slope(ys)
    slope_recent = theil_sen_slope(ys[-7:]) if len(ys) >= 3 else slope_all
    slope_3 = theil_sen_slope(ys[-3:]) if len(ys) >= 2 else 0.0
    intercept = median([y - slope_all * i for i, y in enumerate(ys)]) if ys else 0.0
    predicted = math.expm1(intercept + slope_all * len(ys))
    residual = 0.0
    if len(ys) >= 5:
        residual = median([abs(y - (intercept + slope_all * i)) for i, y in enumerate(ys)])

    jump = 1.0
    jump_day = -1
    for t in range(2, len(active)):
        prior = active[max(0, t - 4):t]
        ratio = active[t] / max(median(prior), 1.0)
        if ratio > jump:
            jump = ratio
            jump_day = t
    if jump_day >= 2:
        pre = active[:jump_day]
        base_level = median(pre[-3:])
        slope_pre = theil_sen_slope([math.log1p(x) for x in pre])
    else:
        base_level = median(active[-3:])
        slope_pre = slope_all

    favr = game["favorites"] / max(game["visits"], 1)
    return {
        "id": game["id"],
        "age": age,
        "n": len(active),
        "slope_all": slope_all,
        "slope_recent": slope_recent,
        "slope_3": slope_3,
        "slope_pre": slope_pre,
        "predicted": max(predicted, 0.0),
        "median3": median(active[-3:]),
        "last": active[-1],
        "mean_active": sum(active) / len(active),
        "jump": jump,
        "jump_day": jump_day,
        "base_level": base_level,
        "residual": residual,
        "favr_pct": percentile_rank(favr_sorted, favr),
        "sess_pct": percentile_rank(sess_sorted, game["avg_session_min"]),
        "need": max(TARGET_VISITS - game["visits"], 1),
    }


def projection_ratio(f, drift, p):
    """Projected visits over the next 30 days, divided by visits needed."""
    staying = p["w_fav"] * f["favr_pct"] + (1 - p["w_fav"]) * f["sess_pct"]
    tail = 0.0
    if f["jump"] > p["jump_s"] and f["jump_day"] >= 2 and f["n"] >= 5:
        level = f["base_level"]
        growth = f["slope_pre"]
        tail = max(f["last"] - f["base_level"], 0.0) * p["tail_f"]
    elif f["n"] <= 3:
        level = p["young_lvl"] * f["last"] + (1 - p["young_lvl"]) * f["mean_active"]
        growth = (
            p["gp0"]
            + p["gp1"] * staying
            + p["gp2"] * drift * 10
            + p["gy_slope"] * max(-0.3, min(0.3, f["slope_all"]))
        )
    else:
        growth = (
            p["w_rec"] * f["slope_recent"]
            + p["w3"] * f["slope_3"]
            + (1 - p["w_rec"] - p["w3"]) * f["slope_all"]
        )
        level = math.expm1(
            p["w_pred"] * math.log1p(max(f["predicted"], 0.0))
            + (1 - p["w_pred"]) * math.log1p(f["median3"])
        )
        growth -= p["resid_pen"] * max(0.0, f["residual"] - 0.30)

    k = p["shrink_k"]
    growth = growth * f["n"] / (f["n"] + k) + drift * k / (f["n"] + k)
    growth = max(-0.08, min(p["g_cap"], growth))

    persist = (
        p["t0"]
        + p["t1"] * staying
        + p["t_age"] * math.exp(-f["age"] / 25.0)
        + p["t_drift"] * drift
    )
    persist *= math.exp(-max(0.0, f["age"] - p["age0"]) / p["age_tau"])
    persist = max(0.0, min(30.0, persist))

    post = drift * p["drift_w"] - p["dec"] * (1 - staying)
    post = max(-0.08, min(0.08, post))

    total = tail
    level = max(level, 0.0)
    for t in range(1, HORIZON_DAYS + 1):
        exponent = growth * min(t, persist) + post * max(0.0, t - persist)
        total += level * math.exp(max(-3.0, min(6.0, exponent)))
    return total / f["need"]


def breakout_probability(ratio, drift, p):
    z = p["sel_a"] * math.log(max(ratio, 1e-9)) + p["sel_b"] + p["sel_c"] * drift * 30
    return 1.0 / (1.0 + math.exp(-z))


def choose_picks(scored, drift, p):
    """List length maximizing the expected discounted ranking score."""
    probs = [breakout_probability(ratio, drift, p) for ratio, _ in scored]
    expected_breakouts = min(sum(probs), float(MAX_PICKS))
    best_length, best_value, numerator = 0, 0.0, 0.0
    for length in range(1, min(MAX_PICKS, len(scored)) + 1):
        numerator += probs[length - 1] * RANK_WEIGHTS[length - 1]
        denominator = WEIGHT_SUMS[max(length, int(round(expected_breakouts)))]
        value = numerator / denominator if denominator else 0.0
        if value > best_value:
            best_value, best_length = value, length
    while best_length > 0 and probs[best_length - 1] < p["sel_floor"]:
        best_length -= 1
    return [gid for _, gid in scored[:best_length]]


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    favr_sorted = sorted(g["favorites"] / max(g["visits"], 1) for g in games)
    sess_sorted = sorted(g["avg_session_min"] for g in games)
    drift = platform_drift(games)
    p = PARAMS

    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_VISITS:
            continue
        f = game_features(game, favr_sorted, sess_sorted)
        scored.append((projection_ratio(f, drift, p), f["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return choose_picks(scored, drift, p)


def solve_one(input_path, output_path):
    with open(input_path, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


def main(argv):
    if len(argv) >= 3:
        solve_one(argv[1], argv[2])
        return 0
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(output_dir, exist_ok=True)
    for name in sorted(os.listdir(input_dir)):
        if name.endswith(".in"):
            solve_one(os.path.join(input_dir, name), os.path.join(output_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
