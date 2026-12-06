"""Undervisited Radar: rank small Roblox games by breakout potential.

Reads one JSON snapshot per input file and writes an ordered shortlist of
game ids that look most likely to pass 100,000 visits within 30 days.
Only games below 25,000 visits can appear. The method is fully offline,
deterministic, and uses only the Python standard library.
"""

import json
import math
import os
import sys

# Tuned model constants.
W_FAV = 0.355
JUMP_S = 5.694
TAIL_F = 0.409
YOUNG_LVL = 0.729
GP0 = -0.054
GP1 = 0.07
GP2 = -0.151
GY_SLOPE = -0.036
W_REC = 0.141
W3 = -0.052
W_PRED = 1.044
SHRINK_K = 4.103
G_CAP = 0.277
RESID_PEN = 0.093
T0 = 0.013
T1 = 23.083
T_AGE = -4.149
T_DRIFT = 215.7
AGE0 = 30.753
AGE_TAU = 65.164
DRIFT_W = 1.956
DEC = 0.015
SEL_A = 1.6222
SEL_B = 0.1024
SEL_C = 1.8508
SEL_FLOOR = 0.3965

MAX_VISITS = 25000
TARGET_VISITS = 100000
HORIZON = 30
MAX_PICKS = 10


def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def median(values):
    vals = sorted(values)
    count = len(vals)
    if count == 0:
        return 0.0
    mid = count // 2
    if count % 2 == 1:
        return float(vals[mid])
    return (float(vals[mid - 1]) + float(vals[mid])) / 2.0


def mean(values):
    if not values:
        return 0.0
    return sum(values) / len(values)


def theil_sen(ys):
    """Median of all pairwise slopes; robust to a single wild day."""
    count = len(ys)
    if count < 2:
        return 0.0
    slopes = []
    for i in range(count):
        for j in range(i + 1, count):
            slopes.append((ys[j] - ys[i]) / (j - i))
    return median(slopes)


def percentile_ranks(values):
    """Fraction of entries less than or equal to each value."""
    total = len(values)
    if total == 0:
        return []
    ordered = sorted(values)
    ranks = []
    for value in values:
        # Count how many sorted entries are <= value (bisect_right).
        lo = 0
        hi = total
        while lo < hi:
            mid = (lo + hi) // 2
            if ordered[mid] <= value:
                lo = mid + 1
            else:
                hi = mid
        ranks.append(lo / total)
    return ranks


def platform_drift(games):
    """Typical recent growth among already-large games.

    Large, established games reveal whether the whole platform is
    heating up or cooling down in this snapshot.
    """
    drifts = []
    for game in games:
        visits = float(game.get("visits", 0) or 0)
        age = int(game.get("days_since_release", 0) or 0)
        daily = game.get("daily_visits") or []
        if visits >= MAX_VISITS and age >= 14 and len(daily) >= 14:
            recent = mean([float(v) for v in daily[-7:]])
            early = mean([float(v) for v in daily[:7]])
            drifts.append(math.log((recent + 1.0) / (early + 1.0)) / 7.0)
    if not drifts:
        return 0.0
    return median(drifts)


def project_ratio(game, favr_pct, sess_pct, drift):
    """Projected 30-day visits divided by the visits still needed."""
    visits = float(game.get("visits", 0) or 0)
    daily_raw = game.get("daily_visits") or []
    daily = [float(v) for v in daily_raw]
    age_value = game.get("days_since_release")
    if age_value is None:
        age = len(daily)
    else:
        age = int(age_value)
    if age < 0:
        age = 0

    if age < len(daily):
        active = daily[-age:]
    else:
        active = list(daily)
    n = len(active)
    need = max(TARGET_VISITS - visits, 1.0)
    if n == 0:
        return 0.0

    last = active[-1]
    ys = [math.log1p(v) for v in active]
    slope_all = theil_sen(ys)
    recent_ys = ys[-7:]
    if len(recent_ys) >= 3:
        slope_recent = theil_sen(recent_ys)
    else:
        slope_recent = slope_all
    last3_ys = ys[-3:]
    if len(last3_ys) >= 2:
        slope_3 = theil_sen(last3_ys)
    else:
        slope_3 = 0.0

    intercept = median([ys[i] - slope_all * i for i in range(n)])
    predicted = math.expm1(intercept + slope_all * n)
    if n >= 5:
        residual = median(
            [abs(ys[i] - (intercept + slope_all * i)) for i in range(n)]
        )
    else:
        residual = 0.0

    # Largest one-day jump versus the median of up to four prior days.
    jump = -1.0
    jump_day = -1
    for t in range(2, n):
        prior = active[max(0, t - 4):t]
        denom = max(median(prior), 1.0)
        ratio_t = active[t] / denom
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

    if jump > JUMP_S and jump_day >= 2 and n >= 5:
        # A sharp spike: trust the pre-spike level and slope, and credit
        # only a fraction of the spike excess as a one-off tail.
        level = base_level
        growth = slope_pre
        tail = max(last - base_level, 0.0) * TAIL_F
    elif n <= 3:
        # Very young games have almost no trend signal, so staying power
        # and the platform drift carry the growth estimate.
        level = YOUNG_LVL * last + (1.0 - YOUNG_LVL) * mean(active)
        growth = (
            GP0
            + GP1 * staying
            + GP2 * drift * 10.0
            + GY_SLOPE * clamp(slope_all, -0.3, 0.3)
        )
        tail = 0.0
    else:
        growth = W_REC * slope_recent + W3 * slope_3 + (1.0 - W_REC - W3) * slope_all
        level = math.expm1(
            W_PRED * math.log1p(max(predicted, 0.0))
            + (1.0 - W_PRED) * math.log1p(median(active[-3:]))
        )
        growth -= RESID_PEN * max(0.0, residual - 0.30)
        tail = 0.0

    # Shrink noisy per-game growth toward the platform drift.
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


def choose_length(probs):
    """Pick the list length that maximises expected discounted score.

    Returning a shorter list (or none) protects the score in weeks
    with no real breakout.
    """
    limit = min(MAX_PICKS, len(probs))
    if limit == 0:
        return 0
    weights = [1.0 / math.log2(i + 1) for i in range(1, MAX_PICKS + 1)]
    prefix_w = [0.0]
    for w in weights:
        prefix_w.append(prefix_w[-1] + w)
    expected = min(sum(probs), 10.0)
    expected_rounded = round(expected)

    best_len = 0
    best_value = 0.0
    running = 0.0
    for length in range(1, limit + 1):
        running += probs[length - 1] * weights[length - 1]
        denom = prefix_w[max(length, expected_rounded)]
        value = running / denom if denom > 0 else 0.0
        if value > best_value:
            best_value = value
            best_len = length
    while best_len > 0 and probs[best_len - 1] < SEL_FLOOR:
        best_len -= 1
    return best_len


def rank_snapshot(games):
    if not games:
        return []
    fav_rates = []
    sessions = []
    for game in games:
        visits = float(game.get("visits", 0) or 0)
        favorites = float(game.get("favorites", 0) or 0)
        fav_rates.append(favorites / max(visits, 1.0))
        sessions.append(float(game.get("avg_session_min", 0) or 0))
    favr_pcts = percentile_ranks(fav_rates)
    sess_pcts = percentile_ranks(sessions)
    drift = platform_drift(games)

    scored = []
    for idx, game in enumerate(games):
        game_id = game.get("id")
        if game_id is None:
            continue
        visits = float(game.get("visits", 0) or 0)
        if visits >= MAX_VISITS:
            continue
        ratio = project_ratio(game, favr_pcts[idx], sess_pcts[idx], drift)
        scored.append((ratio, str(game_id), game_id))

    scored.sort(key=lambda item: (-item[0], item[1]))

    # Keep only the first (strongest) entry per id.
    seen = set()
    ranked = []
    for ratio, id_text, game_id in scored:
        if id_text in seen:
            continue
        seen.add(id_text)
        ranked.append((ratio, game_id))

    probs = []
    for ratio, _game_id in ranked:
        logit = SEL_A * math.log(max(ratio, 1e-9)) + SEL_B + SEL_C * drift * 30.0
        probs.append(1.0 / (1.0 + math.exp(-logit)))

    length = choose_length(probs)
    return [game_id for _ratio, game_id in ranked[:length]]


def process_file(input_path, output_path):
    with open(input_path, "r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        games = data.get("games") or []
    elif isinstance(data, list):
        games = data
    else:
        games = []
    ranked = rank_snapshot(games)
    parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    if len(argv) >= 3:
        process_file(argv[1], argv[2])
        return 0
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(output_dir, exist_ok=True)
    names = sorted(name for name in os.listdir(input_dir) if name.endswith(".in"))
    for name in names:
        stem = name[:-3]
        process_file(
            os.path.join(input_dir, name),
            os.path.join(output_dir, stem + ".out"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
