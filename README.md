[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mamad665/makefun-undervisited-radar-20261206/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mamad665/makefun-undervisited-radar-20261206/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

An offline forecaster for the make.fun competition "Undervisited Radar: Rank the Next Roblox Breakout". It reads one JSON snapshot of game records (name, creator, total visits, favorites, average session length, days since release, and the last 14 days of daily visits) and writes a ranked shortlist of at most 10 game ids: the games below 25,000 total visits most likely to pass 100,000 visits within the next 30 days, strongest first.

## Method

- **Sustained growth, robustly measured.** Each game's growth rate is a Theil–Sen slope over log1p(daily visits) since release, blended with its recent-7-day slope and shrunk toward the platform drift for short series. The level blends the trend's next-day prediction with the median of the last 3 days.
- **Spikes are not breakouts.** A day that jumps several times above the median of the four days before it marks a spike; such a game is projected from its pre-spike baseline plus a small decaying tail, so a one-day surge that fades earns no pick.
- **Staying power sets persistence.** Projected growth persists for a number of days that rises with the game's favorites-per-visit share and session length (percentiles inside the snapshot) and with the platform drift measured from established games, then settles to that drift. Older games get a shorter persistence window; very young games use a staying-power prior instead of a noisy slope.
- **Headroom decides.** The score is projected 30-day visits divided by the visits still needed to reach 100,000. Picks clear a confidence threshold that eases in a viral week (many strong candidates, upward drift) and that nothing clears in a week where nothing is breaking out — the answer then is an empty list, as it should be.

Parameters were fitted on the competition kit's 12 practice snapshots (quiet, normal, viral, and no-breakout weeks) and validated by leave-one-snapshot-out checks. The program is deterministic: two runs write identical bytes.

## Run

```sh
python3 main.py
```

Reads `/input/<id>.in` and writes `/output/<id>.out` (override with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`), or pass explicit input and output paths as arguments. No network, Python 3.13 standard library only.

## Files

- `main.py` — the entry program
- `LICENSE` — MIT licence
