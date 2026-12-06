[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mamad665/makefun-undervisited-radar-20261206/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mamad665/makefun-undervisited-radar-20261206/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

This entry tackles the make.fun Undervisited Radar challenge: given a single snapshot of Roblox games, pick the small games most likely to break past 100,000 visits in the next month. Every candidate starts below 25,000 visits, so the task is to separate steady climbers from one-day spikes and flat titles before the breakout is obvious. The program runs fully offline, uses only the Python standard library, and returns a short ranked list — sometimes empty when no game looks strong enough.

## Method

Growth is estimated on log visits with a Theil–Sen slope, the median of all pairwise slopes, which stays stable when a single day is unusually large or small. Recent and three-day slopes blend with the full-window slope so fresh momentum counts without letting one noisy day dominate.

Spikes are detected by comparing each day with the median of up to four previous days. When the largest jump is extreme, the projection falls back to the pre-spike level and slope and credits only part of the excess, so a viral blip that is already fading cannot outrank sustained growth.

Staying power combines each game's favorites rate and average session length as percentile ranks across the whole snapshot, together with a platform drift measured from large established games. Stronger staying power keeps growth alive longer in the 30-day projection, while weak engagement lets it decay sooner. Noisy per-game growth is also shrunk toward the platform drift.

Each game is scored by its projected 30-day visits divided by the visits it still needs to reach 100,000 — a headroom score that rewards both momentum and a reachable target. Games are ordered by this score, strongest first, with ties broken by game id so repeated runs always agree. Finally, an expected-score selection converts scores to breakout probabilities and chooses the list length that maximises expected discounted score, trimming weak tail picks below a confidence floor. In a week without a genuine breakout this returns an empty list instead of guessing, which protects the score when every candidate is likely to stall.

## Run

Run with `python3 main.py`. By default the program reads every `/input/<id>.in` file and writes the matching `/output/<id>.out` file containing `{"ranked": [...]}`. Set `MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` to override those directories, or pass two paths directly: `python3 main.py <input-file> <output-file>`.

## Files

- `main.py` — the complete ranking program.
- `LICENSE` — MIT licence.
