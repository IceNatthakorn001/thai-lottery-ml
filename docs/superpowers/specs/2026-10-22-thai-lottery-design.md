# Can ML Predict the Thai Lottery? — Design

Date: 2026-10-22

## Purpose

A resume portfolio project. It tests, with real data and honest evaluation,
whether machine learning can predict the Thai Government Lottery better than
chance. The expected answer is "no". The value is in showing correct method:
data collection, statistical testing, leakage-free backtesting, and a live,
tamper-evident forecast log.

Success = a public GitHub Pages site that shows (1) randomness test results,
(2) backtest results vs. the random baseline, (3) a live leaderboard that
updates itself every draw. Success does NOT depend on any model winning.

## Scope

- Randomness tests: first prize (each of 6 digit positions) and last-2 digits.
- Prediction target: last-2 digits (100 classes, chance top-1 = 1%).
- Not in scope: 3-digit prizes, near prizes, any "lucky number" product, LSTM.

## Data

- Source: GLO official API, `POST https://www.glo.or.th/api/checking/getLotteryResult`
  with body `{"date":"DD","month":"MM","year":"YYYY"}` (Gregorian year).
  - A draw day returns `response.result.data.first.number[0].value` (6-char
    string) and `response.result.data.last2.number[0].value` (2-char string),
    plus `response.result.date` (`YYYY-MM-DD`).
  - A non-draw day returns HTTP 200 with `"response": null`.
  - Verified 2026-10-22: data exists from 2010; 2008–2009 return null.
- Historical source (one-time import, never called by CI): myhora.com
  `https://myhora.com/lottery/stats.aspx?mx=09&vx=35` — one HTML page listing
  every draw from 16 Sep 1991 (2534 BE) to today (840 rows verified 2026-10-22).
  Each row: day, Thai month name, BE year, first prize, …, last-2 (2 ตัวล่าง).
  The page sits behind Cloudflare and sometimes returns a "Just a moment..."
  challenge; retry up to 5 times, then fail. The saved HTML goes to
  `data/raw/myhora_vx35.html`.
- First prize had 7 digits before 1995. 6-digit first prizes start 1 Jan 1995.
  Draws before that keep the 7-digit value; first-prize tests use 6-digit draws only.
- Cross-check: for every draw date in both sources (2010 →), first prize and
  last-2 must match exactly; any mismatch fails the import. Merged data uses
  myhora for dates before the first GLO draw and GLO from then on.
- Draw dates are irregular (usually 1st and 16th; also Jan 17, May 2, Dec 30,
  and skipped draws such as May 2020). So the scraper scans every calendar day
  and never assumes a schedule.
- Expected size: about 840 draws for last-2 (1991 →), about 760 with a 6-digit first prize (1995 →).
- Clean store: `data/draws.csv` with columns `draw_date,first_prize,last2`,
  all read and written as strings (leading zeros matter).
- Raw store: `data/raw/YYYY-MM-DD.json`, one file per draw day.
- Polite scraping: 0.5 s between requests; backfill resumes from the last
  date it saw (`data/raw/_scanned_until.txt`).

## Components (Python package `lotto`)

| Module | Job |
|---|---|
| `io.py` | load/save `draws.csv` as strings |
| `glo.py` | one API call → `Draw` or `None` |
| `scrape.py` | scan a date range, write raw JSON, append new draws |
| `randomness.py` | statistical tests → list of `TestResult` |
| `features.py` | lag features for ML models |
| `models/` | `Model` interface + 6 models |
| `backtest.py` | walk-forward evaluation → metrics per model |
| `live.py` | write the next forecast; score past forecasts |
| `export.py` | write `site/data/*.json` |
| `pipeline.py` | CLI: `backfill`, `update` |

### Randomness tests (alpha = 0.05, Bonferroni noted on site)

- Chi-square uniformity: last-2 (100 bins); first prize each position (10 bins × 6).
- Runs test (above/below median) on last-2 as integers.
- Ljung-Box, lags 1–10, on last-2 as integers.
- Chi-square independence of adjacent digit pairs in the first prize (5 tests).

### Models

All share one interface: `fit(history: list[int])`, `predict_proba() -> 100 floats summing to 1`.

- Baselines: `uniform`, `hot` (frequency, Laplace +1), `cold` (draws since last seen).
- ML: `logistic` (multinomial logistic regression), `gbm`
  (HistGradientBoosting), `mlp` (small neural net). Features: one-hot of the
  tens and units digits of the last L draws (20 × L features), L ∈ {5, 10, 20}.
- LSTM dropped (user agreed): PyTorch adds a large CI install; `mlp` covers the neural-net case.
- Classes never seen in training get probability 0 from sklearn; outputs are
  expanded to 100 classes and blended `0.95 * p + 0.05 / 100` so log-loss stays finite.

### Time split (no peeking)

| Period | Draws | Use |
|---|---|---|
| Validation | before 2010-01-01 (~440) | pick L for each ML model |
| Test | 2010-01-01 → today (~400) | one final backtest with the chosen L |
| Live | future draws | forecast log |

- Selection: for each ML model and each L, walk-forward over the validation
  period only; pick the L with the lowest mean log-loss (tie → smaller L).
  All 9 validation scores are published, not just the winner.
- Selection is saved to `data/selection.json` and reused on later runs (the
  validation period never changes). Baselines have no settings.
- The test period result is the headline number. L is never re-picked using test or live data.

### Backtest

- Walk-forward: first 120 draws train only; for each later draw t, fit on
  draws before t, predict t. Baselines refit every draw; ML refit every 6 draws.
- In the test period, models train on all draws before t (including the validation period).
- Metrics: top-1 hit rate (chance 0.01), top-10 hit rate (chance 0.10), mean
  log-loss (chance ln 100 ≈ 4.605), and a one-sided binomial p-value for top-10 hits vs 0.10.

### Live forecast log

- After each new draw, every model writes its top-10 for the NEXT draw to
  `data/predictions/after-YYYY-MM-DD.json` (date = last known draw). Never overwritten.
- When the next draw arrives, each forecast is scored once into
  `data/scores.csv` (`after,draw_date,model,actual,top1_hit,top10_hit`).
- The git commit timestamp proves the forecast came before the draw.

## Site (GitHub Pages, static)

Single `site/index.html`, English copy, Chart.js from cdnjs, reads
`site/data/*.json`. Sections: headline verdict, randomness, backtest,
live leaderboard, methodology. Works at phone width, light and dark mode.

## Automation (GitHub Actions)

- Daily at 09:30 UTC (16:30 Bangkok, after results are out) plus manual trigger.
- Runs `python -m lotto.pipeline update`. If no new draw: no commit, success exit.
- If new draw: commit `data/` and `site/data/`, then deploy `site/` to Pages.
- API failure (non-200, bad JSON, `status:false`) fails the job; nothing is committed.

## Error handling

- Malformed draw data (wrong length, non-digits) raises `ValueError`; the run fails.
- Running `update` twice for the same draw changes nothing.

## Testing

pytest. HTTP is injected (no network in tests). Fixtures are real recorded
API responses. A leakage test proves no model sees draw t when predicting t.

## Runs without Claude

After setup, everything runs on GitHub Actions (free for public repos). No
Claude subscription is needed. Human action is needed only if the GLO API
changes (the job fails and GitHub emails the owner). The README says this.

## Deliverables

GitHub repo (public), Pages site, `notebooks/analysis.ipynb`, README with the
result and a link to the site. Project path: `D:/code/PJ/Data/ThaiLottery`.
