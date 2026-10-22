# Can machine learning predict the Thai lottery?

**Short answer: no.** On 400 test draws (2010 → 2026-10-16), the best model was a small neural net. Its top-10 contained the winning last-2 number 11.8% of the time, against 10% for random picks (p = 0.14, not significant). No model beat pure chance on log-loss (uniform 4.605; every model was worse).

| Model | Top-10 hit rate | Log-loss | p (top-10 > 10%) |
|---|---|---|---|
| Uniform (chance) | 11.0% | **4.605** | 0.27 |
| Hot numbers | 11.0% | 4.691 | 0.27 |
| Cold numbers | 10.5% | 5.112 | 0.39 |
| Logistic regression (L=5) | 11.0% | 4.740 | 0.27 |
| Gradient boosting (L=20) | 8.0% | 5.175 | 0.93 |
| Neural net / MLP (L=20) | 11.8% | 5.982 | 0.14 |

**One finding worth a closer look.** 13 of the 14 randomness tests pass. The exception is the last digit of the first prize: across 1995–2026 the digit 9 came up only 48 times in 760 draws, where about 76 would be expected (p = 0.002, which passes even the strict Bonferroni threshold of 0.0036). The skew sits in the 1995–2009 data (p = 0.018) and is not significant in the official 2010+ API data (p = 0.13). That points to either an old draw-machine quirk or a transcription problem in the historical source, not to a pattern anyone could use. It also says nothing about the last-2 prize, which is drawn separately.

This project tests that claim honestly, using 35 years of Thai Government Lottery draws, a strict time split, and a **live forecast log**. The log commits each model's forecast to git *before* the draw, so nobody can quietly edit it afterwards.

🔗 **Live results:** https://icenatthakorn001.github.io/thai-lottery-ml/

## What it does

```
GLO API (2010→) ─┐
                 ├─► draws.csv ─► randomness tests ─────────────┐
myhora (1991→) ──┘   (checked       lag selection (validation) ─┼─► site/data/*.json ─► GitHub Pages
                     where both)    backtest (test period) ─────┤
                                    live forecast + scoring ────┘
```

1. **Data.** Results from 1991 to today. The official GLO API covers 2010 onward. Older draws come from myhora.com, checked draw by draw against GLO wherever both sources have the same draw. Before 1995 the first prize had 7 digits, so first-prize tests use 1995 onward.
2. **Randomness tests (14).** Chi-square uniformity (last-2 and each first-prize digit), runs test, Ljung-Box autocorrelation, and independence of neighbouring digits.
3. **Models (6).** Uniform (pure chance), hot numbers, cold numbers, logistic regression, gradient boosting and a small neural net (MLP). Each one outputs a probability for all 100 last-2 numbers.
4. **Honest evaluation.**

   | Period | Used for |
   |---|---|
   | 1991–2009 (validation) | choosing how many past draws (L = 5, 10 or 20) each ML model looks at |
   | 2010–today (test) | one final walk-forward backtest; this is the headline number |
   | future draws (live) | the forecast log |

   The time split stops the result from being a lucky pick out of many tries. Walk-forward means every prediction uses only earlier draws, and an automated test checks that.
5. **Live forecast log.** After every draw, each model writes its top-10 for the next draw to `data/predictions/after-<date>.json`. Those files are never overwritten. When the draw happens, the forecast is scored into `data/scores.csv`. The git commit time is the proof.

## Runs without Claude

Once this repo is on GitHub, it runs by itself on **GitHub Actions**, which is free for public repositories. No AI subscription is needed.

* Every day at 16:30 Bangkok time, `.github/workflows/update.yml` checks for a new draw. If there is one, it scores the last forecast, makes the next one, re-runs the analysis, commits, and redeploys the site. With no new draw, it does nothing.
* Someone only needs to step in if the GLO API changes. The job then fails and GitHub emails the repo owner. GitHub also pauses scheduled workflows after 60 days with no repo activity. The bot's own commits after each draw normally keep it active, and re-enabling is one click.

## Run it yourself

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use bin/activate on macOS/Linux
pip install -e ".[dev]"
pytest -q                                           # ~2 minutes
python -m lotto.pipeline backfill                   # first time only: ~1–2 h of polite API calls
python -m lotto.pipeline update                     # what the daily job runs
python -m http.server -d site 8000                  # view the site at http://localhost:8000
```

The analysis notebook is at `notebooks/analysis.ipynb`.

## Project layout

| Path | What |
|---|---|
| `src/lotto/glo.py`, `scrape.py` | GLO API client; scans every calendar day, because draw dates move around |
| `src/lotto/myhora.py` | one-time history import plus cross-check |
| `src/lotto/randomness.py` | statistical tests |
| `src/lotto/features.py`, `models/` | lag features and the 6 models |
| `src/lotto/backtest.py` | lag selection on validation and walk-forward backtest |
| `src/lotto/live.py` | forecast log and scoring |
| `src/lotto/export.py`, `pipeline.py` | JSON for the site and the CLI |
| `site/` | static results page (Chart.js) |
| `data/` | draws, raw API responses, forecasts, scores |

## Data sources

* Government Lottery Office public results API: `https://www.glo.or.th/api/checking/getLotteryResult`
* myhora.com lottery statistics, used only for 1991–2009 and verified against GLO where they overlap

## Disclaimer

This project exists to test whether the lottery is predictable. Do not use it to buy tickets.
