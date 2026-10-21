# Thai Lottery ML Test — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a pipeline + static site that tests whether ML can predict the Thai lottery last-2 digits better than chance, with a self-updating live forecast log.

**Architecture:** Python package `lotto` with one module per stage (scrape → randomness → select → backtest → live → export), driven by a CLI. History 1991–2009 comes from a one-time myhora.com import cross-checked against the GLO API. GitHub Actions runs `update` daily and deploys `site/` to GitHub Pages. The site is static HTML + Chart.js reading JSON.

**Tech Stack:** Python 3.12 (CI) / 3.13 (local), requests, numpy, pandas, scipy, statsmodels, scikit-learn, pytest, Chart.js 4.4.1 (cdnjs), GitHub Actions + Pages.

**Spec:** `docs/superpowers/specs/2026-10-22-thai-lottery-design.md`

## Global Constraints

- Project root: `D:/code/PJ/Data/ThaiLottery`; package at `src/lotto/`, installed with `pip install -e .[dev]`.
- `requires-python = ">=3.11"`.
- Lottery numbers are ALWAYS strings in storage and I/O (`"011781"`, `"07"`); convert to int only inside models/tests.
- API: `POST https://www.glo.or.th/api/checking/getLotteryResult`, JSON body `{"date":"DD","month":"MM","year":"YYYY"}`; non-draw day = `"response": null`.
- 0.5 s sleep between API requests.
- GLO data starts 2010-01-01; myhora covers 1991-09-16 → today (import once, never in CI).
- Time split: validation = draws before `SPLIT_DATE = "2010-01-01"`; test = from `SPLIT_DATE`. Lags `LAG_CHOICES = (5, 10, 20)`, chosen per ML model by lowest validation log-loss (tie → smaller).
- Alpha = 0.05. Chance values: top-1 0.01, top-10 0.10, log-loss `math.log(100)`.
- Backtest: first 120 draws are never scored (`start >= 120`); ML refit every 6 draws; baselines every draw.
- Probability blend: `0.95 * p + 0.05 / 100`.
- Site copy in English. No network calls in tests.
- Model names (exact): `uniform`, `hot`, `cold`, `logistic`, `gbm`, `mlp`.

## Review Focus

1. **Irregular draw dates** (Jan 17, May 2, Dec 30, skipped May 2020) — scraper must find them by scanning every day. Test in Task 2.
2. **Leading zeros** (`"011781"`, `"07"`) — must survive CSV round-trip and JSON export. Test in Task 1.
3. **Day with no new draw or API down** — `update` returns "no new draw" without writing files; API errors raise and nothing is written. Tests in Task 2 and Task 9.
4. **Running `update` twice for the same draw** — no duplicate score rows, existing prediction files never overwritten. Test in Task 8.
6. **myhora page returns the Cloudflare "Just a moment..." page or 7-digit first prizes** — import retries, then fails; 7-digit rows are kept but excluded from first-prize tests. Tests in Task 3 and Task 4.
5. **A class never seen in training** — ML models still return 100 finite probabilities summing to 1. Test in Task 6.

---

### Task 1: Scaffold + draws I/O

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/lotto/__init__.py`, `src/lotto/io.py`
- Test: `tests/test_io.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Draw: draw_date: str; first_prize: str; last2: str` in `lotto/io.py`, with `__post_init__` raising `ValueError` unless `draw_date` matches `YYYY-MM-DD`, `first_prize` is 6 or 7 digits (7 = pre-1995 format), `last2` is 2 digits.
  - `load_draws(path: Path) -> list[Draw]` (sorted by date; missing file → `[]`)
  - `save_draws(path: Path, draws: list[Draw]) -> None` (sorted, de-duplicated by `draw_date`)
  - `last2_ints(draws: list[Draw]) -> list[int]`
  - `DATA_DIR = Path("data")`, `DRAWS_CSV = DATA_DIR / "draws.csv"`

- [ ] **Step 1:** Write `pyproject.toml` (setuptools, src layout, deps: `requests numpy pandas scipy statsmodels scikit-learn`; extra `dev`: `pytest jupyter matplotlib pyyaml`). `.gitignore`: `__pycache__/ .venv/ *.egg-info .ipynb_checkpoints/`. Create venv and `pip install -e .[dev]`.

- [ ] **Step 2: Write failing tests**

```python
def test_roundtrip_keeps_leading_zeros(tmp_path):
    p = tmp_path / "draws.csv"
    save_draws(p, [Draw("2026-10-16", "011781", "07")])
    assert load_draws(p) == [Draw("2026-10-16", "011781", "07")]

def test_save_sorts_and_dedupes(tmp_path):
    p = tmp_path / "d.csv"
    a, b = Draw("2020-07-01", "347258", "83"), Draw("2010-06-16", "500104", "73")
    save_draws(p, [a, b, a])
    assert load_draws(p) == [b, a]

def test_missing_file_is_empty(tmp_path):
    assert load_draws(tmp_path / "nope.csv") == []

def test_seven_digit_first_prize_allowed():
    assert Draw("1994-12-30", "6284069", "90").first_prize == "6284069"

@pytest.mark.parametrize("args", [("2026-10-16", "11781", "07"), ("2026-10-16", "01178100", "07"), ("2026-10-16", "011781", "7"),
                                  ("16/10/2026", "011781", "07"), ("2026-10-16", "01178a", "07")])
def test_draw_rejects_bad_values(args):
    with pytest.raises(ValueError):
        Draw(*args)

def test_last2_ints():
    assert last2_ints([Draw("2026-10-16", "011781", "07")]) == [7]
```

- [ ] **Step 3:** Run `pytest tests/test_io.py -v` → FAIL (import error).
- [ ] **Step 4:** Implement `lotto/io.py` with `csv` module (not pandas) so values stay strings.
- [ ] **Step 5:** Run `pytest tests/test_io.py -v` → PASS.
- [ ] **Step 6:** Commit `feat: project scaffold and draws CSV I/O`.

---

### Task 2: GLO client + scraper

**Files:**
- Create: `src/lotto/glo.py`, `src/lotto/scrape.py`
- Create fixtures: `tests/fixtures/glo_2026-10-16.json`, `tests/fixtures/glo_null.json`
- Test: `tests/test_glo.py`, `tests/test_scrape.py`

**Interfaces:**
- Consumes: `Draw`, `load_draws`, `save_draws`, `DATA_DIR` from Task 1.
- Produces:
  - `class GloError(Exception)`
  - `Poster = Callable[[str, dict], tuple[int, str]]` — (url, json_body) → (status_code, text)
  - `requests_poster(url: str, body: dict) -> tuple[int, str]` (timeout 30 s)
  - `fetch_draw(day: date, post: Poster = requests_poster) -> tuple[Draw, dict] | None` — returns the Draw and the raw `result` dict; `None` when `response` is null.
  - `scrape_range(start: date, end: date, raw_dir: Path, post: Poster = requests_poster, sleep: Callable[[float], None] = time.sleep) -> list[Draw]` — inclusive range, writes `raw_dir/YYYY-MM-DD.json` per draw, writes `raw_dir/_scanned_until.txt` after each day, returns new draws.
  - `scrape_new(draws_csv: Path, raw_dir: Path, today: date, post=..., sleep=...) -> list[Draw]` — start = day after max(last draw date, `_scanned_until`), or 2010-01-01 if none; appends to CSV; returns new draws.

- [ ] **Step 1:** Record fixtures with curl (real responses):
  `curl -s -X POST https://www.glo.or.th/api/checking/getLotteryResult -H "Content-Type: application/json" -d '{"date":"16","month":"10","year":"2026"}' > tests/fixtures/glo_2026-10-16.json` and the same with `"date":"15"` → `glo_null.json`.

- [ ] **Step 2: Write failing tests**

```python
def fake_post(responses):  # responses: dict["YYYY-MM-DD", (status, text)]
    calls = []
    def post(url, body):
        key = f'{body["year"]}-{body["month"]}-{body["date"]}'
        calls.append(key)
        return responses.get(key, (200, NULL_TEXT))
    post.calls = calls
    return post

def test_fetch_draw_parses_result():
    draw, raw = fetch_draw(date(2026, 10, 16), fake_post({"2026-10-16": (200, DRAW_TEXT)}))
    assert draw == Draw("2026-10-16", "011781", "48")
    assert raw["date"] == "2026-10-16"

def test_fetch_draw_none_on_non_draw_day():
    assert fetch_draw(date(2026, 10, 15), fake_post({})) is None

def test_body_is_zero_padded():
    post = fake_post({}); fetch_draw(date(2026, 1, 2), post)
    assert post.calls == ["2026-01-02"]

@pytest.mark.parametrize("resp", [(500, "x"), (200, "<html>"), (200, '{"status": false, "response": null}')])
def test_fetch_draw_raises_on_api_failure(resp):
    with pytest.raises(GloError):
        fetch_draw(date(2026, 10, 16), lambda u, b: resp)

def test_scrape_range_finds_irregular_dates(tmp_path):
    # draws on Jan 17 and Dec 30 only — no 1st/16th assumption
    texts = {"2007-01-17": (200, draw_text("2007-01-17", "123456", "56")),
             "2007-12-30": (200, draw_text("2007-12-30", "654321", "21"))}
    new = scrape_range(date(2007, 1, 1), date(2007, 12, 31), tmp_path, fake_post(texts), sleep=lambda s: None)
    assert [d.draw_date for d in new] == ["2007-01-17", "2007-12-30"]
    assert (tmp_path / "2007-01-17.json").exists()
    assert (tmp_path / "_scanned_until.txt").read_text().strip() == "2007-12-31"

def test_scrape_new_resumes_and_noop_when_nothing_new(tmp_path):
    csv, raw = tmp_path / "draws.csv", tmp_path / "raw"; raw.mkdir()
    save_draws(csv, [Draw("2026-10-16", "011781", "48")])
    post = fake_post({})
    assert scrape_new(csv, raw, date(2026, 10, 20), post, sleep=lambda s: None) == []
    assert post.calls == ["2026-10-17", "2026-10-18", "2026-10-19", "2026-10-20"]
    assert load_draws(csv) == [Draw("2026-10-16", "011781", "48")]

def test_scrape_new_writes_nothing_when_api_fails(tmp_path):
    csv, raw = tmp_path / "draws.csv", tmp_path / "raw"; raw.mkdir()
    save_draws(csv, [Draw("2026-10-16", "011781", "48")])
    with pytest.raises(GloError):
        scrape_new(csv, raw, date(2026, 10, 18), lambda u, b: (503, ""), sleep=lambda s: None)
    assert load_draws(csv) == [Draw("2026-10-16", "011781", "48")]
```

`draw_text(date, first, last2)` is a test helper that loads `glo_2026-10-16.json` and replaces `date`, `first.number[0].value`, `last2.number[0].value`. `DRAW_TEXT`/`NULL_TEXT` are the fixture file contents.

- [ ] **Step 3:** Run `pytest tests/test_glo.py tests/test_scrape.py -v` → FAIL.
- [ ] **Step 4:** Implement. `scrape_range` collects draws in memory and `scrape_new` calls `save_draws` only after the whole range succeeds so a mid-range failure leaves the CSV untouched. `_scanned_until.txt` and raw files may advance before the failure; draws in those raw files are recovered by `rebuild_from_raw` (Task 3), which `backfill` and `update` merge into the CSV.
- [ ] **Step 5:** Run tests → PASS.
- [ ] **Step 6:** Commit `feat: GLO API client and day-scanning scraper`.

---

### Task 3: Backfill — GLO 2010+ and myhora 1991–2009

**Files:**
- Create: `src/lotto/myhora.py`, `src/lotto/pipeline.py` (only `backfill` subcommand for now)
- Modify: `src/lotto/scrape.py` — add `rebuild_from_raw(raw_dir: Path) -> list[Draw]`
- Create fixture: `tests/fixtures/myhora_sample.html` (trimmed real page: the 16 Oct 2026 row, the 16 Jan 1995 row, the 30 Dec 1994 7-digit row), `tests/fixtures/cloudflare.html` (the "Just a moment..." page)
- Test: `tests/test_scrape.py` (add one), `tests/test_myhora.py`
- Data: `data/draws.csv`, `data/raw/*.json`, `data/raw/myhora_vx35.html`

**Interfaces:**
- Produces:
  - `MYHORA_URL = "https://myhora.com/lottery/stats.aspx?mx=09&vx=35"`
  - `class MyhoraError(Exception)`
  - `parse_myhora(html: str) -> list[Draw]` — strip tags, collapse whitespace, match rows with regex `(\d{1,2}) (\S+) \S+ (25\d\d) \d\d (\d{6,7}) \d\d \d{3} (\d\d) `; Thai month name → month number via a 12-entry dict; BE year − 543 = CE year; raises `MyhoraError` if the page contains `Just a moment` or yields 0 rows.
  - `fetch_myhora(get: Callable[[str], tuple[int, str]] = requests_get, tries: int = 5, sleep=time.sleep) -> str` — browser User-Agent header; retries on non-200 or Cloudflare page with 3 s sleep; raises `MyhoraError` after `tries`.
  - `merge_sources(glo: list[Draw], myhora: list[Draw]) -> list[Draw]` — raises `ValueError` naming the first date where both have a draw and values differ; returns myhora draws dated before the first GLO draw + all GLO draws.
  - `python -m lotto.pipeline backfill` → GLO `scrape_new` + `rebuild_from_raw`, then `fetch_myhora` (saved to `data/raw/myhora_vx35.html`; reuses the saved file if present), `merge_sources`, `save_draws`; prints `N draws, first YYYY-MM-DD, last YYYY-MM-DD`.

- [ ] **Step 1:** Save fixtures: download the page once with `curl -A "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36"` (retry if you get the Cloudflare page — save that one as `cloudflare.html`), then trim to the three rows above inside their original table markup.

- [ ] **Step 2: Failing tests**

```python
def test_parse_myhora_rows():
    draws = parse_myhora(SAMPLE)
    assert Draw("2026-10-16", "011781", "48") in draws
    assert Draw("1995-01-16", "922388", "40") in draws
    assert Draw("1994-12-30", "6284069", "90") in draws

def test_parse_myhora_rejects_cloudflare():
    with pytest.raises(MyhoraError):
        parse_myhora(CLOUDFLARE)

def test_fetch_myhora_retries_then_succeeds():
    pages = iter([(200, CLOUDFLARE), (503, ""), (200, SAMPLE)])
    assert fetch_myhora(lambda url: next(pages), sleep=lambda s: None) == SAMPLE

def test_fetch_myhora_gives_up():
    with pytest.raises(MyhoraError):
        fetch_myhora(lambda url: (200, CLOUDFLARE), tries=3, sleep=lambda s: None)

def test_merge_prefers_glo_and_keeps_old_history():
    old, both = Draw("1995-01-16", "922388", "40"), Draw("2010-06-16", "500104", "73")
    assert merge_sources([both], [old, both]) == [old, both]

def test_merge_fails_on_mismatch():
    with pytest.raises(ValueError, match="2010-06-16"):
        merge_sources([Draw("2010-06-16", "500104", "73")], [Draw("2010-06-16", "500104", "74")])
```

Plus `test_rebuild_from_raw_reads_all_draw_files` in `tests/test_scrape.py`: two raw JSON files (from `draw_text`) and `_scanned_until.txt` in a tmp dir → both Draws, sorted.

- [ ] **Step 3:** Run `pytest tests/test_myhora.py tests/test_scrape.py -v` → FAIL. **Step 4:** Implement. **Step 5:** Run → PASS.
- [ ] **Step 6:** Run backfill: `python -m lotto.pipeline backfill` (GLO part ≈ 6,100 requests, ~1 h; run in background; resumes if restarted).
- [ ] **Step 7: Verify data:**
  `python -c "from lotto.io import *; d=load_draws(DRAWS_CSV); print(len(d), d[0].draw_date, d[-1].draw_date, sum(len(x.first_prize)==6 for x in d))"`
  Expected: about 840 draws, first `1991-09-16`, last = latest draw, about 760 six-digit. Spot-check: `1994-12-30 → 6284069/90`, `2010-06-16 → 500104/73`, `2026-10-16 → 011781/48`. Merge raised no mismatch.
- [ ] **Step 8:** Commit `data: backfill draws 1991–present` (include `data/raw/`).

---

### Task 4: Randomness tests

**Files:**
- Create: `src/lotto/randomness.py`
- Test: `tests/test_randomness.py`

**Interfaces:**
- Consumes: `Draw`, `last2_ints`.
- Produces:
  - `@dataclass class TestResult: name: str; target: str; statistic: float; p_value: float; passed: bool` (`passed = p_value >= 0.05`, meaning "consistent with random")
  - `chi2_uniform(values: list[int], bins: int, target: str) -> TestResult` (`scipy.stats.chisquare` on counts of 0..bins-1)
  - `runs_test(values: list[int], target: str) -> TestResult` (Wald–Wolfowitz above/below median, drop values equal to median, normal approximation)
  - `ljung_box(values: list[int], target: str, lags: int = 10) -> TestResult` (statsmodels `acorr_ljungbox`, report lag-10 row)
  - `pair_independence(a: list[int], b: list[int], target: str) -> TestResult` (`scipy.stats.chi2_contingency` on a 10×10 table)
  - `run_all(draws: list[Draw]) -> list[TestResult]` — last-2 tests use all draws; first-prize tests use only draws with a 6-digit `first_prize`. Exactly 14 results in this order: chi2 last2; chi2 first prize positions 1–6 (target `"first_prize_d1"`…`"d6"`); runs last2; ljung-box last2; pair independence d1–d2 … d5–d6.

- [ ] **Step 1: Failing tests**

```python
rng = np.random.default_rng(0)

def test_uniform_data_passes_chi2():
    assert chi2_uniform(list(rng.integers(0, 100, 5000)), 100, "x").passed

def test_skewed_data_fails_chi2():
    assert not chi2_uniform([7] * 300 + list(range(100)), 100, "x").passed

def test_runs_detects_alternation():
    assert not runs_test([10, 90] * 100, "x").passed

def test_ljung_box_detects_trend():
    assert not ljung_box([i % 100 for i in range(400)], "x").passed

def test_pair_independence_detects_copy():
    a = list(rng.integers(0, 10, 2000))
    assert not pair_independence(a, a, "x").passed

def test_run_all_shape():
    draws = [Draw(f"2010-01-{i % 28 + 1:02d}", f"{rng.integers(0, 10**6):06d}", f"{rng.integers(0, 100):02d}") for i in range(400)]
    res = run_all(draws + [Draw("1994-12-30", "6284069", "90")])  # 7-digit row must not crash
    assert len(res) == 14 and res[0].target == "last2" and res[6].target == "first_prize_d6"
```

- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `feat: randomness tests`.

---

### Task 5: Model interface + baselines

**Files:**
- Create: `src/lotto/models/__init__.py`, `src/lotto/models/base.py`, `src/lotto/models/baselines.py`
- Test: `tests/test_baselines.py`

**Interfaces:**
- Produces:
  - `class Model(ABC)`: `name: str`; `fit(self, history: list[int]) -> None`; `set_history(self, history: list[int]) -> None` (concrete: stores `self._history`; `fit` must also store it); `predict_proba(self) -> np.ndarray` (shape `(100,)`, sums to 1, all finite, predicts the draw right after the stored history); `top_k(self, k: int) -> list[int]` (concrete: indices of the k largest probs, ties broken by lower number).
  - `blend(p: np.ndarray) -> np.ndarray` in `base.py`: `0.95 * p + 0.05 / 100`, then renormalise.
  - `UniformModel` (`"uniform"`), `HotModel` (`"hot"`: counts+1 normalised), `ColdModel` (`"cold"`: score = draws since last seen, never-seen = len(history)+1, normalised).
  - `MODEL_NAMES = ("uniform", "hot", "cold", "logistic", "gbm", "mlp")`, `ML_NAMES = ("logistic", "gbm", "mlp")`, `make_model(name: str, lags: int = 5) -> Model` in `models/__init__.py` (baselines ignore `lags`; Task 6 adds the ML names; unknown name → `KeyError`).

- [ ] **Step 1: Failing tests**

```python
@pytest.mark.parametrize("name", ["uniform", "hot", "cold"])
def test_proba_valid(name):
    m = make_model(name); m.fit([1, 2, 3, 3])
    p = m.predict_proba()
    assert p.shape == (100,) and np.isclose(p.sum(), 1) and np.isfinite(p).all()

def test_hot_ranks_most_frequent_first():
    m = HotModel(); m.fit([5, 5, 5, 9, 9, 1]); assert m.top_k(3) == [5, 9, 1]

def test_cold_ranks_never_seen_first_then_oldest():
    m = ColdModel(); m.fit(list(range(100)) + [0])  # 1 is now the oldest
    assert m.top_k(1) == [1]

def test_uniform_topk_tiebreak():
    m = UniformModel(); m.fit([]); assert m.top_k(3) == [0, 1, 2]
```

- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement (`top_k` via `np.lexsort((np.arange(100), -p))[:k]`). **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `feat: model interface and baseline models`.

---

### Task 6: Features + ML models

**Files:**
- Create: `src/lotto/features.py`, `src/lotto/models/ml.py`
- Modify: `src/lotto/models/__init__.py` (register `logistic`, `gbm`, `mlp`)
- Test: `tests/test_ml.py`

**Interfaces:**
- Consumes: `Model`, `blend` from Task 5.
- Produces:
  - `encode(window: list[int]) -> np.ndarray` (len `20 * len(window)`: for each value, one-hot tens digit (10) + one-hot units digit (10)); `make_xy(history: list[int], lags: int) -> tuple[np.ndarray, np.ndarray]` (rows for t = lags..len-1: X = encode(history[t-lags:t]), y = history[t]).
  - `class SklearnModel(Model)`: `__init__(self, name: str, factory: Callable[[], ClassifierMixin], lags: int)`; `fit` builds X,y and fits a fresh estimator stored as `self.estimator` (if fewer than 2 distinct classes or fewer than `lags + 1` draws, fall back to uniform); `predict_proba` encodes the last `lags` of history, expands `estimator.classes_` probs into 100 slots, returns `blend(...)`.
  - Factories: `logistic` → `LogisticRegression(max_iter=1000, C=0.1)`; `gbm` → `HistGradientBoostingClassifier(max_iter=50, max_depth=3, random_state=0)`; `mlp` → `MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=500, random_state=0)`.

- [ ] **Step 1: Failing tests**

```python
def test_encode_shape_and_bits():
    v = encode([12, 34, 56, 78, 90]); assert v.shape == (100,) and v.sum() == 10

def test_make_xy_alignment():
    X, y = make_xy(list(range(10)), lags=5)
    assert X.shape == (5, 100) and list(y) == [5, 6, 7, 8, 9]

@pytest.mark.parametrize("lags", [5, 10, 20])
def test_model_respects_lags(lags):
    m = make_model("logistic", lags=lags); m.fit(list(range(100)) * 2)
    assert m.estimator.n_features_in_ == 20 * lags

@pytest.mark.parametrize("name", ["logistic", "gbm", "mlp"])
def test_unseen_classes_still_get_finite_probs(name):
    hist = [3, 7, 11, 3, 7, 11] * 10        # only 3 classes ever seen
    m = make_model(name); m.fit(hist); p = m.predict_proba()
    assert p.shape == (100,) and np.isclose(p.sum(), 1) and (p > 0).all()

@pytest.mark.parametrize("name", ["logistic", "gbm", "mlp"])
def test_learns_obvious_pattern(name):
    hist = [i % 7 * 10 for i in range(300)]  # deterministic cycle
    m = make_model(name); m.fit(hist)
    assert m.top_k(1) == [300 % 7 * 10]
```

- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `feat: lag features and ML models`.

---

### Task 7: Walk-forward backtest

**Files:**
- Create: `src/lotto/backtest.py`
- Test: `tests/test_backtest.py`

**Interfaces:**
- Consumes: `make_model`, `MODEL_NAMES`, `ML_NAMES`, `Model`, `Draw`, `last2_ints`.
- Produces:
  - `SPLIT_DATE = "2010-01-01"`, `LAG_CHOICES = (5, 10, 20)`
  - `@dataclass class BacktestResult: model: str; n: int; top1_rate: float; top10_rate: float; log_loss: float; p_value_top10: float; cumulative_top10: list[int]`
  - `backtest(model_factory: Callable[[], Model], history: list[int], start: int = 120, refit_every: int = 1) -> BacktestResult` — for t in `range(start, len(history))`: call `model.fit(history[:t])` when `(t - min_train) % refit_every == 0`, otherwise `model.set_history(history[:t])`; then score `predict_proba()` against `history[t]`. `p_value_top10 = scipy.stats.binomtest(hits, n, 0.10, alternative="greater").pvalue`.
  - `split_index(draws: list[Draw]) -> int` — index of the first draw with `draw_date >= SPLIT_DATE` (len(draws) if none).
  - `select_lags(draws: list[Draw]) -> dict` — uses ONLY `draws[:split_index]`; for each ML name and each L in `LAG_CHOICES`, `backtest(..., start=120, refit_every=6)` on validation last-2 values; returns `{"split_date": SPLIT_DATE, "chosen": {"logistic": L, ...}, "scores": [{"model", "lags", "log_loss", "top10_rate"}]}` (9 rows). Lowest log-loss wins, tie → smaller L. If validation has fewer than 150 draws, choose 5 for all and return empty `scores`.
  - `run_backtests(draws: list[Draw], chosen: dict[str, int]) -> list[BacktestResult]` — all 6 models on the test period: `start = max(120, split_index(draws))`, history = all last-2 values; ML use `chosen[name]` and `refit_every=6`, baselines 1.

- [ ] **Step 1: Failing tests**

```python
class Spy(Model):
    name = "spy"
    def __init__(self): self.seen = []
    def fit(self, history): self.history = list(history)
    def set_history(self, history): self.history = list(history)
    def predict_proba(self):
        self.seen.append(len(self.history)); return np.full(100, 0.01)

def test_no_leakage_model_never_sees_target():
    spy = Spy(); backtest(lambda: spy, list(range(100)) * 2, start=120, refit_every=6)
    assert spy.seen == list(range(120, 200))

def test_uniform_matches_chance():
    r = backtest(lambda: make_model("uniform"), list(np.random.default_rng(1).integers(0, 100, 2000)))
    assert abs(r.top10_rate - 0.10) < 0.03 and abs(r.log_loss - math.log(100)) < 1e-6

def test_cumulative_length():
    r = backtest(lambda: make_model("hot"), [1] * 130); assert r.n == 10 and r.cumulative_top10[-1] == 10

# tests/conftest.py
def synth(n_before, n_after, seed=0):
    """n_before draws dated from 1991-01-01 and n_after from 2010-01-01, one every 15 days."""
    rng = np.random.default_rng(seed)
    days = [date(1991, 1, 1) + timedelta(15 * i) for i in range(n_before)] +            [date(2010, 1, 1) + timedelta(15 * i) for i in range(n_after)]
    return [Draw(d.isoformat(), f"{rng.integers(0, 10**6):06d}", f"{rng.integers(0, 100):02d}") for d in days]

def test_select_lags_never_reads_test_period(monkeypatch):
    seen = []
    real = backtest_mod.backtest
    monkeypatch.setattr(backtest_mod, "backtest", lambda f, h, **k: seen.append(len(h)) or real(f, h, **k))
    draws = synth(200, 50)
    sel = select_lags(draws)
    assert set(seen) == {200} and set(sel["chosen"]) == {"logistic", "gbm", "mlp"} and len(sel["scores"]) == 9
    assert all(v in (5, 10, 20) for v in sel["chosen"].values())

def test_run_backtests_scores_test_period_only():
    res = run_backtests(synth(200, 50), {"logistic": 5, "gbm": 5, "mlp": 5})
    assert [r.model for r in res] == list(MODEL_NAMES) and all(r.n == 50 for r in res)
```

- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run full suite `pytest -v` → PASS.
- [ ] **Step 5:** Commit `feat: lag selection on validation and walk-forward backtest`.

---

### Task 8: Live forecast log

**Files:**
- Create: `src/lotto/live.py`
- Test: `tests/test_live.py`

**Interfaces:**
- Consumes: `Draw`, `make_model`, `MODEL_NAMES`.
- Produces:
  - `PRED_DIR = DATA_DIR / "predictions"`, `SCORES_CSV = DATA_DIR / "scores.csv"`
  - `write_forecast(draws: list[Draw], pred_dir: Path, made_at: str, chosen: dict[str, int]) -> Path | None` — fits each model on all last-2 values (ML with `chosen[name]` lags) and writes `after-<last draw_date>.json`: `{"after": "...", "made_at": "...", "models": {"<name>": {"lags": L or null, "top10": ["07", "48", ...]}}}` (2-char strings). Returns `None` and writes nothing if the file exists.
  - `score_forecasts(draws: list[Draw], pred_dir: Path, scores_csv: Path) -> int` — for each forecast file whose `after` date has a later draw, score against the FIRST draw after it; skip (after, model) pairs already in the CSV; returns number of rows added. Columns: `after,draw_date,model,actual,top1_hit,top10_hit` (hits as `0`/`1`).

- [ ] **Step 1: Failing tests**

```python
D = [Draw("2026-10-01", "111111", "11"), Draw("2026-10-16", "011781", "48")]
CH = {"logistic": 5, "gbm": 5, "mlp": 5}

def test_write_forecast_never_overwrites(tmp_path):
    p = write_forecast(D, tmp_path, "2026-10-16T09:30:00Z", CH)
    first = p.read_text()
    assert write_forecast(D, tmp_path, "2026-10-17T00:00:00Z", CH) is None
    assert p.read_text() == first and p.name == "after-2026-10-16.json"

def test_top10_are_two_char_strings(tmp_path):
    data = json.loads(write_forecast(D, tmp_path, "t", CH).read_text())
    tops = data["models"]["uniform"]["top10"]
    assert tops[:3] == ["00", "01", "02"] and len(data["models"]) == 6

def test_score_is_idempotent(tmp_path):
    write_forecast(D[:1], tmp_path, "t", CH)             # after-2026-10-01
    scores = tmp_path / "scores.csv"
    assert score_forecasts(D, tmp_path, scores) == 6
    assert score_forecasts(D, tmp_path, scores) == 0
    rows = list(csv.DictReader(scores.open(encoding="utf-8")))
    assert {r["draw_date"] for r in rows} == {"2026-10-16"} and {r["actual"] for r in rows} == {"48"}

def test_unscored_until_next_draw(tmp_path):
    write_forecast(D, tmp_path, "t", CH)
    assert score_forecasts(D, tmp_path, tmp_path / "s.csv") == 0
```

- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `feat: tamper-evident live forecast log`.

---

### Task 9: Export + `update` pipeline

**Files:**
- Create: `src/lotto/export.py`
- Modify: `src/lotto/pipeline.py` (add `update`)
- Test: `tests/test_export.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `export_all(draws, tests: list[TestResult], selection: dict, backtests: list[BacktestResult], scores_csv: Path, pred_dir: Path, out_dir: Path) -> None` writing:
    - `draws.json`: `{"updated": last draw_date, "count": n, "draws": [{"date","first_prize","last2"}]}` (strings)
    - `randomness.json`: `{"alpha": 0.05, "bonferroni_alpha": 0.05/14, "tests": [asdict(TestResult)]}`
    - `backtest.json`: `{"chance": {"top1": 0.01, "top10": 0.10, "log_loss": 4.605...}, "split_date": "2010-01-01", "selection": <selection dict>, "results": [asdict(BacktestResult)]}`
    - `live.json`: `{"next_forecast": <latest prediction file content>, "leaderboard": [{"model","n","top1_hits","top10_hits","top10_rate"}], "history": [score rows]}`
  - `update(today: date, post=requests_poster, sleep=time.sleep, root: Path = Path(".")) -> bool` — scrape_new; if no new draws AND `site/data/draws.json` exists → return False (write nothing else). Otherwise: merge `rebuild_from_raw` into the CSV → load `data/selection.json` or create it with `select_lags` (created once, then reused) → score_forecasts → write_forecast(chosen) → run_all → run_backtests(chosen) → export_all → return True.
  - CLI: `python -m lotto.pipeline update` prints `new draw: YYYY-MM-DD` or `no new draw`, and writes `changed=true|false` to `$GITHUB_OUTPUT` when that env var is set.

- [ ] **Step 1: Failing tests**

```python
def test_export_preserves_leading_zeros(tmp_path):
    draws = [Draw("2026-10-16", "011781", "07")]
    export_all(draws, [], {"chosen": {}, "scores": []}, [], tmp_path / "scores.csv", tmp_path / "pred", tmp_path)
    assert json.loads((tmp_path / "draws.json").read_text())["draws"][0]["last2"] == "07"

def test_update_noop_writes_nothing(tmp_path, monkeypatch):
    # root with draws.csv up to 2026-10-16 and an existing site/data/draws.json
    before = snapshot(tmp_path)  # {path: mtime}
    assert update(date(2026, 10, 20), post=lambda u, b: (200, NULL_TEXT), sleep=lambda s: None, root=tmp_path) is False
    assert snapshot(tmp_path) == before | changed_scrape_marker_only(tmp_path)

def test_update_new_draw_writes_all_outputs(tmp_path):
    # root with synth(200, 130) in data/draws.csv; fake post returns one new draw the day after the last one
    assert update(next_day, post=fake, sleep=lambda s: None, root=tmp_path) is True
    assert json.loads((tmp_path / "data/selection.json").read_text())["chosen"]
    for f in ["draws.json", "randomness.json", "backtest.json", "live.json"]:
        assert (tmp_path / "site/data" / f).exists()
    assert (tmp_path / "data/predictions").glob("after-*.json")
```

(`changed_scrape_marker_only` accounts for `_scanned_until.txt` advancing, which is the only allowed change.) Make every path in pipeline modules derive from `root`.

- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run `pytest -v` → PASS.
- [ ] **Step 5:** Run on real data: `python -m lotto.pipeline update` → prints `new draw` the first time (no site JSON yet) and creates all 4 JSON files; run again → `no new draw`.
- [ ] **Step 6:** Commit `feat: export JSON and update pipeline` (include `data/predictions/`, `site/data/`).

---

### Task 10: Static site

**Files:**
- Create: `site/index.html`, `site/app.js`, `site/style.css`

**Interfaces:**
- Consumes: the four JSON files from Task 9 (relative path `data/*.json`).

Content (English):
1. **Hero:** "Can machine learning predict the Thai lottery?" + one-line verdict computed from data: best model's top-10 rate vs 10% and its p-value (e.g. "No. Best model: 10.4% top-10 hits vs 10% by chance (p = 0.41)."). Draw count + last updated date.
2. **Randomness:** table of 14 tests (target, test, p-value, ✓/✗) + bar chart of first-prize digit frequencies per position vs expected line; note on Bonferroni.
3. **Backtest (test period 2010→):** bar chart top-10 rate per model (label ML bars with chosen L) with dashed 10% line; table with top-1, top-10, log-loss, p-value; line chart of cumulative top-10 hits vs expected `0.1 × n`.
4. **Live leaderboard:** next forecast (top-10 per model) with "committed on <made_at>" + link to the file on GitHub; leaderboard table; note that git history proves timing.
5. **Methodology:** data sources (GLO API + myhora history, cross-checked), time split (validation 1991–2009 picks L ∈ {5,10,20}; test 2010→ is the headline; live), the 9 validation scores, walk-forward, leakage test, why LSTM was skipped, link to repo + notebook.

Constraints: Chart.js `https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js`; colours as CSS tokens on `:root` with dark-mode override via `prefers-color-scheme`; 16 px side gutter, no horizontal scroll at 375 px; tables scroll inside their own wrapper.

- [ ] **Step 1:** Build the page.
- [ ] **Step 2: Verify:** `python -m http.server -d site 8000`, open `http://localhost:8000` — all 5 sections render with real numbers, no console errors, check at 375 px width and in dark mode.
- [ ] **Step 3:** Commit `feat: static results site`.

---

### Task 11: GitHub Actions + Pages

**Files:**
- Create: `.github/workflows/update.yml`, `.github/workflows/test.yml`

**Interfaces:**
- Consumes: `python -m lotto.pipeline update` and its `changed` output.

- `test.yml`: on push/PR → setup-python 3.12 → `pip install -e .[dev]` → `pytest`.
- `update.yml`:
  - `on: schedule: cron "30 9 * * *"` + `workflow_dispatch`
  - `permissions: contents: write, pages: write, id-token: write`; `concurrency: update`
  - job `update`: checkout → python 3.12 → install → `pytest -q` → run pipeline (id `run`) → if `steps.run.outputs.changed == 'true'`: commit `data/ site/data/` as `github-actions[bot]` with message `data: draw <date>` and push.
  - job `deploy` (needs update, always runs on `workflow_dispatch`, else only when changed): checkout `main` (fresh, to include the new commit) → `actions/configure-pages@v5` → `actions/upload-pages-artifact@v3` with `path: site` → `actions/deploy-pages@v4`.

- [ ] **Step 1:** Write both workflows.
- [ ] **Step 2: Verify locally:** `python -c "import yaml,sys;[yaml.safe_load(open(f)) for f in sys.argv[1:]]" .github/workflows/*.yml` → no error.
- [ ] **Step 3:** Commit `ci: daily update and Pages deploy`.
- [ ] **Step 4 (user action):** Create public repo on GitHub, `git remote add origin ...`, `git push -u origin main`; in repo Settings → Pages → Source: GitHub Actions; run `update` via "Run workflow". Expected: both jobs green, site live at `https://<user>.github.io/<repo>/`.

---

### Task 12: Notebook + README

**Files:**
- Create: `notebooks/analysis.ipynb`, `README.md`

- Notebook (imports `lotto`, no duplicated logic): 1) load data + basic stats (sources, 7-digit era note), 2) digit-frequency plots, 3) `run_all` table, 4) validation table: all 9 (model × L ∈ {5,10,20}) scores from `select_lags` with the chosen L marked, plus a short "why we don't pick the best on test data" note, 5) test-period `run_backtests` table + cumulative plot, 6) conclusion. Executed with outputs saved.
- README: one-paragraph result up top + site link; "How it works" diagram (scrape → test → backtest → live → site); live forecast proof explanation; time split diagram (validation 1991–2009 / test 2010– / live); "Runs without Claude" section (GitHub Actions free for public repos; only a GLO API change needs a human, and GitHub emails the owner when the job fails); how to run (`pip install -e .[dev]`, `pytest`, `python -m lotto.pipeline update`); data source note (GLO public API; myhora.com for 1991–2009, cross-checked on overlap); disclaimer "This project shows the lottery is not predictable; do not use it to buy tickets."

- [ ] **Step 1:** Write notebook; run `jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb` → completes without error.
- [ ] **Step 2:** Write README.
- [ ] **Step 3:** Commit `docs: analysis notebook and README`.
