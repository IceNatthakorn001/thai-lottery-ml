// Renders the results page from data/*.json (written by `python -m lotto.pipeline update`).
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const pct = (x) => (x == null ? "–" : (100 * x).toFixed(1) + "%");
const fmtP = (p) => (p < 0.001 ? "< 0.001" : p.toFixed(3));
const el = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const TEST_LABELS = {
  chi2_uniform: "Chi-square: all values equally likely",
  runs: "Runs test: no streaks above/below median",
  ljung_box: "Ljung-Box: no correlation with past 10 draws",
  pair_independence: "Chi-square: neighbouring digits independent",
};
const MODEL_LABELS = {
  uniform: "Uniform (chance)", hot: "Hot numbers", cold: "Cold numbers",
  logistic: "Logistic regression", gbm: "Gradient boosting", mlp: "Neural net (MLP)",
};

function table(id, head, rows) {
  const h = "<thead><tr>" + head.map((c) => `<th>${c}</th>`).join("") + "</tr></thead>";
  const b = "<tbody>" + rows.map((r) => "<tr>" + r.join("") + "</tr>").join("") + "</tbody>";
  el(id).innerHTML = h + b;
}
const td = (v, cls = "") => `<td class="${cls}">${v}</td>`;

function baseChartOptions(yTitle) {
  const grid = css("--border"), text = css("--muted");
  return {
    responsive: true, maintainAspectRatio: false, animation: false,
    plugins: { legend: { labels: { color: text, boxWidth: 12 } } },
    scales: {
      x: { ticks: { color: text }, grid: { color: grid } },
      y: { ticks: { color: text }, grid: { color: grid }, title: { display: !!yTitle, text: yTitle, color: text } },
    },
  };
}

function renderRandomness(r, draws) {
  el("bonf-note").textContent =
    `With 14 tests, about one could fail by chance at 0.05; the stricter Bonferroni threshold is ${r.bonferroni_alpha.toFixed(4)}.` +
    (r.tests.some((t) => t.p_value < r.bonferroni_alpha)
      ? ` Below even that: ${r.tests.filter((t) => t.p_value < r.bonferroni_alpha)
          .map((t) => t.target.replace("first_prize_", "1st prize ")).join(", ")}. A skewed first-prize digit says nothing about the last-2 prize, which is drawn separately; the notebook breaks it down by era.`
      : "");
  table("tests-table", ["Test", "Target", "p-value", "Result"], r.tests.map((t) => [
    td(TEST_LABELS[t.name] || t.name), td(t.target.replace("first_prize_", "1st prize ")),
    td(fmtP(t.p_value), "num"),
    td(t.passed ? "consistent with random" : "pattern?", t.passed ? "ok" : "flag"),
  ]));
  const six = draws.filter((d) => d.first_prize.length === 6);
  const series = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6"];
  const datasets = [0, 1, 2, 3, 4, 5].map((pos) => {
    const counts = Array(10).fill(0);
    six.forEach((d) => counts[+d.first_prize[pos]]++);
    return { label: `Digit ${pos + 1}`, data: counts.map((c) => (100 * c) / six.length),
      borderColor: css(series[pos]), backgroundColor: css(series[pos]), tension: 0, pointRadius: 3 };
  });
  datasets.push({ label: "Expected 10%", data: Array(10).fill(10), borderColor: css("--chance"),
    borderDash: [6, 4], pointRadius: 0 });
  const opts = baseChartOptions("% of draws");
  new Chart(el("digits-chart"), { type: "line", data: { labels: [...Array(10).keys()].map(String), datasets }, options: opts });
}

function renderBacktest(b) {
  const sel = b.selection.chosen || {};
  const res = b.results;
  const label = (m) => MODEL_LABELS[m] + (sel[m] ? ` (L=${sel[m]})` : "");
  const opts = baseChartOptions("Top-10 hit rate (%)");
  opts.plugins.legend.display = false;
  new Chart(el("bt-chart"), {
    type: "bar",
    data: {
      labels: res.map((r) => label(r.model)),
      datasets: [
        { label: "Top-10 hit rate", data: res.map((r) => 100 * r.top10_rate), backgroundColor: css("--accent") },
        { type: "line", label: "Chance (10%)", data: res.map(() => 10), borderColor: css("--chance"),
          borderDash: [6, 4], pointRadius: 0 },
      ],
    },
    options: opts,
  });
  table("bt-table", ["Model", "Draws", "Top-1", "Top-10", "Log-loss", "p (top-10 > 10%)"], res.map((r) => [
    td(label(r.model)), td(r.n, "num"), td(pct(r.top1_rate), "num"), td(pct(r.top10_rate), "num"),
    td(r.log_loss.toFixed(3), "num"), td(fmtP(r.p_value_top10), "num"),
  ]));
  const n = Math.max(...res.map((r) => r.cumulative_top10.length));
  const series = ["--chance", "--s5", "--s6", "--s2", "--s3", "--accent"];
  const datasets = res.map((r, i) => ({ label: MODEL_LABELS[r.model], data: r.cumulative_top10,
    borderColor: css(series[i % series.length]), pointRadius: 0, borderWidth: 1.5 }));
  datasets.push({ label: "Expected by chance", data: [...Array(n).keys()].map((i) => 0.1 * (i + 1)),
    borderColor: css("--text"), borderDash: [6, 4], pointRadius: 0, borderWidth: 1 });
  new Chart(el("cum-chart"), { type: "line", data: { labels: [...Array(n).keys()].map((i) => i + 1), datasets },
    options: baseChartOptions("Hits so far") });
  const rows = (b.selection.scores || []).map((s) => `${MODEL_LABELS[s.model]} L=${s.lags}: ${s.log_loss.toFixed(3)}`);
  el("sel-line").innerHTML = "<strong>Validation choices:</strong> " +
    (Object.keys(sel).length ? Object.entries(sel).map(([m, L]) => `${esc(MODEL_LABELS[m])} → L=${L}`).join(", ") : "–") +
    (rows.length ? `. All 9 validation log-losses (lower is better): ${esc(rows.join("; "))}.` : ".");
  return res;
}

function renderLive(live, repo) {
  const fc = live.next_forecast;
  if (fc) {
    const link = repo ? ` · <a href="${repo}/blob/main/data/predictions/after-${fc.after}.json">forecast file</a>` : "";
    el("next-meta").innerHTML = `For the first draw after ${esc(fc.after)} · committed ${esc(fc.made_at)}${link}`;
    table("next-table", ["Model", "Top-10 numbers"], Object.entries(fc.models).map(([m, v]) => [
      td(esc(MODEL_LABELS[m] || m)), td(v.top10.join(" "), "mono"),
    ]));
  }
  table("lb-table", ["Model", "Draws scored", "Top-1 hits", "Top-10 hits", "Top-10 rate"], live.leaderboard.map((r) => [
    td(esc(MODEL_LABELS[r.model] || r.model)), td(r.n, "num"), td(r.top1_hits, "num"), td(r.top10_hits, "num"),
    td(r.n ? pct(r.top10_rate) : "waiting for first draw", "num"),
  ]));
}

function repoUrl() {
  const host = location.hostname;
  if (!host.endsWith(".github.io")) return null;
  const user = host.split(".")[0];
  const repo = location.pathname.split("/").filter(Boolean)[0];
  return repo ? `https://github.com/${user}/${repo}` : null;
}

async function main() {
  const get = (f) => fetch(`data/${f}`).then((r) => { if (!r.ok) throw new Error(f); return r.json(); });
  try {
    const [d, r, b, live] = await Promise.all(["draws.json", "randomness.json", "backtest.json", "live.json"].map(get));
    document.querySelectorAll(".split").forEach((s) => (s.textContent = b.split_date));
    const repo = repoUrl();
    if (repo) el("repo-link").href = repo;
    renderRandomness(r, d.draws);
    const res = renderBacktest(b);
    renderLive(live, repo);
    const best = res.filter((x) => x.model !== "uniform").reduce((a, x) => (x.top10_rate > a.top10_rate ? x : a));
    const beats = best.p_value_top10 < 0.05 / 6;
    el("verdict").textContent = (beats ? "Maybe. " : "No. ") +
      `Best model: ${MODEL_LABELS[best.model]} hit the top-10 ${pct(best.top10_rate)} of the time vs 10% by chance ` +
      `(p = ${fmtP(best.p_value_top10)}, ${best.n} test draws).`;
    el("meta").textContent = `${d.count} draws since ${d.draws[0].date} · last draw ${d.updated}`;
  } catch (e) {
    el("verdict").textContent = "Could not load results data.";
    console.error(e);
  }
}
main();
