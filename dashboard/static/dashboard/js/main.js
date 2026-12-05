// Draws the Django dashboard. Every number comes from the server (dashboard/results.py), which
// computes it with forecasting/evaluation.py and, in the Model lab, statsmodels and arch. This file
// only fetches JSON, renders tables and Plotly charts, and keeps the view in the URL.

const MEAN_MODELS = ["Naive", "HistMean", "OLS", "ARIMA", "ARIMA_alt"];
const VAR_MODELS = ["Naive", "RW22", "GARCH"];
const BENCH = "Naive";
const METRICS = { mean: [{ name: "RMSE" }, { name: "MAE" }], var: [{ name: "RMSE_var" }, { name: "QLIKE" }] };
const LOSS_LABEL = { SE: "Squared error", AE: "Absolute error", SE_var: "Squared error (variance)", QLIKE: "QLIKE" };

// ------------------------------------------------------------------ theme and constants
const isDark = () => document.documentElement.dataset.theme === "dark";
// Fixed colour per model, the same as run_forecasts.py (categorical order; benchmark neutral grey).
// Dark mode uses the darker steps of the same hues, chosen for the dark surface.
const PALETTE = {
  light: { Naive: "#8a8a8a", OLS: "#257de0", ARIMA: "#f47230", HistMean: "#00b894", ARIMA_alt: "#f2a600", GARCH: "#257de0", RW22: "#f47230" },
  dark: { Naive: "#8a8a8a", OLS: "#338ced", ARIMA: "#e76624", HistMean: "#00a888", ARIMA_alt: "#d28e05", GARCH: "#338ced", RW22: "#e76624" },
};
const col = (m) => PALETTE[isDark() ? "dark" : "light"][m];
const T = () => (isDark()
  ? { ink: "#efece4", muted: "#a29d91", grid: "#2c2a25", line: "#3d3a33", zero: "#55524a", hoverBg: "#26241f", border: "#3d3a33", realised: "#5f5b52", blue: "#338ced", orange: "#e76624", red: "#f07a6e" }
  : { ink: "#1b1a17", muted: "#67645c", grid: "#eeece6", line: "#d6d3ca", zero: "#bdbab0", hoverBg: "#ffffff", border: "#e4e1d8", realised: "#c4c1b8", blue: "#257de0", orange: "#f47230", red: "#ec4647" });
const LABELS = { Naive: "Naive (benchmark)", HistMean: "Historical mean", OLS: "OLS", ARIMA: "ARIMA",
                 ARIMA_alt: "ARIMA_alt", RW22: "RW22 (22-day variance)", GARCH: "GARCH" };
const PLOT_CONFIG = { responsive: true, displaylogo: false,
                      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] };
const TIPS = {
  RMSE: "Root mean squared forecast error, in %. Lower is better.",
  MAE: "Mean absolute forecast error, in %. Lower is better and less driven by a few big days than RMSE.",
  "RMSE (var)": "Root mean squared error of the variance forecast against the squared return, in %².",
  QLIKE: "Quasi-likelihood loss, ln σ̂² + r²/σ̂². The standard loss for volatility forecasts; it punishes under-predicting variance hardest. It shifts by a constant if the return units change, so its ratio is only meaningful for returns in percent: read the level difference and the DM test.",
  Ratio: "The model's loss divided by the benchmark's. Below 1 (bar to the left, green) beats the benchmark; above 1 (bar to the right, red) loses to it.",
  DM: "Diebold-Mariano statistic for equal accuracy with the benchmark. Negative favours the model.",
  p: "Two-sided p-value of the DM test with the Harvey-Leybourne-Newbold correction. Stars: * 10%, ** 5%, *** 1%.",
};

const $ = (id) => document.getElementById(id);
const fmt = (v, d = 4) => (v == null || !Number.isFinite(v) ? "–" : v.toFixed(d));
const fmtP = (p) => (p == null || !Number.isFinite(p) ? "–" : p < 0.001 ? "<0.001" : p.toFixed(3));
const pEq = (p) => { const s = fmtP(p); return s.startsWith("<") ? "< 0.001" : "= " + s; };
const stars = (p) => (!Number.isFinite(p) ? "" : p < 0.01 ? "***" : p < 0.05 ? "**" : p < 0.1 ? "*" : "");
const fmtDate = (s) => new Date(s + "T00:00:00Z").toLocaleDateString("en-IE", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
const tip = (text) => `<span class="tip" tabindex="0" data-tip="${text.replace(/"/g, "&quot;")}">i</span>`;
const pct = (r) => `${Math.abs(100 * (1 - r)).toFixed(r > 0.99 && r < 1.01 ? 2 : 1)}%`;

function baseLayout(extra = {}) {
  const t = T();
  return {
    margin: { l: 56, r: 16, t: 34, b: 36 },
    font: { family: "Inter, Segoe UI, system-ui, sans-serif", size: 12, color: t.ink },
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    hovermode: "x unified",
    hoverlabel: { bgcolor: t.hoverBg, bordercolor: t.border, font: { color: t.ink } },
    legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom", font: { size: 12 } },
    xaxis: { gridcolor: t.grid, linecolor: t.line, zeroline: false },
    yaxis: { gridcolor: t.grid, linecolor: t.line, zerolinecolor: t.zero },
    ...extra,
  };
}

// ------------------------------------------------------------------ state
const state = {
  meta: null, data: null, gldDates: [],
  settings: { n_eval: 838, scheme: "rolling", refit_every: 1 },
  grid: [],               // evaluation window lengths that were precomputed
  run: null, runKey: null, h: "1",
  range: null,            // [startDate, endDate] of the scored sub-period, or null = whole window
  pendingRange: null,     // range from a shared link, applied once its run has loaded
  meanView: "split", cumMeanLoss: "SE", cumVarLoss: "QLIKE",
  syncing: false,
  score: null,            // scoreboards and cumulative losses of the current run, horizon and period
  runCache: new Map(),    // key -> loaded run
  seriesCache: new Map(), // Data tab series
  cmpH: "1",
};

// ------------------------------------------------------------------ helpers
/** GET a JSON endpoint; a 400 or 500 carries a message for the user. */
async function getJson(path, params = null, signal = undefined) {
  const url = params ? `${path}?${new URLSearchParams(Object.entries(params).filter(([, v]) => v != null && v !== ""))}` : path;
  const res = await fetch(url, { signal });
  let body = null;
  try { body = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) throw new Error(body?.error || `${res.status} ${res.statusText}`);
  return body;
}

async function getRun(key) {
  if (!state.meta.runs.some((r) => r.key === key)) throw new Error("unknown run");
  if (!state.runCache.has(key)) state.runCache.set(key, await getJson(`/api/run/${encodeURIComponent(key)}`));
  return state.runCache.get(key);
}

async function getSeries(name) {
  if (!state.seriesCache.has(name)) state.seriesCache.set(name, await getJson("/api/series", { name }));
  return state.seriesCache.get(name);
}

function segmented(id, onChange) {
  const el = $(id);
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    el.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    onChange(b.dataset.v);
  });
}
function setSeg(id, v) {
  $(id).querySelectorAll("button").forEach((x) => x.classList.toggle("on", x.dataset.v === String(v)));
}

function table(headers, rows, rowClass = () => "") {
  const th = headers.map((h) => `<th>${h}</th>`).join("");
  const tr = rows.map((r, i) => `<tr class="${rowClass(i)}">${r.map((c) => (typeof c === "object" && c ? `<td class="${c.cls || ""}" title="${c.title || ""}">${c.v}</td>` : `<td>${c}</td>`)).join("")}</tr>`).join("");
  return `<table><thead><tr>${th}</tr></thead><tbody>${tr}</tbody></table>`;
}

const swatch = (m) => `<span class="swatch" style="background:${col(m)}"></span>${LABELS[m] || m}`;

/** Ratio with a small bar centred on 1: left and green below 1, right and red above it. */
function ratioCell(r, best = false) {
  let bar = "";
  if (Number.isFinite(r) && Math.abs(r - 1) > 1e-12) {
    const w = Math.min(1, Math.sqrt(Math.abs(r - 1) / 0.2)) * 50;
    bar = r < 1 ? `<i style="left:${50 - w}%;width:${w}%;background:var(--good)"></i>` : `<i style="left:50%;width:${w}%;background:var(--bad)"></i>`;
  }
  return `<span class="ratio">${best ? '<span class="badge">BEST</span>' : ""}${fmt(r)}<span class="rbar">${bar}</span></span>`;
}

function download(name, text, type = "text/csv") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

function toCsv(obj, cols) {
  const n = obj[cols[0]].length;
  const lines = [cols.join(",")];
  for (let i = 0; i < n; i++) lines.push(cols.map((c) => obj[c][i]).join(","));
  return lines.join("\n");
}

let toastTimer = null;
function toast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 2600);
}

// ------------------------------------------------------------------ tabs
function activateTab(name) {
  const t = document.querySelector(`.tab[data-tab="${name}"]`);
  if (!t) return;
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  document.querySelectorAll(".tabpanel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name === "data") renderData();
  if (name === "lab" && !lab.result) labFit();
  if (name === "compare") renderCompare();
  if (name === "method" && window.renderMathInElement) {
    window.renderMathInElement($("methodText"), { delimiters: [{ left: "\\[", right: "\\]", display: true }, { left: "\\(", right: "\\)", display: false }] });
  }
  window.dispatchEvent(new Event("resize"));
  writeUrl();
}
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => activateTab(t.dataset.tab)));

// ------------------------------------------------------------------ shareable links
function readUrl() {
  const q = new URLSearchParams(location.search);
  const out = { any: [...q.keys()].length > 0 };
  // only values the grid offers are accepted; anything else falls back to the default view
  const n = Number(q.get("n"));
  if (state.grid.includes(n)) {
    out.settings = { n_eval: n, scheme: q.get("s") === "expanding" ? "expanding" : "rolling",
                     refit_every: [1, 5, 22].includes(Number(q.get("r"))) ? Number(q.get("r")) : 1 };
  }
  if (["1", "5"].includes(q.get("h"))) out.h = q.get("h");
  const iso = /^\d{4}-\d{2}-\d{2}$/;
  if (iso.test(q.get("from") || "") && iso.test(q.get("to") || "")) out.range = [q.get("from"), q.get("to")];
  if (["race", "compare", "lab", "data", "method"].includes(q.get("tab"))) out.tab = q.get("tab");
  return out;
}

function writeUrl() {
  if (!state.run) return;
  const c = state.run.config;
  const q = new URLSearchParams();
  q.set("n", c.n_eval);
  q.set("s", c.scheme);
  q.set("r", c.refit_every);
  q.set("h", state.h);
  if (state.range) { q.set("from", state.range[0]); q.set("to", state.range[1]); }
  const tab = document.querySelector(".tab.active")?.dataset.tab;
  if (tab && tab !== "race") q.set("tab", tab);
  history.replaceState(null, "", `${location.pathname}?${q}`);
}

function setupShare() {
  $("shareBtn").addEventListener("click", async () => {
    writeUrl();
    try { await navigator.clipboard.writeText(location.href); toast("Link copied: it opens this run, horizon, scored period and tab."); }
    catch { toast(`Copy this link: ${location.href}`); }
  });
}

// ------------------------------------------------------------------ theme
function setupTheme() {
  $("themeBtn").addEventListener("click", () => {
    const next = isDark() ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch { /* private mode */ }
    rerenderCharts();
  });
}

function rerenderCharts() {
  if (state.run) { renderCharts(); if (state.score) renderScoreViews(); }
  if (dataRendered) drawData();
  if (lab.result) renderLab(lab.result);
  if (document.querySelector("#tab-compare.active")) renderCompare();
}

// ------------------------------------------------------------------ tooltips
function setupTips() {
  const box = document.createElement("div");
  box.className = "tipbox";
  box.hidden = true;
  document.body.append(box);
  let current = null;
  const show = (el) => {
    current = el;
    box.textContent = el.dataset.tip;
    box.hidden = false;
    const r = el.getBoundingClientRect(), b = box.getBoundingClientRect();
    const left = Math.max(8, Math.min(r.left + r.width / 2 - b.width / 2, innerWidth - b.width - 8));
    let top = r.top - b.height - 8;
    if (top < 8) top = r.bottom + 8;
    box.style.left = `${left}px`;
    box.style.top = `${top}px`;
  };
  const hide = () => { box.hidden = true; current = null; };
  document.addEventListener("mouseover", (e) => { const t = e.target.closest?.(".tip"); if (t) show(t); });
  document.addEventListener("mouseout", (e) => { if (e.target.closest?.(".tip")) hide(); });
  document.addEventListener("focusin", (e) => { if (e.target.classList?.contains("tip")) show(e.target); });
  document.addEventListener("focusout", (e) => { if (e.target.classList?.contains("tip")) hide(); });
  document.addEventListener("click", (e) => {
    const t = e.target.closest?.(".tip");
    if (t) { e.preventDefault(); if (current === t && !box.hidden) hide(); else show(t); } else hide();
  });
  addEventListener("scroll", hide, { passive: true, capture: true });
}

// ------------------------------------------------------------------ guided tour
const TOUR = [
  { el: () => $("tourWindow"), title: "Choose the evaluation window",
    text: "Drag the slider or click a length. All 72 combinations of window, scheme and re-estimation interval were estimated in advance, so each one loads at once." },
  { el: () => $("tourHorizon"), title: "Switch the forecast horizon",
    text: "Every scoreboard, test and chart re-scores at once for 1-day or 5-day-ahead forecasts." },
  { el: () => $("tourChart"), title: "Drag to score a sub-period",
    text: "Drag across this chart (or the volatility chart) to zoom in. The verdict, scoreboards and Diebold-Mariano tests re-score just that period. Double-click to go back to the whole window." },
  { el: () => document.querySelector('.tab[data-tab="lab"]'), title: "Fit any model yourself",
    text: "The Model lab estimates OLS, ARIMA or GARCH on any sample you choose, with robust standard errors and residual diagnostics." },
  { el: () => $("shareBtn"), title: "Share the exact view",
    text: "Copies a link that reopens this run, horizon, scored period and tab. The ◐ button switches dark mode." },
];
let tourStep = -1;

function startTour() {
  activateTab("race");
  tourStep = 0;
  $("tour").hidden = false;
  showTourStep();
  addEventListener("resize", placeTour);
  addEventListener("scroll", placeTour, { passive: true });
}

function endTour() {
  $("tour").hidden = true;
  tourStep = -1;
  removeEventListener("resize", placeTour);
  removeEventListener("scroll", placeTour);
  try { localStorage.setItem("tourDone", "1"); } catch { /* private mode */ }
}

function showTourStep() {
  const s = TOUR[tourStep];
  const el = s.el();
  el.closest("details")?.setAttribute("open", "");
  el.scrollIntoView({ block: "center" });
  const last = tourStep === TOUR.length - 1;
  $("tourBox").innerHTML = `<h3>${s.title}</h3><p>${s.text}</p>
    <div class="tour-nav"><span class="dots">${tourStep + 1} of ${TOUR.length}</span>
    <span class="btns"><button class="ghost" id="tourSkip">${last ? "Close" : "Skip"}</button>
    ${last ? "" : '<button class="primary" id="tourNext">Next</button>'}</span></div>`;
  $("tourSkip").onclick = endTour;
  if (!last) $("tourNext").onclick = () => { tourStep++; showTourStep(); };
  requestAnimationFrame(placeTour);
}

function placeTour() {
  if (tourStep < 0) return;
  const r = TOUR[tourStep].el().getBoundingClientRect();
  const pad = 6, spot = $("tourSpot"), box = $("tourBox");
  Object.assign(spot.style, { left: `${r.left - pad}px`, top: `${r.top - pad}px`, width: `${r.width + 2 * pad}px`, height: `${r.height + 2 * pad}px` });
  const b = box.getBoundingClientRect();
  let top = r.bottom + 14;
  if (top + b.height > innerHeight - 8) top = r.top - b.height - 14;
  if (top < 8) top = innerHeight - b.height - 12;
  box.style.top = `${top}px`;
  box.style.left = `${Math.max(12, Math.min(r.left, innerWidth - b.width - 12))}px`;
}

function setupTour() {
  $("tourBtn").addEventListener("click", startTour);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && tourStep >= 0) endTour(); });
}

// ------------------------------------------------------------------ run settings
function nObs() { return state.meta.n_obs; }

const findRun = (st) => state.meta.runs.find((r) => sameConfig(r.config, st));

function updateSettingsUi() {
  const s = state.settings;
  const n = nObs();
  const t0 = n - s.n_eval;
  $("nEval").value = state.grid.indexOf(s.n_eval);
  $("nEvalOut").textContent = `${s.n_eval.toLocaleString()} days (${((100 * s.n_eval) / n).toFixed(1)}%)`;
  $("evalPresets").querySelectorAll("button").forEach((b) => b.classList.toggle("on", Number(b.dataset.n) === s.n_eval));
  const d = state.gldDates;
  $("splitHint").innerHTML = `Estimation: ${fmtDate(d[0])} to ${fmtDate(d[t0 - 1])} (${t0.toLocaleString()} days)<br>Evaluation: ${fmtDate(d[t0])} to ${fmtDate(d[n - 1])}`;
  $("windowHint").textContent = s.scheme === "rolling"
    ? `Rolling window: the last ${t0.toLocaleString()} days (the estimation window length).`
    : "Expanding window: all data from January 2010 up to each forecast date.";
  const r = state.run;
  $("runInfo").textContent = r
    ? `Showing ${runLabel(findRun(r.config) || { config: r.config })}. Estimated in advance with statsmodels and arch in ${Math.round(r.runtime_seconds)} s.`
    : "Loading…";
}

function sameConfig(a, s) {
  return a.n_eval === s.n_eval && a.scheme === s.scheme && a.refit_every === s.refit_every && (a.target || "r_gld") === "r_gld";
}

function applySettingsUi() {
  setSeg("scheme", state.settings.scheme);
  setSeg("refit", state.settings.refit_every);
}

let loadTimer = null;
function settingsChanged() {
  updateSettingsUi();
  // every setting on the controls is precomputed: load it as soon as the slider settles
  clearTimeout(loadTimer);
  loadTimer = setTimeout(() => {
    const run = findRun(state.settings);
    if (run && run.key !== state.runKey) loadRun(run.key);
  }, 150);
}

function setupControls() {
  const slider = $("nEval");
  slider.max = state.grid.length - 1;
  slider.addEventListener("input", () => { state.settings.n_eval = state.grid[Number(slider.value)]; settingsChanged(); });
  const n = nObs();
  $("evalPresets").innerHTML = state.grid.map((g) => {
    const share = Math.round((100 * g) / n);
    const tag = Math.abs((100 * g) / n - share) < 0.02 ? ` · ${share}%` : "";
    return `<button data-n="${g}">${g.toLocaleString()}${tag}</button>`;
  }).join("");
  $("evalPresets").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    e.preventDefault();
    state.settings.n_eval = Number(b.dataset.n);
    settingsChanged();
  });
  segmented("scheme", (v) => { state.settings.scheme = v; settingsChanged(); });
  segmented("refit", (v) => { state.settings.refit_every = Number(v); settingsChanged(); });
  segmented("horizon", (v) => { state.h = v; renderCharts(); refreshScores().then(() => { syncRanges(); renderSplit(); }); writeUrl(); });
  segmented("meanView", (v) => { state.meanView = v; renderMeanChart(); });
  segmented("cumMeanLoss", (v) => { state.cumMeanLoss = v; renderCum(); });
  segmented("cumVarLoss", (v) => { state.cumVarLoss = v; renderCum(); });
  $("resetRange").addEventListener("click", () => setRange(null));
  $("pairRace").addEventListener("change", () => { fillPairSelects(); renderPair(); });
  $("pairA").addEventListener("change", renderPair);
  $("pairB").addEventListener("change", renderPair);
  fillPairSelects();
  $("dlMean").addEventListener("click", () => { const f = fc("mean"); download(`forecasts_mean_h${state.h}_${state.runKey}.csv`, toCsv(f, ["origin_date", "target_date", "actual", ...MEAN_MODELS])); });
  $("dlVar").addEventListener("click", () => { const f = fc("var"); download(`forecasts_var_h${state.h}_${state.runKey}.csv`, toCsv(f, ["origin_date", "target_date", "actual", "proxy", ...VAR_MODELS])); });
  $("dlBoard").addEventListener("click", downloadBoards);
  $("dlJson").addEventListener("click", () => download(`${state.runKey}.json`, JSON.stringify(state.run), "application/json"));
}

// ------------------------------------------------------------------ runs
function runLabel(r) {
  const c = r.config;
  return `${c.n_eval.toLocaleString()} evaluation days, ${c.scheme}, re-estimated every ${c.refit_every === 1 ? "day" : c.refit_every + " days"}`;
}

function showRunError(msg) {
  $("runError").textContent = msg;
  $("runError").hidden = false;
}

let loadSeq = 0;
async function loadRun(key) {
  const seq = ++loadSeq;
  const results = document.querySelector("#tab-race .results");
  results.classList.add("loading");
  $("runError").hidden = true;
  try {
    const run = await getRun(key);
    if (seq !== loadSeq) return; // a newer choice arrived while this one downloaded
    state.run = run;
    state.runKey = key;
    state.range = null;
    updateSettingsUi();
    renderCharts();
    if (state.pendingRange && sameConfig(state.run.config, state.settings)) {
      const r = state.pendingRange;
      state.pendingRange = null;
      await setRange(r);
    } else await setRange(null);
    if (!lab.touched) labDefaultSample();
    if (document.querySelector("#tab-compare.active")) renderCompare();
    writeUrl();
  } catch (e) { showRunError(`Could not load this run: ${e.message}`); }
  if (seq === loadSeq) results.classList.remove("loading");
}

// ------------------------------------------------------------------ scored period
const fc = (race) => state.run.forecasts[state.h][race];

/** Scores the current run, horizon and period on the server, then redraws what depends on it. */
let scoreSeq = 0;
async function refreshScores() {
  const seq = ++scoreSeq;
  const q = { key: state.runKey, h: state.h };
  if (state.range) { q.from = state.range[0]; q.to = state.range[1]; }
  let sc;
  try { sc = await getJson("/api/score", q); } catch (e) { showRunError(`Could not score this run: ${e.message}`); return; }
  if (seq !== scoreSeq) return;
  if (sc.too_short) state.range = null;
  state.score = sc;
  $("subHint").textContent = sc.too_short
    ? "That period is too short to score (fewer than 30 forecasts), so the whole window is scored."
    : state.range
      ? `Scoring ${sc.n} forecasts, ${fmtDate(sc.period[0])} to ${fmtDate(sc.period[1])}.`
      : "Whole evaluation window. Drag across any time chart to score a sub-period; double-click to reset.";
  $("resetRange").hidden = !state.range;
  renderScoreViews();
}

async function setRange(r) {
  state.range = r;
  await refreshScores();
  syncRanges();
  renderSplit();
  writeUrl();
}

function onZoom(ev) {
  if (state.syncing) return;
  if (ev["xaxis.autorange"]) return setRange(null);
  const a = ev["xaxis.range[0]"] ?? ev["xaxis.range"]?.[0];
  const b = ev["xaxis.range[1]"] ?? ev["xaxis.range"]?.[1];
  if (a && b) setRange([String(a).slice(0, 10), String(b).slice(0, 10)]);
}

function syncRanges() {
  state.syncing = true;
  const upd = state.range ? { "xaxis.range": state.range } : { "xaxis.autorange": true };
  Promise.all(["meanChart", "volChart"].map((id) => Plotly.relayout($(id), upd))).finally(() => { state.syncing = false; });
}

// ------------------------------------------------------------------ rendering: horserace
function renderCharts() {
  if (!state.run) return;
  renderSplit();
  renderChosen();
  renderSelection();
  renderMeanChart();
  renderVolChart();
}

function renderScoreViews() {
  renderBoards();
  renderHero();
  renderTiles();
  renderPair();
  renderCum();
}

function renderHero() {
  const mean = boardFor("mean"), vr = boardFor("var");
  const n = state.score.n;
  const period = `${fmtDate(state.score.period[0])} to ${fmtDate(state.score.period[1])}`;
  const verdict = (rows, metric, benchName) => {
    const best = rows.filter((r) => r.model !== BENCH).reduce((a, b) => (b[`${metric}_ratio`] < a[`${metric}_ratio`] ? b : a));
    const r = best[`${metric}_ratio`], p = best[`p_${metric}`];
    const name = LABELS[best.model] || best.model;
    const label = metric === "RMSE_var" ? "RMSE" : metric;
    // QLIKE = ln s2 + r2/s2 shifts by a constant when the units change, so its ratio is not
    // meaningful on its own: report the level drop instead of a percentage.
    const bench = rows.find((x) => x.model === BENCH);
    if (r < 1 && p < 0.1 && metric === "QLIKE") return { head: `${name} beats ${benchName}`, detail: `QLIKE falls from ${fmt(bench.QLIKE)} to ${fmt(best.QLIKE)}, DM p ${pEq(p)}${stars(p)}` };
    if (r < 1 && p < 0.1) return { head: `${name} beats ${benchName}`, detail: `${label} ${pct(r)} lower, DM p ${pEq(p)}${stars(p)}` };
    if (r < 1) return { head: `No model reliably beats ${benchName}`, detail: `Closest: ${name}, ${label} ${pct(r)} lower but DM p ${pEq(p)} (not significant)` };
    return { head: `Nothing beats ${benchName}`, detail: `Best: ${name}, still ${pct(r)} worse on ${label}` };
  };
  const m = verdict(mean, "RMSE", "a zero-return forecast"), v = verdict(vr, "QLIKE", "constant variance");
  const item = (race, x) => `<div class="eyebrow">${race} · h = ${state.h} · ${n} forecasts, ${period}</div><div class="verdict">${x.head}</div><div class="detail">${x.detail}</div>`;
  $("heroMean").innerHTML = item("Mean race", m);
  $("heroVar").innerHTML = item("Volatility race", v);
}

function renderSplit() {
  const r = state.run, d = state.data, t = T();
  const sp = r.split;
  $("splitText").textContent = `estimation ${fmtDate(sp.estimation_start)} to ${fmtDate(sp.estimation_end)} (${sp.n_estimation.toLocaleString()} days) · evaluation ${fmtDate(sp.evaluation_start)} to ${fmtDate(sp.evaluation_end)} (${sp.n_evaluation.toLocaleString()} days)`;
  const shapes = [
    { type: "rect", xref: "x", yref: "paper", x0: sp.estimation_start, x1: sp.estimation_end, y0: 0, y1: 1, fillcolor: "#8a8a8a", opacity: 0.08, line: { width: 0 } },
    { type: "rect", xref: "x", yref: "paper", x0: sp.evaluation_start, x1: sp.evaluation_end, y0: 0, y1: 1, fillcolor: t.blue, opacity: 0.12, line: { width: 0 } },
  ];
  if (state.range) shapes.push({ type: "rect", xref: "x", yref: "paper", x0: state.range[0], x1: state.range[1], y0: 0, y1: 1, fillcolor: t.blue, opacity: 0.2, line: { width: 0 } });
  const annotations = [
    { x: sp.estimation_start, y: 1, xref: "x", yref: "paper", text: "Estimation (model selection)", showarrow: false, xanchor: "left", yanchor: "top", font: { size: 11, color: t.muted } },
    { x: sp.evaluation_start, y: 1, xref: "x", yref: "paper", text: "Evaluation", showarrow: false, xanchor: "left", yanchor: "top", font: { size: 11, color: t.blue } },
  ];
  Plotly.react($("splitChart"), [{ x: d.date, y: d.gld, type: "scatter", mode: "lines", line: { color: t.ink, width: 1.2 }, name: "GLD", hovertemplate: "%{y:.2f} USD<extra></extra>" }],
    baseLayout({ shapes, annotations, showlegend: false, margin: { l: 56, r: 16, t: 6, b: 28 }, yaxis: { ...baseLayout().yaxis, title: { text: "GLD, USD" } } }), PLOT_CONFIG);
}

function renderChosen() {
  const c = state.run.chosen, cfg = state.run.config;
  $("chosen").innerHTML = [
    `OLS regressors: <b>${c.ols_regressors.join(", ")}</b>`,
    `ARIMA: <b>(${c.arima_order.join(",")})</b>`,
    `ARIMA_alt: <b>(${c.arima_alt_order.join(",")})</b>`,
    `Volatility: <b>${c.garch_model}</b>`,
    `Scheme: <b>${cfg.scheme}${cfg.scheme === "rolling" ? `, window ${state.run.split.window}` : ""}</b>`,
    `Re-estimated every <b>${cfg.refit_every}</b> day${cfg.refit_every > 1 ? "s" : ""}`,
  ].map((s) => `<span class="pill">${s}</span>`).join("");
}

function boardFor(race) {
  return state.score[race];
}

function boardHtml(rows, race) {
  const mets = METRICS[race];
  const best = {};
  for (const m of mets) {
    const cand = rows.filter((r) => r.model !== BENCH);
    best[m.name] = cand.reduce((a, b) => (b[`${m.name}_ratio`] < a[`${m.name}_ratio`] ? b : a)).model;
  }
  const head = (name) => { const label = name.replace("_var", " (var)"); return `${label} ${tip(TIPS[label])}`; };
  const headers = ["Model", ...mets.flatMap((m) => [head(m.name), `Ratio ${tip(TIPS.Ratio)}`, `DM ${tip(TIPS.DM)}`, `p ${tip(TIPS.p)}`])];
  const body = rows.map((r) => [swatch(r.model), ...mets.flatMap((m) => {
    const ratio = r[`${m.name}_ratio`], p = r[`p_${m.name}`];
    const cls = r.model === BENCH ? "" : p < 0.1 ? (ratio < 1 ? "good" : "bad") : "";
    return [fmt(r[m.name]), { v: ratioCell(ratio, best[m.name] === r.model && ratio < 1), cls, title: "loss divided by the benchmark's loss" },
            fmt(r[`DM_${m.name}`], 2), r.model === BENCH ? "–" : `${fmtP(p)}${stars(p)}`];
  })]);
  return table(headers, body, (i) => (rows[i].model === BENCH ? "bench" : ""));
}

function renderBoards() {
  for (const [race, el] of [["mean", "boardMean"], ["var", "boardVar"]]) {
    const rows = boardFor(race);
    $(el).innerHTML = boardHtml(rows, race)
      + `<p class="muted small" style="margin-top:6px">n = ${rows[0].n} forecasts. Ratio below 1 beats the benchmark; green or red when the DM test rejects equal accuracy at 10%. BEST marks the lowest ratio when it beats the benchmark.</p>`;
  }
}

function renderTiles() {
  const mean = boardFor("mean").filter((r) => r.model !== BENCH);
  const vr = boardFor("var").filter((r) => r.model !== BENCH);
  const bestMean = mean.reduce((a, b) => (b.RMSE_ratio < a.RMSE_ratio ? b : a));
  const ols = mean.find((r) => r.model === "OLS");
  const garch = vr.find((r) => r.model === "GARCH");
  const bestVar = vr.reduce((a, b) => (b.QLIKE_ratio < a.QLIKE_ratio ? b : a));
  const tile = (label, value, note) => `<div class="tile"><div class="label">${label}</div><div class="value">${value}</div><div class="note">${note}</div></div>`;
  $("tiles").innerHTML = [
    tile(`Best mean model, h = ${state.h}`, `${bestMean.model}`, `RMSE ratio ${fmt(bestMean.RMSE_ratio)}, DM p ${pEq(bestMean.p_RMSE)}`),
    tile("OLS RMSE vs zero forecast", fmt(ols.RMSE_ratio), `DM p ${pEq(ols.p_RMSE)} ${ols.p_RMSE < 0.1 ? (ols.RMSE_ratio < 1 ? "(significantly better)" : "(significantly worse)") : "(no significant difference)"}`),
    tile("GARCH QLIKE vs constant variance", fmt(garch.QLIKE_ratio), `DM p ${pEq(garch.p_QLIKE)} ${garch.p_QLIKE < 0.1 && garch.QLIKE_ratio < 1 ? "(significantly better)" : ""}`),
    tile(`Best variance model, h = ${state.h}`, bestVar.model, `QLIKE ratio ${fmt(bestVar.QLIKE_ratio)}, DM p ${pEq(bestVar.p_QLIKE)}`),
  ].join("");
}

function fillPairSelects() {
  const models = $("pairRace").value === "mean" ? MEAN_MODELS : VAR_MODELS;
  const opts = models.map((m) => `<option value="${m}">${m}</option>`).join("");
  $("pairA").innerHTML = opts;
  $("pairB").innerHTML = opts;
  $("pairA").value = $("pairRace").value === "mean" ? "OLS" : "GARCH";
  $("pairB").value = $("pairRace").value === "mean" ? "ARIMA" : "RW22";
}

let pairSeq = 0;
async function renderPair() {
  if (!state.run) return;
  const race = $("pairRace").value, a = $("pairA").value, b = $("pairB").value;
  if (a === b) { $("pairOut").innerHTML = `<p class="muted">Pick two different models.</p>`; return; }
  const seq = ++pairSeq;
  const q = { key: state.runKey, h: state.h, race, a, b };
  if (state.range) { q.from = state.range[0]; q.to = state.range[1]; }
  let res;
  try { res = await getJson("/api/dm", q); } catch (e) { $("pairOut").innerHTML = `<div class="error">${e.message}</div>`; return; }
  if (seq !== pairSeq) return;
  $("pairOut").innerHTML = table(["Loss", "Mean loss difference (A − B)", "DM statistic", "p-value", "HAC lags", "n", "Verdict"],
    res.map((r) => [LOSS_LABEL[r.loss] || r.loss, fmt(r.mean_diff, 5), fmt(r.dm_stat, 3), `${fmtP(r.p_value)}${stars(r.p_value)}`, r.hac_lags, r.n,
      r.p_value < 0.05 ? `<b>${r.dm_stat < 0 ? a : b}</b> more accurate (5%)` : r.p_value < 0.1 ? `${r.dm_stat < 0 ? a : b} more accurate (10% only)` : "No significant difference"]));
}

function timeLayout(ytitle, extra = {}) {
  const l = baseLayout(extra);
  l.yaxis = { ...l.yaxis, ...(extra.yaxis || {}), title: { text: ytitle } };
  if (state.range) l.xaxis = { ...l.xaxis, range: state.range };
  return l;
}

const MEAN_NOTES = {
  split: "Top: the realised daily return. Bottom: the forecasts on their own scale, which is far narrower; the dotted line is the zero-return benchmark.",
  cum: "Running sum of the realised return (dark line) against running sums of each model's forecasts. A model that tracks the dark line captured gold's drift.",
  all: "Everything on the realised-return scale: the forecasts hug zero next to the daily noise, which is why the zero forecast is so hard to beat.",
};

function renderMeanChart() {
  const f = fc("mean"), t = T(), v = state.meanView;
  $("meanViewNote").textContent = MEAN_NOTES[v];
  const models = ["HistMean", "ARIMA_alt", "ARIMA", "OLS"];
  const line = (m) => ({ color: col(m), width: 2, dash: m === "ARIMA" ? "dash" : "solid" });
  const naive = (axis, y = 0) => ({ x: [f.target_date[0], f.target_date.at(-1)], y: [y, y], name: "Naive (0)", type: "scatter", mode: "lines", yaxis: axis, line: { color: col("Naive"), width: 1.5, dash: "dot" }, hoverinfo: "skip" });
  let traces, layout;
  if (v === "split") {
    traces = [{ x: f.target_date, y: f.actual, name: "Realised return", type: "scatter", mode: "lines", yaxis: "y", line: { color: t.realised, width: 1 }, hovertemplate: "%{y:.3f}%" }];
    for (const m of models) traces.push({ x: f.target_date, y: f[m], name: m, type: "scatter", mode: "lines", yaxis: "y2", line: line(m), hovertemplate: "%{y:.4f}%" });
    traces.push(naive("y2"));
    layout = timeLayout("Realised (%)", { yaxis: { domain: [0.58, 1] } });
    layout.yaxis2 = { ...baseLayout().yaxis, domain: [0, 0.5], anchor: "x", title: { text: "Forecast (%)" } };
    layout.xaxis = { ...layout.xaxis, anchor: "y2" };
  } else if (v === "cum") {
    const cum = (arr) => { let s = 0; return arr.map((x) => (s += x)); };
    traces = [{ x: f.target_date, y: cum(f.actual), name: "Realised (cumulative)", type: "scatter", mode: "lines", line: { color: t.ink, width: 2 }, hovertemplate: "%{y:.2f}%" }];
    for (const m of models) traces.push({ x: f.target_date, y: cum(f[m]), name: m, type: "scatter", mode: "lines", line: line(m), hovertemplate: "%{y:.2f}%" });
    traces.push(naive("y"));
    layout = timeLayout("Cumulative return (%)");
  } else {
    traces = [{ x: f.target_date, y: f.actual, name: "Realised return", type: "scatter", mode: "lines", line: { color: t.realised, width: 1 }, hovertemplate: "%{y:.3f}%" }];
    for (const m of models) traces.push({ x: f.target_date, y: f[m], name: m, type: "scatter", mode: "lines", line: line(m), hovertemplate: "%{y:.4f}%" });
    traces.push(naive("y"));
    layout = timeLayout("Return (%)");
  }
  Plotly.react($("meanChart"), traces, layout, PLOT_CONFIG);
  bindZoom("meanChart");
}

function renderVolChart() {
  const f = fc("var");
  const traces = [{ x: f.target_date, y: f.actual.map(Math.abs), name: "|Realised return|", type: "scatter", mode: "lines", line: { color: T().realised, width: 1 }, hovertemplate: "%{y:.3f}%" }];
  for (const m of ["Naive", "RW22", "GARCH"]) {
    traces.push({ x: f.target_date, y: f[m].map(Math.sqrt), name: `${m} σ`, type: "scatter", mode: "lines",
                  line: { color: col(m), width: 2, dash: m === "Naive" ? "dot" : "solid" }, hovertemplate: "%{y:.3f}%" });
  }
  Plotly.react($("volChart"), traces, timeLayout("Daily volatility (%)"), PLOT_CONFIG);
  bindZoom("volChart");
}

function renderCum() {
  if (!state.score) return;
  const x = state.score.cum.x;
  for (const [race, el, loss, models] of [["mean", "cumMean", state.cumMeanLoss, MEAN_MODELS], ["var", "cumVar", state.cumVarLoss, VAR_MODELS]]) {
    const traces = models.filter((m) => m !== BENCH).map((m) => ({
      x, y: state.score.cum[race][loss][m], name: m, type: "scatter", mode: "lines",
      line: { color: col(m), width: 2, dash: m === "ARIMA" ? "dash" : "solid" }, hovertemplate: "%{y:.3f}",
    }));
    const l = baseLayout({ shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: "#8a8a8a", width: 1 } }] });
    l.yaxis = { ...l.yaxis, title: { text: race === "mean" ? (loss === "SE" ? "Cumulative ΔSE (%²)" : "Cumulative ΔAE (%)") : (loss === "QLIKE" ? "Cumulative ΔQLIKE" : "Cumulative ΔSE (%⁴)") } };
    Plotly.react($(el), traces, l, PLOT_CONFIG);
  }
}

const zoomBound = new Set();
function bindZoom(id) {
  if (zoomBound.has(id)) return;
  zoomBound.add(id);
  $(id).on("plotly_relayout", onZoom);
}

function renderSelection() {
  const s = state.run.selection;
  const olsMin = Math.min(...s.ols.map((r) => r.aic));
  $("selOls").innerHTML = table(["Specification", "AIC", "ΔAIC", "Adj. R²"],
    s.ols.map((r) => [r.spec, fmt(r.aic, 1), fmt(r.aic - olsMin, 2), fmt(r.adj_r2, 5)]), (i) => (s.ols[i].selected ? "sel" : ""));
  const gMin = Math.min(...s.garch.map((r) => r.aic));
  $("selGarch").innerHTML = table(["Variant", "AIC", "ΔAIC"],
    s.garch.map((r) => [r.model, fmt(r.aic, 1), fmt(r.aic - gMin, 2)]), (i) => (s.garch[i].selected ? "sel" : ""));
  const aMin = Math.min(...s.arima.filter((r) => r.aic != null).map((r) => r.aic));
  const z = [0, 1, 2, 3].map((p) => [0, 1, 2, 3].map((q) => { const r = s.arima.find((x) => x.p === p && x.q === q); return r && r.aic != null ? r.aic - aMin : null; }));
  // sequential blue: the best (lowest) order is the strongest cell
  const scale = isDark() ? [[0, "#338ced"], [0.3, "#1f4a78"], [1, "#1d2530"]] : [[0, "#6aabf1"], [0.3, "#b5d6f8"], [1, "#f3f8fe"]];
  Plotly.react($("selArima"), [{
    z, x: ["q=0", "q=1", "q=2", "q=3"], y: ["p=0", "p=1", "p=2", "p=3"], type: "heatmap",
    colorscale: scale, showscale: false, xgap: 2, ygap: 2,
    text: z.map((row) => row.map((v) => (v == null ? "" : v.toFixed(1)))), texttemplate: "%{text}", textfont: { color: T().ink },
    hovertemplate: "%{y}, %{x}: ΔAIC %{z:.2f}<extra></extra>",
  }], baseLayout({ margin: { l: 44, r: 8, t: 4, b: 28 }, hovermode: "closest", yaxis: { autorange: "reversed" } }), PLOT_CONFIG);
}

function downloadBoards() {
  const lines = [];
  for (const race of ["mean", "var"]) {
    const rows = boardFor(race);
    const cols = Object.keys(rows[1]);
    lines.push(cols.join(","));
    for (const r of rows) lines.push(cols.map((c) => r[c] ?? "").join(","));
  }
  download(`scoreboards_h${state.h}_${state.runKey}${state.range ? "_" + state.range.join("_") : ""}.csv`, lines.join("\n"));
}

// ------------------------------------------------------------------ compare tab
function fillCompareSelects() {
  const a = $("cmpA"), b = $("cmpB");
  const prevA = a.value, prevB = b.value;
  const groups = [];
  for (const scheme of ["rolling", "expanding"]) for (const refit of [1, 5, 22]) {
    const rs = state.meta.runs.filter((r) => r.config.scheme === scheme && r.config.refit_every === refit);
    if (rs.length) groups.push(`<optgroup label="${scheme}, re-estimated every ${refit === 1 ? "day" : refit + " days"}">${rs.map((r) => `<option value="${r.key}">${r.config.n_eval.toLocaleString()} evaluation days, ${scheme}, refit ${refit}d</option>`).join("")}</optgroup>`);
  }
  const opts = groups.join("");
  a.innerHTML = opts;
  b.innerHTML = opts;
  const keys = state.meta.runs.map((r) => r.key);
  a.value = keys.includes(prevA) ? prevA : (state.runKey || keys[0]);
  b.value = keys.includes(prevB) && prevB !== a.value ? prevB : (keys.find((k) => k !== a.value) || keys[0]);
}

function setupCompare() {
  const pick = () => { state.cmpTouched = true; renderCompare(); };
  $("cmpA").addEventListener("change", pick);
  $("cmpB").addEventListener("change", pick);
  segmented("cmpH", (v) => { state.cmpH = v; renderCompare(); });
}

async function renderCompare() {
  if (!state.meta.runs.length) return;
  if (!state.cmpTouched && state.runKey) {
    // start from the run on the Horserace tab against its nearest alternative
    $("cmpA").value = state.runKey;
    // B: the same run with the other scheme
    const c = state.run.config;
    const other = findRun({ ...c, scheme: c.scheme === "rolling" ? "expanding" : "rolling" });
    $("cmpB").value = other ? other.key : (state.meta.runs.find((r) => r.key !== state.runKey)?.key || state.runKey);
  }
  const keys = [$("cmpA").value, $("cmpB").value];
  const h = state.cmpH, t = T();
  const runs = keys.map((k) => state.meta.runs.find((r) => r.key === k));
  let boards;
  try { boards = await Promise.all(keys.map((key) => getJson("/api/score", { key, h }))); }
  catch (e) { $("cmpBoards").innerHTML = `<div class="error">${e.message}</div>`; return; }
  const cats = [], vals = [[], []], ps = [[], []];
  for (const race of ["mean", "var"]) {
    for (const m of METRICS[race]) {
      for (const model of (race === "mean" ? MEAN_MODELS : VAR_MODELS).filter((x) => x !== BENCH)) {
        cats.push(`${model}<br>${m.name.replace("_var", " (var)")}`);
        boards.forEach((bd, i) => { const r = bd[race].find((x) => x.model === model); vals[i].push(r[`${m.name}_ratio`]); ps[i].push(r[`p_${m.name}`]); });
      }
    }
  }
  const short = (r) => `${r.config.n_eval} days, ${r.config.scheme}, refit ${r.config.refit_every}d`;
  const names = keys.map((k, i) => `${i === 0 ? "A" : "B"}: ${short(state.meta.runs.find((r) => r.key === k))}`);
  const traces = [0, 1].map((i) => ({
    type: "bar", name: names[i], x: cats, y: vals[i].map((v) => v - 1), base: 1,
    marker: { color: i === 0 ? t.blue : t.orange }, customdata: vals[i].map((v, j) => [v, fmtP(ps[i][j])]),
    hovertemplate: "ratio %{customdata[0]:.4f}, DM p = %{customdata[1]}<extra>" + (i === 0 ? "A" : "B") + "</extra>",
  }));
  const l = baseLayout({ barmode: "group", bargap: 0.3, bargroupgap: 0.08, hovermode: "closest", margin: { l: 56, r: 16, t: 50, b: 56 },
    shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 1, y1: 1, line: { color: t.muted, width: 1, dash: "dot" } }] });
  l.yaxis = { ...l.yaxis, title: { text: "Loss ratio vs benchmark" } };
  l.legend = { ...l.legend, y: 1.04 };
  Plotly.react($("cmpChart"), traces, l, PLOT_CONFIG);
  $("cmpBoards").innerHTML = runs.map((run, i) => {
    const bd = boards[i];
    return `<div class="card"><div class="card-head"><h3>${names[i]}</h3><span class="muted">${fmtDate(run.split.evaluation_start)} to ${fmtDate(run.split.evaluation_end)} · OLS ${run.chosen.ols_spec}, ARIMA(${run.chosen.arima_order.join(",")}), ${run.chosen.garch_model}</span></div>
      <h4>Mean race</h4><div class="tablewrap">${boardHtml(bd.mean, "mean")}</div>
      <h4 class="mt">Volatility race</h4><div class="tablewrap">${boardHtml(bd.var, "var")}</div></div>`;
  }).join("");
}

// ------------------------------------------------------------------ data tab
const SERIES = [
  { key: "gld", ret: "r_gld", label: "GLD (SPDR Gold Shares), USD", kind: "return" },
  { key: "gold_fut", ret: "r_gold_fut", label: "Gold futures GC=F, USD/oz", kind: "return" },
  { key: "dxy", ret: "r_dxy", label: "US Dollar Index (DXY)", kind: "return" },
  { key: "vix", ret: "r_vix", label: "VIX", kind: "return" },
  { key: "brent", ret: "r_brent", label: "Brent front-month, USD/bbl", kind: "return" },
  { key: "real10y", ret: "d_real10y", label: "10y TIPS real yield, %", kind: "diff" },
  { key: "nom10y", ret: "d_nom10y", label: "10y Treasury yield, %", kind: "diff" },
  { key: "breakeven10y", ret: "d_breakeven10y", label: "10y breakeven inflation, %", kind: "diff" },
];
let dataRendered = false;
function renderData() {
  const sel = $("dataSeries");
  if (!dataRendered) {
    sel.innerHTML = SERIES.map((s) => `<option value="${s.key}">${s.label}</option>`).join("");
    sel.addEventListener("change", drawData);
    $("dataLog").addEventListener("change", drawData);
    dataRendered = true;
  }
  drawData();
}

let dataSeq = 0;
async function drawData() {
  const seq = ++dataSeq;
  let d;
  try { d = await getSeries($("dataSeries").value); } catch (e) { $("dataStats").innerHTML = `<div class="error">${e.message}</div>`; return; }
  if (seq !== dataSeq) return;
  const t = T();
  const unit = d.kind === "return" ? "Return (%)" : "Change (percentage points)";
  $("dataLevelTitle").textContent = d.label;
  $("dataRetTitle").textContent = d.kind === "return" ? "Daily log return, %" : "Daily change, percentage points";
  const shapes = state.run ? [{ type: "rect", xref: "x", yref: "paper", x0: state.run.split.evaluation_start, x1: state.run.split.evaluation_end, y0: 0, y1: 1, fillcolor: t.blue, opacity: 0.1, line: { width: 0 } }] : [];
  const l1 = baseLayout({ shapes, showlegend: false });
  l1.yaxis = { ...l1.yaxis, type: $("dataLog").checked ? "log" : "linear" };
  Plotly.react($("dataLevel"), [{ x: d.date, y: d.level, type: "scatter", mode: "lines", line: { color: t.ink, width: 1.2 }, hovertemplate: "%{y:.3f}<extra></extra>" }], l1, PLOT_CONFIG);
  const l2 = baseLayout({ shapes, showlegend: false });
  l2.yaxis = { ...l2.yaxis, title: { text: unit } };
  Plotly.react($("dataRet"), [{ x: d.date, y: d.change, type: "scatter", mode: "lines", line: { color: t.blue, width: 0.8 }, hovertemplate: "%{y:.3f}<extra></extra>" }], l2, PLOT_CONFIG);
  Plotly.react($("dataVol"), [{ x: d.date, y: d.vol, type: "scatter", mode: "lines", line: { color: t.orange, width: 1.2 }, hovertemplate: "%{y:.1f}%<extra></extra>" }],
    baseLayout({ shapes, showlegend: false, yaxis: { ...baseLayout().yaxis, title: { text: "Annualised volatility (%)" } } }), PLOT_CONFIG);
  const st = d.stats;
  $("dataStats").innerHTML = table(["Statistic", "Value"], [["Observations", st.n.toLocaleString()], ["Mean", fmt(st.mean)], ["Standard deviation", fmt(st.sd)],
    ["Skewness", fmt(st.skew, 3)], ["Kurtosis", fmt(st.kurt, 2)], ["Minimum", fmt(st.min, 3)], ["Maximum", fmt(st.max, 3)]]);
}

// ------------------------------------------------------------------ model lab
const lab = { model: "ols", result: null, touched: false, timer: null };

function labDefaultSample() {
  $("labStart").value = state.meta.start;
  $("labEnd").value = state.run ? state.run.split.estimation_end : state.meta.end;
}

function setupLab() {
  segmented("labModel", (v) => {
    lab.model = v;
    $("labOls").hidden = v !== "ols"; $("labArima").hidden = v !== "arima"; $("labGarch").hidden = v !== "garch";
    labFit();
  });
  for (const id of ["labSpec", "labH", "labP", "labQ", "labVariant", "labStart", "labEnd"]) {
    $(id).addEventListener("change", () => { lab.touched = true; clearTimeout(lab.timer); lab.timer = setTimeout(labFit, 300); });
  }
  $("labFit").addEventListener("click", labFit);
  $("labCancel").addEventListener("click", () => {
    labSeq++;
    labCancel();
    $("labStatus").textContent = "Cancelled.";
    $("labFit").disabled = false;
    $("labCancel").hidden = true;
    document.querySelector("#tab-lab .results").classList.remove("loading");
  });
  $("labPresets").innerHTML = `<button data-s="est">Estimation window</button><button data-s="full">Full sample</button><button data-s="3y">Last 3 years</button><button data-s="pre">2010 to 2019</button>`;
  $("labPresets").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    lab.touched = true;
    const end = state.meta.end;
    if (b.dataset.s === "est") labDefaultSample();
    if (b.dataset.s === "full") { $("labStart").value = state.meta.start; $("labEnd").value = end; }
    if (b.dataset.s === "3y") { $("labStart").value = `${Number(end.slice(0, 4)) - 3}${end.slice(4)}`; $("labEnd").value = end; }
    if (b.dataset.s === "pre") { $("labStart").value = state.meta.start; $("labEnd").value = "2019-12-31"; }
    labFit();
  });
}

/** Checks the Model lab inputs; returns the request, or throws a message for the user. */
function labRequest() {
  const iso = /^\d{4}-\d{2}-\d{2}$/;
  const start = $("labStart").value || state.meta.start, end = $("labEnd").value || state.meta.end;
  if (!iso.test(start) || !iso.test(end)) throw new Error("Pick a start and an end date.");
  if (start >= end) throw new Error("The start date must be before the end date.");
  if (start > state.meta.end || end < state.meta.start) throw new Error(`The data run from ${fmtDate(state.meta.start)} to ${fmtDate(state.meta.end)}.`);
  const d = state.meta.dates;
  const nobs = d.filter((x) => x >= start && x <= end).length;
  if (nobs < 250) throw new Error(`That sample has ${nobs} trading days; the lab needs at least 250.`);
  const req = { model: lab.model, start, end };
  if (lab.model === "ols") {
    const h = Number($("labH").value);
    if (![1, 5].includes(h)) throw new Error("The horizon must be 1 or 5.");
    if (!["market", "market+real", "market+real+breakeven", "market+nominal"].includes($("labSpec").value)) throw new Error("Unknown regressor set.");
    Object.assign(req, { spec: $("labSpec").value, h });
  }
  if (lab.model === "arima") {
    const p = Number($("labP").value), q = Number($("labQ").value);
    if (![p, q].every((v) => Number.isInteger(v) && v >= 0 && v <= 3)) throw new Error("p and q must be whole numbers from 0 to 3.");
    Object.assign(req, { p, q });
  }
  if (lab.model === "garch") {
    const v = $("labVariant").value;
    if (!["GARCH(1,1)-normal", "GARCH(1,1)-t", "GJR-GARCH(1,1)-normal", "GJR-GARCH(1,1)-t"].includes(v)) throw new Error("Unknown GARCH variant.");
    Object.assign(req, { variant: v });
  }
  return req;
}

let labAbort = null;
function labCancel() {
  if (!labAbort) return;
  labAbort.abort();
  labAbort = null;
}

let labSeq = 0;
async function labFit() {
  let req;
  $("labError").hidden = true;
  try { req = labRequest(); } catch (e) {
    $("labError").textContent = e.message;
    $("labError").hidden = false;
    return;
  }
  labCancel(); // a newer request replaces one still running
  const seq = ++labSeq;
  $("labStatus").textContent = "Estimating…";
  $("labFit").disabled = true;
  $("labCancel").hidden = false;
  const results = document.querySelector("#tab-lab .results");
  if (!lab.result) results.classList.add("loading");
  const t = performance.now();
  try {
    labAbort = new AbortController();
    const r = await getJson("/api/lab", req, labAbort.signal);
    if (seq !== labSeq) return;
    lab.result = r;
    $("labStatus").textContent = `Estimated on ${r.nobs.toLocaleString()} observations, ${fmtDate(r.start)} to ${fmtDate(r.end)}, in ${((performance.now() - t) / 1000).toFixed(1)} s.`;
    renderLab(r);
  } catch (e) {
    if (seq !== labSeq) return;
    $("labError").textContent = e.name === "AbortError" ? "Cancelled." : e.message;
    $("labError").hidden = false;
    $("labStatus").textContent = "";
  }
  results.classList.remove("loading");
  $("labFit").disabled = false;
  $("labCancel").hidden = true;
}

function acfChart(el, acf, n) {
  const band = 1.96 / Math.sqrt(n);
  const lags = acf.map((_, i) => i).slice(1);
  Plotly.react($(el), [{ x: lags, y: acf.slice(1), type: "bar", marker: { color: T().blue }, width: 0.5, hovertemplate: "lag %{x}: %{y:.3f}<extra></extra>" }],
    baseLayout({ showlegend: false, hovermode: "closest", xaxis: { ...baseLayout().xaxis, title: { text: "Lag (days)" }, dtick: 2 },
      yaxis: { ...baseLayout().yaxis, title: { text: "Autocorrelation" } },
      shapes: [band, -band].map((b) => ({ type: "line", xref: "paper", x0: 0, x1: 1, y0: b, y1: b, line: { color: T().red, width: 1, dash: "dot" } })) }), PLOT_CONFIG);
}

function renderLab(r) {
  const t = T();
  const tile = (label, value, note = "") => `<div class="tile"><div class="label">${label}</div><div class="value">${value}</div><div class="note">${note}</div></div>`;
  const lbNote = (lb) => `Ljung-Box Q(10) p ${pEq(lb.p10)}, Q(20) p ${pEq(lb.p20)}`;
  const tiles = [tile("Observations", r.nobs.toLocaleString()), tile("AIC", fmt(r.aic, 1)), tile("BIC", fmt(r.bic, 1))];
  if (r.model === "ols") tiles.push(tile("R²", fmt(r.r2, 5), `adj. ${fmt(r.adj_r2, 5)}; F-test p ${pEq(r.f_pvalue)}`), tile("Residual diagnostics", fmtP(r.ljung_box.p10), lbNote(r.ljung_box) + `; ARCH-LM p ${pEq(r.arch_lm_p)}`));
  if (r.model === "arima") tiles.push(tile("Log-likelihood", fmt(r.loglik, 1)), tile("Residual diagnostics", fmtP(r.ljung_box.p10), lbNote(r.ljung_box) + `; ARCH-LM p ${pEq(r.arch_lm_p)}`));
  if (r.model === "garch") tiles.push(tile("Persistence α + β + γ/2", fmt(r.persistence, 4), r.half_life ? `shock half-life ${r.half_life.toFixed(1)} days` : "not stationary"),
    tile("Unconditional volatility", r.unconditional_var ? `${Math.sqrt(r.unconditional_var).toFixed(3)}%` : "–", r.unconditional_var ? `daily; ${(Math.sqrt(r.unconditional_var * 252)).toFixed(1)}% annualised` : ""),
    tile("Squared std. residuals", fmtP(r.ljung_box_sq.p10), lbNote(r.ljung_box_sq)));
  $("labTiles").innerHTML = tiles.join("");
  $("labSeNote").textContent = r.model === "ols" ? `Newey-West (HAC) standard errors, ${r.hac_lags} lags; regressors in % or percentage points` : r.model === "garch" ? "Robust (QML) standard errors; returns in %" : "Standard errors from the observed information matrix; returns in %";
  $("labParams").innerHTML = table(["Parameter", "Estimate", "Std. error", "t", "p-value"],
    r.params.map((p) => [p.name, fmt(p.coef, 5), fmt(p.se, 5), fmt(p.t, 2), `${fmtP(p.p)}${stars(p.p)}`]));

  const s = r.series;
  if (r.model === "ols") {
    $("labC1Title").textContent = "Coefficients with 95% confidence intervals (constant excluded)";
    const ps = r.params.filter((p) => p.name !== "const");
    Plotly.react($("labChart1"), [{ x: ps.map((p) => p.coef), y: ps.map((p) => p.name), type: "scatter", mode: "markers",
      marker: { color: t.blue, size: 9 }, error_x: { type: "data", array: ps.map((p) => 1.96 * p.se), color: t.blue, thickness: 2 },
      hovertemplate: "%{y}: %{x:.4f}<extra></extra>" }],
      baseLayout({ showlegend: false, hovermode: "closest", margin: { l: 90, r: 16, t: 10, b: 36 },
        shapes: [{ type: "line", yref: "paper", y0: 0, y1: 1, x0: 0, x1: 0, line: { color: "#8a8a8a", width: 1 } }] }), PLOT_CONFIG);
    $("labC2Title").textContent = "Autocorrelation of the residuals";
    acfChart("labChart2", r.acf, r.nobs);
    $("labC3Title").textContent = `Fitted values against realised returns (h = ${r.h})`;
    Plotly.react($("labChart3"), [
      { x: s.date, y: s.actual, name: "Realised return", type: "scatter", mode: "lines", line: { color: t.realised, width: 1 } },
      { x: s.date, y: s.fitted, name: "Fitted", type: "scatter", mode: "lines", line: { color: t.blue, width: 1.5 } }],
      baseLayout({ yaxis: { ...baseLayout().yaxis, title: { text: "Return (%)" } } }), PLOT_CONFIG);
  } else if (r.model === "arima") {
    $("labC1Title").textContent = "Autocorrelation of the residuals";
    acfChart("labChart1", r.acf, r.nobs);
    $("labC2Title").textContent = "Mean forecast from the end of the sample, 1 to 22 days ahead";
    Plotly.react($("labChart2"), [{ x: r.forecast.h, y: r.forecast.mean, type: "scatter", mode: "lines+markers", line: { color: t.orange, width: 2 }, marker: { size: 8 }, hovertemplate: "h = %{x}: %{y:.4f}%<extra></extra>" }],
      baseLayout({ showlegend: false, hovermode: "closest", xaxis: { ...baseLayout().xaxis, title: { text: "Horizon (days)" } }, yaxis: { ...baseLayout().yaxis, title: { text: "Forecast return (%)" } } }), PLOT_CONFIG);
    $("labC3Title").textContent = `ARIMA(${r.order.join(",")}) one-step fitted values against realised returns`;
    Plotly.react($("labChart3"), [
      { x: s.date, y: s.actual, name: "Realised return", type: "scatter", mode: "lines", line: { color: t.realised, width: 1 } },
      { x: s.date, y: s.fitted, name: "Fitted", type: "scatter", mode: "lines", line: { color: t.orange, width: 1.5 } }],
      baseLayout({ yaxis: { ...baseLayout().yaxis, title: { text: "Return (%)" } } }), PLOT_CONFIG);
  } else {
    $("labC1Title").textContent = "News impact curve: next-day variance against today's shock";
    Plotly.react($("labChart1"), [{ x: r.news_impact.eps, y: r.news_impact.sigma2, type: "scatter", mode: "lines", line: { color: t.blue, width: 2 }, hovertemplate: "shock %{x:.2f}%: σ² %{y:.3f}<extra></extra>" }],
      baseLayout({ showlegend: false, hovermode: "closest", xaxis: { ...baseLayout().xaxis, title: { text: "Shock ε (%)" } }, yaxis: { ...baseLayout().yaxis, title: { text: "σ² next day (%²)" } } }), PLOT_CONFIG);
    $("labC2Title").textContent = "Volatility forecast from the end of the sample, 1 to 22 days ahead";
    const uncond = r.unconditional_var ? Math.sqrt(r.unconditional_var) : null;
    Plotly.react($("labChart2"), [{ x: r.forecast.h, y: r.forecast.variance.map(Math.sqrt), type: "scatter", mode: "lines+markers", line: { color: t.blue, width: 2 }, marker: { size: 8 }, name: "σ forecast", hovertemplate: "h = %{x}: %{y:.3f}%<extra></extra>" }],
      baseLayout({ showlegend: false, hovermode: "closest", xaxis: { ...baseLayout().xaxis, title: { text: "Horizon (days)" } }, yaxis: { ...baseLayout().yaxis, title: { text: "σ (daily %)" } },
        shapes: uncond ? [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: uncond, y1: uncond, line: { color: "#8a8a8a", dash: "dot", width: 1 } }] : [],
        annotations: uncond ? [{ xref: "paper", x: 1, y: uncond, text: "unconditional σ", showarrow: false, xanchor: "right", yanchor: "bottom", font: { size: 11, color: t.muted } }] : [] }), PLOT_CONFIG);
    $("labC3Title").textContent = `${r.variant}: conditional volatility against the absolute return`;
    Plotly.react($("labChart3"), [
      { x: s.date, y: s.abs_return, name: "|Return|", type: "scatter", mode: "lines", line: { color: t.realised, width: 1 } },
      { x: s.date, y: s.sigma, name: "Conditional σ", type: "scatter", mode: "lines", line: { color: t.blue, width: 1.5 } }],
      baseLayout({ yaxis: { ...baseLayout().yaxis, title: { text: "Daily %" } } }), PLOT_CONFIG);
  }
}

// ------------------------------------------------------------------ start
async function init() {
  document.querySelector("#tab-race .results").classList.add("loading");
  const [meta, gld] = await Promise.all([getJson("/api/meta"), getSeries("gld")]);
  state.meta = meta;
  state.data = { date: gld.date, gld: gld.level };
  state.gldDates = meta.dates;
  if (!meta.runs.length) throw new Error("no precomputed runs found");
  state.grid = [...new Set(meta.runs.map((r) => r.config.n_eval))].sort((a, b) => a - b);
  const twenty = Math.round(meta.n_obs * 0.2);
  state.settings.n_eval = state.grid.includes(twenty) ? twenty : state.grid[Math.floor(state.grid.length / 2)];

  const url = readUrl();
  // on a phone the sidebar sits above the results: fold the long settings section away
  if (matchMedia("(max-width: 900px)").matches) $("sectRun").open = false;
  setupControls();
  setupLab();
  setupCompare();
  setupTheme();
  setupShare();
  setupTips();
  setupTour();
  labDefaultSample();
  fillCompareSelects();
  if (url.h) { state.h = url.h; setSeg("horizon", url.h); }
  if (url.settings) Object.assign(state.settings, url.settings);
  state.pendingRange = url.range || null;

  const run = findRun(state.settings) || state.meta.runs[0];
  Object.assign(state.settings, { n_eval: run.config.n_eval, scheme: run.config.scheme, refit_every: run.config.refit_every });
  applySettingsUi();
  updateSettingsUi();
  await loadRun(run.key);
  if (url.tab && url.tab !== "race") activateTab(url.tab);
  let seen = false;
  try { seen = !!localStorage.getItem("tourDone"); } catch { seen = true; }
  if (!url.any && !seen) setTimeout(startTour, 700);
}

init().catch((e) => {
  document.querySelector("#tab-race .results").classList.remove("loading");
  showRunError(`Could not load the data: ${e.message}`);
});
