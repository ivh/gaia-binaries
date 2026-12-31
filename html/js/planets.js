// Overview of the DR4 planet candidates (data: scripts/planet_site.py).
import { fmt, esc, css, initTheme, initSearch, plotLayoutBase } from "./common.js";
import { planetMeta, planetTable, VERDICT, verdictColour } from "./planet.js";
import { initTabs } from "./tabs.js";

initSearch();
const [M, T] = await Promise.all([planetMeta(), planetTable()]);
const N = M.n, IDS = M.verdicts.map(v => v.id), R = M.rules, n = x => x.toLocaleString("en").replaceAll(",", " ");
const COLS = {
  g: ["G", 2, "Gaia G magnitude"], bp_rp: ["BP−RP", 2, "Gaia colour"], period_yr: ["P [yr]", 2, "period of the DR4 orbit"], eccentricity: ["e", 2, "eccentricity of the DR4 orbit"],
  expected: ["expected [mas]", 1, "largest separation on the sky expected for two similar stars"], size: ["fitted [mas]", 1, "largest separation of the best fit on the DR4 orbit; means nothing without a signal"],
  gain: ["gain", 2, "improvement of χ² over a single star, per window"], rank: ["rank", 2, "fraction of the 18 turned or shifted orbits that fit as well"], mass: ["M [M☉]", 2, "total mass from the relative orbit"],
};
const RANGES = { g: "G [mag]", bp_rp: "BP−RP [mag]", abs_g: "M_G [mag]", expected: "expected size [mas]", size: "fitted size [mas], with a signal", gain: "gain in χ² per window", period_yr: "DR4 period [yr]", eccentricity: "DR4 eccentricity" };
const DEFAULT = () => ({ tab: "size", v: [...IDS], r: {}, origin: "", spec: "", orbit: false, wd: false, sort: "gain", dir: -1 });
let state = DEFAULT(), SEL = [], sorted = [], resets = 0;
const $ = id => document.getElementById(id);

// ------------------------------------------------------------------ state <-> URL hash
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  if (["size", "gain", "cmd", "orbit"].includes(p.get("tab"))) state.tab = p.get("tab");
  if (p.has("v")) state.v = p.get("v").split(",").filter(x => IDS.includes(x));
  for (const s of (p.get("r") || "").split(";")) { const [c, a, b] = s.split(":"); if (c in RANGES) state.r[c] = [a, b].map(x => x === "" || !isFinite(x) ? null : +x); }
  if (p.has("origin")) state.origin = p.get("origin");
  if (["any", "SB2", "single", "companion"].includes(p.get("spec"))) state.spec = p.get("spec");
  state.orbit = p.get("orbit") === "1"; state.wd = p.get("wd") === "1";
  if (p.get("sort") in COLS) { state.sort = p.get("sort"); state.dir = p.get("dir") === "1" ? 1 : -1; }
}

function writeHash() {
  const p = new URLSearchParams(), r = Object.entries(state.r).map(([c, [a, b]]) => `${c}:${a ?? ""}:${b ?? ""}`).join(";");
  if (state.tab !== "size") p.set("tab", state.tab);
  if (state.v.length !== IDS.length) p.set("v", state.v.join(","));
  if (r) p.set("r", r);
  for (const k of ["origin", "spec"]) if (state[k]) p.set(k, state[k]);
  for (const k of ["orbit", "wd"]) if (state[k]) p.set(k, "1");
  if (state.sort !== "gain" || state.dir !== -1) { p.set("sort", state.sort); p.set("dir", state.dir); }
  history.replaceState(null, "", `${location.pathname}#${p}`);
}

// ------------------------------------------------------------------ filters
function passes(i) {
  for (const [c, [a, b]] of Object.entries(state.r)) { const x = T[c][i]; if (x === null || (a !== null && x < a) || (b !== null && x > b)) return false; }
  if (state.r.size && !(T.gain[i] > R.gain)) return false;   // the fitted size means nothing without a signal
  if (state.origin && !T.origin[i].split(";").includes(state.origin)) return false;
  if (state.spec && (state.spec === "any" ? !T.spec[i] : T.spec[i] !== state.spec)) return false;
  if (state.orbit && !(T.orbit[i] && T.orbit[i] !== "none")) return false;
  return !state.wd || T.wd_candidate[i];
}

function buildFilters() {
  $("ranges").innerHTML = Object.entries(RANGES).map(([c, l]) => `<div class="filter"><div class="head"><span>${l}</span></div><div class="rng">
    <input type="number" step="any" data-c="${c}" data-k="0" aria-label="${l}, from" placeholder="from" value="${state.r[c]?.[0] ?? ""}"><span class="muted">–</span>
    <input type="number" step="any" data-c="${c}" data-k="1" aria-label="${l}, to" placeholder="to" value="${state.r[c]?.[1] ?? ""}"></div></div>`).join("");
  $("ranges").querySelectorAll("input").forEach(e => e.onchange = () => {
    const c = e.dataset.c, r = state.r[c] || [null, null]; r[+e.dataset.k] = e.value === "" ? null : +e.value;
    if (r[0] === null && r[1] === null) delete state.r[c]; else state.r[c] = r;
    update();
  });
  $("origin").value = state.origin; $("spec").value = state.spec; $("orbit").checked = state.orbit; $("wd").checked = state.wd;
}

function buildVerdicts(count) {
  $("verdicts").innerHTML = IDS.map(v => `<label title="${esc(VERDICT[v].text)}"><input type="checkbox" value="${v}" ${state.v.includes(v) ? "checked" : ""}>
    <span class="dot" style="background:var(${VERDICT[v].colour})"></span>${VERDICT[v].label} <span class="n">${n(count[v])}</span></label>`).join("");
  $("verdicts").querySelectorAll("input").forEach(e => e.onchange = () => { state.v = IDS.filter(v => v === e.value ? e.checked : state.v.includes(v)); update(); });
}

// ------------------------------------------------------------------ plots
const VIEW = {
  size: { x: "expected", y: "size", lx: true, ly: true, xt: "expected for two similar stars [mas]", yt: "fitted on the DR4 orbit [mas]", keep: i => T.gain[i] > R.gain,
    text: k => `Largest separation on the sky: fitted, against that expected for two similar stars. Dotted lines: a factor of ${R.factor}. Only stars with a gain above ${R.gain} are shown, because the fitted size means nothing without a signal (${n(k)} selected stars left out).` },
  gain: { x: "expected", y: "gain", lx: true, ly: true, xt: "expected for two similar stars [mas]", yt: "gain in χ² per window", keep: i => T.gain[i] > 1e-3,
    text: k => `How much a pair on the DR4 orbit fits better than a single star. Dotted lines: gain of ${R.gain} needed for a signal, and ${R.least} mas, from which on the test finds at least three quarters of the pairs. ${n(k)} selected stars with a gain below 0.001 are left out.` },
  cmd: { x: "bp_rp", y: "abs_g", rev: true, xt: "BP−RP [mag]", yt: "M_G [mag]", keep: () => true, text: () => "Absolute magnitude from the parallax, without extinction. Pairs of equal stars lie 0.75 mag above single ones." },
  orbit: { x: "period_yr", y: "eccentricity", lx: true, xt: "DR4 period [yr]", yt: "DR4 eccentricity", keep: () => true, text: () => "Period and eccentricity of the photocentre orbit in DR4." },
};
const LOGTICKS = [0.001, 0.01, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000], FINETICKS = [-3, -2, -1, 0, 1, 2].flatMap(k => [1, 1.5, 2, 3, 4, 5, 7].map(v => +(v * 10 ** k).toPrecision(2)));

// show the filtered range of an axis; an open end reaches to the last star
function fitAxis(ax, [a, b], x, log) {
  const t = log ? Math.log10 : v => v, ok = v => v !== null && (!log || v > 0);
  let lo = ok(a) ? a : x.reduce((m, v) => Math.min(m, v), Infinity), hi = ok(b) ? b : x.reduce((m, v) => Math.max(m, v), -Infinity);
  lo = t(lo); hi = t(hi);
  if (!(isFinite(lo) && isFinite(hi) && lo < hi)) return;
  const pad = 0.03 * (hi - lo), reversed = ax.autorange === "reversed";
  if (log && hi - lo < 1.3) ax.tickvals = FINETICKS;
  ax.autorange = false; ax.range = reversed ? [hi + pad, lo - pad] : [lo - pad, hi + pad];
}

async function render() {
  const V = VIEW[state.tab], L = plotLayoutBase(), shown = SEL.filter(i => V.keep(i) && T[V.x][i] !== null && T[V.y][i] !== null), ink = css("--text-primary");
  const traces = [...IDS].reverse().map(v => [v, shown.filter(i => T.verdict[i] === v)]).filter(([, k]) => k.length).map(([v, k]) => ({
    type: "scattergl", mode: "markers", name: `${VERDICT[v].label} (${n(k.length)})`, x: k.map(i => T[V.x][i]), y: k.map(i => T[V.y][i]), text: k.map(i => `${T.source_id[i]}<br>${T.gaia_candidate_id[i]}`), customdata: k.map(i => T.source_id[i]),
    marker: { color: verdictColour(v), symbol: VERDICT[v].symbol, size: v === "none" || v === "close" ? 4 : v === "pair_orbit" ? 8 : 6, opacity: v === "none" || v === "close" ? 0.55 : 0.85 },
    hovertemplate: `%{text}<br>${esc(V.xt)}: %{x:.3~g}<br>${esc(V.yt)}: %{y:.3~g}<extra>${VERDICT[v].label}</extra>` }));
  const axis = (a, log, title) => ({ ...a, type: log ? "log" : "linear", ...(log ? { tickvals: LOGTICKS } : {}), title: { ...a.title, text: title } });
  L.xaxis = axis(L.xaxis, V.lx, V.xt); L.yaxis = axis(L.yaxis, V.ly, V.yt); if (V.rev) L.yaxis.autorange = "reversed";
  L.dragmode = "select"; L.modebar = { uirevision: "keep" }; L.legend = { ...L.legend, traceorder: "reversed" };
  const line = (x0, y0, x1, y1, o = {}) => ({ type: "line", x0, y0, x1, y1, line: { color: ink, width: 1, dash: "dot" }, ...o });
  if (state.tab === "size") {
    L.shapes = [R.factor, 1 / R.factor].map(k => line(3, 3 * k, 1000, 1000 * k));
    L.xaxis.range = [Math.log10(4), Math.log10(400)]; L.yaxis.range = [Math.log10(3.5), Math.log10(300)];
  } else if (state.tab === "gain") L.shapes = [line(0, R.gain, 1, R.gain, { xref: "paper" }), line(R.least, 0, R.least, 1, { yref: "paper" })];
  for (const [ax, c, log] of [[L.xaxis, V.x, V.lx], [L.yaxis, V.y, V.ly]]) {
    ax.uirevision = `${state.tab} ${resets} ${state.r[c] ?? ""}`;   // keep the zoom when other filters change
    if (state.r[c]) fitAxis(ax, state.r[c], shown.map(i => T[c][i]), log);
  }
  $("caption").textContent = `${V.text(SEL.length - shown.length)} Drag in the plot to select a region, double-click to clear it.`;
  await Plotly.react($("plot"), traces, L, { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage", "lasso2d"] });
}

// ------------------------------------------------------------------ table, navigation, CSV
const link = i => `source.html?id=${T.source_id[i]}`;
const sid = i => T.source_id[i];
const saveNav = ids => sessionStorage.setItem("pairs_nav", JSON.stringify({ ids: ids ?? sorted.slice(0, 5000).map(sid), back: location.href }));
const resetTabs = initTabs({ sorted: () => sorted, selection: () => SEL, sid, saveNav });

function renderTable() {
  const key = T[state.sort];
  sorted = [...SEL].sort((i, j) => key[i] === null ? 1 : key[j] === null ? -1 : state.dir * (key[i] - key[j]));
  resetTabs();
  const head = `<tr><th class="l">candidate</th><th class="l">source_id</th><th class="l">result</th>${Object.entries(COLS).map(([c, [l, , d]]) =>
    `<th data-c="${c}" class="${c === state.sort ? "sorted" : ""}" title="${esc(d)}">${l}${c === state.sort ? (state.dir < 0 ? " ▾" : " ▴") : ""}</th>`).join("")}<th class="l">spectroscopy</th><th class="l">selected by</th></tr>`;
  const body = sorted.slice(0, 200).map(i => `<tr><td class="l">${esc(T.gaia_candidate_id[i])}</td><td class="l mono"><a href="${link(i)}">${T.source_id[i]}</a></td>
    <td class="l"><span class="dot" style="background:var(${VERDICT[T.verdict[i]].colour})"></span>${VERDICT[T.verdict[i]].label}</td>${Object.entries(COLS).map(([c, [, nd]]) =>
    `<td>${c === "size" && !(T.gain[i] > R.gain) || c === "mass" && T.orbit[i] === "faint" ? "–" : fmt(T[c][i], nd)}</td>`).join("")}<td class="l">${esc(T.spec[i] ?? "")}</td><td class="l">${esc(T.origin[i].replaceAll(";", ", "))}</td></tr>`).join("");
  const t = $("table"); t.innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
  t.querySelectorAll("th[data-c]").forEach(th => th.onclick = () => {
    const c = th.dataset.c; if (state.sort === c) state.dir = -state.dir; else { state.sort = c; state.dir = -1; }
    renderTable(); writeHash();
  });
  t.querySelectorAll("tbody a").forEach(a => a.onclick = () => saveNav());
}

$("csv").onclick = () => {
  const names = Object.keys(T), cell = x => x === null ? "" : /[",]/.test(x) ? `"${x}"` : x;
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([[names.join(","), ...sorted.map(i => names.map(c => cell(T[c][i])).join(","))].join("\n")], { type: "text/csv" }));
  a.download = "gaia_planet_candidates_selection.csv"; a.click();
};
$("share").onclick = () => navigator.clipboard.writeText(location.href);

async function update() {
  const count = Object.fromEntries(IDS.map(v => [v, 0])), all = []; for (let i = 0; i < N; i++) if (passes(i)) { count[T.verdict[i]]++; all.push(i); }
  SEL = all.filter(i => state.v.includes(T.verdict[i])); buildVerdicts(count);
  $("count").textContent = `${n(SEL.length)} of ${n(N)} candidates selected`; writeHash(); renderTable();
  document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("on", b.dataset.tab === state.tab)); await render();
}

$("n").textContent = n(N); $("nlum").textContent = n(M.verdicts.filter(v => ["pair", "pair_orbit"].includes(v.id)).reduce((s, v) => s + v.n, 0));
$("origin").insertAdjacentHTML("beforeend", [...new Set(T.origin.flatMap(o => o.split(";")))].sort().map(o => `<option>${esc(o)}</option>`).join(""));
readHash(); buildFilters();
$("origin").onchange = e => { state.origin = e.target.value; update(); }; $("spec").onchange = e => { state.spec = e.target.value; update(); };
$("orbit").onchange = e => { state.orbit = e.target.checked; update(); }; $("wd").onchange = e => { state.wd = e.target.checked; update(); };
$("reset").onclick = () => { resets++; state = { ...DEFAULT(), tab: state.tab }; buildFilters(); update(); };
document.querySelectorAll("#tabs button").forEach(b => b.onclick = () => { state.tab = b.dataset.tab; update(); });
initTheme(() => render());
await update();
$("plot").on("plotly_click", ev => { const id = ev.points?.[0]?.customdata; if (id) { saveNav(); window.open(`source.html?id=${id}`, "_blank"); } });
$("plot").on("plotly_selected", ev => {
  if (!ev?.range) return;
  const V = VIEW[state.tab];
  for (const [c, r] of [[V.x, ev.range.x], [V.y, ev.range.y]]) state.r[c] = [Math.min(...r), Math.max(...r)].map(v => +v.toPrecision(4));
  buildFilters(); update();
});
$("plot").on("plotly_deselect", () => { const V = VIEW[state.tab]; delete state.r[V.x]; delete state.r[V.y]; buildFilters(); update(); });
