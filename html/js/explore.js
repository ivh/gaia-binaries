import { meta, loadCol, loadCols, fmt, colInfo, axisTitle, css, classColour, initTheme, plotLayoutBase, esc } from "./common.js";

const M = await meta();
const N = M.n_ok;
const COLS = M.columns.map(c => c.name);
const DEFAULT_FILTERS = ["g", "bp_rp", "ruwe", "rho", "f", "dchi2_win", "q"];
const TABLE = ["g", "bp_rp", "ruwe", "rho", "e_rho", "pa", "f", "dG", "dchi2_win", "sep_au"];
const NBIN_MINI = 48;
// injection grids in meta.completeness: legend label, extra text in the menu
const COMP = { bright: ["G < 11", " grid"], faint: ["G 11–13", " grid"], faint_nss: ["G 11–13, faint companions", " (120 hosts)"],
  faint_q: ["G 11–13, ρ 35–60 mas", " (120 hosts)"], bright_q: ["G 9–11, ρ 35–60 mas", " (50 hosts)"] };

// ------------------------------------------------------------------ state <-> URL hash
const state = {
  tab: "plane", x: "g", y: "dchi2_win", c: "cls", lx: false, ly: true, h: "rho", hlx: true, hly: false,
  cmdy: "abs_g", comp: "bright", cls: [0, 1, 2, 3], models: [0, 1], samples: [0],
  filters: [...DEFAULT_FILTERS], ranges: {}, sort: "dchi2_win", dir: -1,
};

function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  for (const k of ["tab", "x", "y", "c", "h", "cmdy", "comp", "sort"]) if (p.has(k)) state[k] = p.get(k);
  for (const k of ["lx", "ly", "hlx", "hly"]) if (p.has(k)) state[k] = p.get(k) === "1";
  if (p.has("dir")) state.dir = +p.get("dir");
  if (p.has("cls")) state.cls = p.get("cls").split(",").filter(Boolean).map(Number);
  if (p.has("mod")) state.models = p.get("mod").split(",").filter(Boolean).map(Number);
  if (p.has("smp")) state.samples = p.get("smp").split(",").filter(Boolean).map(Number);
  if (p.has("fl")) state.filters = p.get("fl").split(",").filter(c => COLS.includes(c));
  if (p.has("r")) for (const s of p.get("r").split(";")) {
    const [c, a, b] = s.split(":");
    if (COLS.includes(c)) state.ranges[c] = [a === "" ? null : +a, b === "" ? null : +b];
  }
  for (const c of Object.keys(state.ranges)) if (!state.filters.includes(c)) state.filters.push(c);
}

function writeHash() {
  const p = new URLSearchParams();
  for (const k of ["tab", "x", "y", "c", "h", "cmdy", "comp", "sort"]) p.set(k, state[k]);
  for (const k of ["lx", "ly", "hlx", "hly"]) p.set(k, state[k] ? "1" : "0");
  p.set("dir", state.dir); p.set("cls", state.cls.join(",")); p.set("mod", state.models.join(",")); p.set("smp", state.samples.join(","));
  p.set("fl", state.filters.join(","));
  const r = Object.entries(state.ranges).filter(([, v]) => v[0] !== null || v[1] !== null)
    .map(([c, [a, b]]) => `${c}:${a ?? ""}:${b ?? ""}`);
  if (r.length) p.set("r", r.join(";"));
  history.replaceState(null, "", "#" + p.toString());
}

// ------------------------------------------------------------------ data
const base = await loadCols(["source_id", "cls", "model", "sample"]);
let sidStr = null;
function sid(i) { return base.source_id[i].toString(); }
function sidStrings() {
  if (!sidStr) { sidStr = new Array(N); for (let i = 0; i < N; i++) sidStr[i] = base.source_id[i].toString(); }
  return sidStr;
}

const stats = {};
async function colStats(c) {
  if (stats[c]) return stats[c];
  const v = await loadCol(c);
  const s = Array.from(v).filter(Number.isFinite).sort((a, b) => a - b);
  const q = p => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))];
  const lo = q(0.001), hi = q(0.999);
  const log = lo > 0 && hi / lo > 50;
  const pos = s.filter(x => x > 0);
  const plo = pos.length ? pos[Math.floor(0.001 * (pos.length - 1))] : NaN;   // lower edge for log axes
  return (stats[c] = { min: s[0], max: s[s.length - 1], lo, hi, plo, log, n: s.length });
}

let SEL = new Int32Array(0);   // indices of the current selection

async function computeSelection() {
  const rc = Object.entries(state.ranges).filter(([, v]) => v[0] !== null || v[1] !== null);
  const vals = await Promise.all(rc.map(([c]) => loadCol(c)));
  const cls = new Uint8Array(4); state.cls.forEach(k => cls[k] = 1);
  const mod = new Uint8Array(2); state.models.forEach(k => mod[k] = 1);
  const smp = state.samples.reduce((m, k) => m | (1 << k), 0);   // bit 0 targets, bit 1 control
  const out = new Int32Array(N); let n = 0;
  outer: for (let i = 0; i < N; i++) {
    if (!cls[base.cls[i]] || !mod[base.model[i]] || !(base.sample[i] & smp)) continue;
    for (let k = 0; k < rc.length; k++) {
      const v = vals[k][i], [a, b] = rc[k][1];
      if (!(v === v)) continue outer;            // NaN fails any active range
      if ((a !== null && v < a) || (b !== null && v > b)) continue outer;
    }
    out[n++] = i;
  }
  SEL = out.slice(0, n);
}

// ------------------------------------------------------------------ sidebar
function checkbox(parent, label, checked, onchange, colour) {
  const l = document.createElement("label");
  l.innerHTML = `<input type="checkbox" ${checked ? "checked" : ""}> ${colour ? `<span class="dot" style="background:${colour}"></span>` : ""}${label}`;
  l.querySelector("input").onchange = e => onchange(e.target.checked);
  parent.appendChild(l);
  return l;
}

function buildChecks() {
  const sp = document.getElementById("samples"); sp.innerHTML = "";
  M.samples.forEach((s, k) => checkbox(sp, `${esc(s.label)} <span class="n">${s.n.toLocaleString()}</span>`,
    state.samples.includes(k), on => { state.samples = on ? [...state.samples, k] : state.samples.filter(x => x !== k); update(); }));
  const cl = document.getElementById("classes"); cl.innerHTML = "";
  M.classes.forEach((c, k) => checkbox(cl, `${esc(c.label)} <span class="n">${c.n.toLocaleString()}</span>`,
    state.cls.includes(k), on => { state.cls = on ? [...state.cls, k] : state.cls.filter(x => x !== k); update(); }, classColour(k)));
  const md = document.getElementById("models"); md.innerHTML = "";
  const nq = base.model.reduce((s, v) => s + v, 0);
  [["linear motion", N - nq], ["with acceleration", nq]].forEach(([l, n], k) => checkbox(md,
    `${l} <span class="n">${n.toLocaleString()}</span>`, state.models.includes(k),
    on => { state.models = on ? [...state.models, k] : state.models.filter(x => x !== k); update(); }));
  const add = document.getElementById("addfilter");
  add.innerHTML = `<option value="">+ add range filter…</option>` +
    M.columns.filter(c => !state.filters.includes(c.name)).map(c => `<option value="${c.name}">${esc(axisTitle(M, c.name))}</option>`).join("");
  add.onchange = () => { if (add.value) { state.filters.push(add.value); buildFilters(); buildChecks(); update(); } };
}

async function buildFilters() {
  const box = document.getElementById("filters"); box.innerHTML = "";
  for (const c of state.filters) {
    const st = await colStats(c), r = state.ranges[c] || [null, null];
    const d = document.createElement("div"); d.className = "filter"; d.dataset.col = c;
    d.innerHTML = `<div class="head"><span>${esc(axisTitle(M, c))}${st.log ? ' <span class="muted small">(log)</span>' : ""}</span>
      <button title="remove filter">×</button></div><canvas></canvas>
      <div class="rng"><input type="number" step="any" placeholder="${fmt(st.min, colInfo(M, c).nd)}" value="${r[0] ?? ""}">
      <span class="muted">–</span><input type="number" step="any" placeholder="${fmt(st.max, colInfo(M, c).nd)}" value="${r[1] ?? ""}"></div>`;
    const [i0, i1] = d.querySelectorAll("input");
    const set = () => {
      const a = i0.value === "" ? null : +i0.value, b = i1.value === "" ? null : +i1.value;
      if (a === null && b === null) delete state.ranges[c]; else state.ranges[c] = [a, b];
      update();
    };
    i0.onchange = set; i1.onchange = set;
    d.querySelector("button").onclick = () => {
      delete state.ranges[c]; state.filters = state.filters.filter(x => x !== c); buildFilters(); buildChecks(); update();
    };
    box.appendChild(d);
  }
  drawMinis();
}

async function drawMinis() {
  for (const d of document.querySelectorAll(".filter")) {
    const c = d.dataset.col, st = await colStats(c), v = await loadCol(c);
    const cv = d.querySelector("canvas"), dpr = devicePixelRatio || 1;
    const W = cv.clientWidth, H = cv.clientHeight;
    cv.width = W * dpr; cv.height = H * dpr;
    const g = cv.getContext("2d"); g.scale(dpr, dpr);
    const t = st.log ? x => Math.log10(x) : x => x;
    const a = t(st.lo), b = t(st.hi), w = (b - a) / NBIN_MINI;
    const all = new Float64Array(NBIN_MINI), sel = new Float64Array(NBIN_MINI);
    const bin = x => { const k = Math.floor((t(x) - a) / w); return k >= 0 && k < NBIN_MINI ? k : -1; };
    for (let i = 0; i < N; i++) { const k = bin(v[i]); if (k >= 0) all[k]++; }
    for (let j = 0; j < SEL.length; j++) { const k = bin(v[SEL[j]]); if (k >= 0) sel[k]++; }
    const mx = Math.sqrt(Math.max(...all)) || 1, bw = W / NBIN_MINI;
    g.fillStyle = css("--null");
    all.forEach((n, k) => { const h = Math.sqrt(n) / mx * (H - 2); g.fillRect(k * bw + 0.5, H - h, bw - 1, h); });
    g.fillStyle = css("--series-1");
    sel.forEach((n, k) => { const h = Math.sqrt(n) / mx * (H - 2); g.fillRect(k * bw + 0.5, H - h, bw - 1, h); });
    const r = state.ranges[c];
    if (r) {
      g.fillStyle = css("--text-primary");
      for (const x of r) if (x !== null && (!st.log || x > 0)) g.fillRect((t(x) - a) / (b - a) * W - 0.5, 0, 1.5, H);
    }
  }
}

// ------------------------------------------------------------------ plot
const plotDiv = document.getElementById("plot");
const colOpts = (sel) => M.columns.map(c => `<option value="${c.name}" ${c.name === sel ? "selected" : ""}>${esc(axisTitle(M, c.name))}</option>`).join("");

function buildControls() {
  const box = document.getElementById("controls");
  const tick = (id, on, label) => `<label><input type="checkbox" id="${id}" ${on ? "checked" : ""}> ${label}</label>`;
  if (state.tab === "plane") {
    box.innerHTML = `<label>completeness contours from injections:
      <select id="comp">${Object.entries(COMP).map(([k, [l, n]]) => `<option value="${k}">${esc(l)}${n}</option>`).join("")}<option value="none">none</option></select></label>`;
    box.querySelector("#comp").value = state.comp;
  } else if (state.tab === "scatter") {
    box.innerHTML = `<label>x <select id="sx">${colOpts(state.x)}</select></label>${tick("lx", state.lx, "log")}
      <label>y <select id="sy">${colOpts(state.y)}</select></label>${tick("ly", state.ly, "log")}
      <label>colour <select id="sc"><option value="cls">class</option>${colOpts(state.c)}</select></label>`;
    box.querySelector("#sc").value = state.c;
  } else if (state.tab === "cmd") {
    box.innerHTML = `<label>y <select id="cmdy"><option value="abs_g">M_G (from parallax)</option><option value="g">apparent G</option></select></label>`;
    box.querySelector("#cmdy").value = state.cmdy;
  } else {
    box.innerHTML = `<label>column <select id="hc">${colOpts(state.h)}</select></label>${tick("hlx", state.hlx, "log x")}${tick("hly", state.hly, "log counts")}`;
  }
  const bind = (id, key, conv = x => x) => { const e = box.querySelector("#" + id); if (e) e.onchange = () => { state[key] = conv(e.type === "checkbox" ? e.checked : e.value); render(); writeHash(); }; };
  bind("comp", "comp"); bind("sx", "x"); bind("sy", "y"); bind("sc", "c"); bind("lx", "lx"); bind("ly", "ly");
  bind("cmdy", "cmdy"); bind("hc", "h"); bind("hlx", "hlx"); bind("hly", "hly");
}

function logTick(st) {
  const lo = Math.max(st.lo, st.plo), hi = st.hi;
  return lo > 0 && Math.log10(hi / lo) > 4 ? 1 : "D2";
}

function pick(arr, idx) { const o = new Float32Array(idx.length); for (let j = 0; j < idx.length; j++) o[j] = arr[idx[j]]; return o; }

function byClass(idx) {
  const groups = [[], [], [], []];
  for (const i of idx) groups[base.cls[i]].push(i);
  return groups.map(g => Int32Array.from(g));
}

const CLASS_ORDER = [2, 3, 1, 0];   // nulls underneath, pairs on top

async function classTraces(xc, yc, idx) {
  const { [xc]: X, [yc]: Y } = await loadCols([xc, yc]);
  const s = sidStrings(), groups = byClass(idx), xl = axisTitle(M, xc), yl = axisTitle(M, yc);
  return CLASS_ORDER.filter(k => groups[k].length).map(k => ({
    type: "scattergl", mode: "markers", name: M.classes[k].label + ` (${groups[k].length.toLocaleString()})`,
    x: pick(X, groups[k]), y: pick(Y, groups[k]), text: Array.from(groups[k], i => s[i]),
    marker: { color: classColour(k), size: k === 2 || k === 3 ? 3 : 4, opacity: k === 2 ? 0.45 : 0.75, symbol: k === 3 ? "x" : "circle" },
    hovertemplate: `%{text}<br>${xl}: %{x:.3~g}<br>${yl}: %{y:.3~g}<extra>${M.classes[k].id}</extra>`,
  }));
}

// rho at which the injected detection fraction first reaches `level`, per injected f (log-rho interpolation)
function contour(grid, level) {
  const xs = [], ys = [];
  grid.f.forEach((f, j) => {
    const fr = grid.frac[j];
    for (let i = 0; i < grid.rho.length; i++) {
      if (fr[i] === null || fr[i] < level) continue;
      let r = grid.rho[i];
      if (i > 0 && fr[i - 1] !== null) {
        const t = (level - fr[i - 1]) / (fr[i] - fr[i - 1]);
        r = Math.pow(10, Math.log10(grid.rho[i - 1]) + t * (Math.log10(grid.rho[i]) - Math.log10(grid.rho[i - 1])));
      }
      xs.push(r); ys.push(f); break;
    }
  });
  return { xs, ys };
}

async function render() {
  const L = plotLayoutBase();
  let traces = [], caption = "";
  const n = SEL.length;
  if (state.tab === "plane") {
    traces = await classTraces("rho", "f", SEL);
    L.xaxis = { ...L.xaxis, type: "log", range: [Math.log10(8), Math.log10(700)], tickvals: [10, 20, 40, 60, 100, 200, 400], title: { ...L.xaxis.title, text: "separation ρ [mas]" } };
    L.yaxis = { ...L.yaxis, type: "log", range: [Math.log10(0.004), Math.log10(1.1)], tickvals: [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1], title: { ...L.yaxis.title, text: "flux ratio f" } };
    if (state.comp !== "none") {
      const g = M.completeness[state.comp];
      for (const [lev, dash] of [[0.5, "solid"], [0.9, "dash"]]) {
        const c = contour(g, lev);
        traces.push({ type: "scattergl", mode: "lines+markers", x: c.xs, y: c.ys, name: `${lev * 100}% of injections detected (${COMP[state.comp][0]})`,
          line: { color: css("--text-primary"), width: 2, dash, shape: "linear" }, marker: { size: 6, color: css("--text-primary") }, hoverinfo: "skip" });
      }
    }
    // same excess variance (Eq. 2 of the paper); the detection edge follows it only out to ~130 mas
    const bx = [], by = [];
    for (let k = 0; k <= 60; k++) {
      const ff = Math.pow(10, Math.log10(0.0121) * k / 60);
      bx.push(Math.sqrt(200 / ff) * (1 + ff)); by.push(ff);
    }
    const ink = css("--text-primary"), R = M.rules;
    traces.push({ type: "scattergl", mode: "lines", x: bx, y: by, name: "equal broadening, ρ²f/(1+f)² = 200 mas²",
      line: { color: ink, width: 2, dash: "dot" }, hoverinfo: "skip" });
    const line = (x0, y0, x1, y1, yref = "y") => ({ type: "line", xref: "x", yref, x0, y0, x1, y1, line: { color: ink, width: 1, dash: "dot" } });
    L.shapes = [line(R.near_floor, 0, R.near_floor, 1, "paper"), line(R.pair_max, 0, R.pair_max, 1, "paper"),
      line(R.faint_close, 0.001, R.faint_close, R.f_faint), line(1, R.f_faint, R.faint_close, R.f_faint)];
    const label = { showarrow: false, yanchor: "bottom", font: { size: 11, color: ink } };
    L.annotations = [
      ...[R.near_floor, R.pair_max].map(x => ({ ...label, x: Math.log10(x), y: 1, yref: "paper", text: `${x} mas` })),
      { ...label, x: 0.005, xref: "paper", xanchor: "left", y: Math.log10(R.f_faint), yanchor: "top", yshift: -3, bgcolor: css("--surface-1"), borderpad: 1,
        text: `ρ < ${R.faint_close} mas, f < ${R.f_faint}: positions unreliable` },
    ];
    const f = await loadCol("f"), rho = await loadCol("rho");
    let off = 0; for (const i of SEL) if (!(f[i] >= 0.004 && rho[i] >= 8 && rho[i] <= 700)) off++;
    caption = `Fitted separation and flux ratio of the chosen model. ${off.toLocaleString()} selected sources lie outside the axes (mostly nulls with f → 0).`;
  } else if (state.tab === "scatter") {
    if (state.c === "cls") traces = await classTraces(state.x, state.y, SEL);
    else {
      const { [state.x]: X, [state.y]: Y, [state.c]: Cc } = await loadCols([state.x, state.y, state.c]);
      const s = sidStrings(), st = await colStats(state.c);
      traces = [{ type: "scattergl", mode: "markers", x: pick(X, SEL), y: pick(Y, SEL), text: Array.from(SEL, i => s[i]),
        marker: { size: 4, color: pick(Cc, SEL), cmin: st.lo, cmax: st.hi,
          colorscale: [[0, "#cce3fd"], [0.33, "#6aabf1"], [0.66, "#2370cd"], [1, "#0e3d7e"]],
          colorbar: { title: { text: axisTitle(M, state.c), side: "right" }, thickness: 12 } },
        hovertemplate: `%{text}<br>x: %{x:.3~g}<br>y: %{y:.3~g}<br>${esc(colInfo(M, state.c).label)}: %{marker.color:.3~g}<extra></extra>` }];
      L.showlegend = false;
    }
    L.xaxis = { ...L.xaxis, type: state.lx ? "log" : "linear", dtick: state.lx ? logTick(await colStats(state.x)) : undefined, title: { ...L.xaxis.title, text: axisTitle(M, state.x) } };
    L.yaxis = { ...L.yaxis, type: state.ly ? "log" : "linear", dtick: state.ly ? logTick(await colStats(state.y)) : undefined, title: { ...L.yaxis.title, text: axisTitle(M, state.y) } };
    caption = "Any two catalogue columns. Log axes drop values ≤ 0.";
  } else if (state.tab === "cmd") {
    traces = await classTraces("bp_rp", state.cmdy, SEL);
    L.xaxis = { ...L.xaxis, title: { ...L.xaxis.title, text: "BP−RP [mag]" } };
    L.yaxis = { ...L.yaxis, autorange: "reversed", title: { ...L.yaxis.title, text: state.cmdy === "abs_g" ? "M_G [mag]" : "G [mag]" } };
    caption = state.cmdy === "abs_g" ? "M_G from the gaia_source parallax, no extinction correction; sources without parallax are missing. The parallax of an unresolved pair can be biased." : "";
  } else {
    const v = await loadCol(state.h), st = await colStats(state.h);
    const log = state.hlx && st.hi > 0 && st.plo > 0, t = log ? x => Math.log10(x) : x => x;
    const a = t(log ? Math.max(st.lo, st.plo) : st.lo), b = t(st.hi), nb = 70, w = (b - a) / nb;
    const all = new Array(nb).fill(0), sel = new Array(nb).fill(0);
    const k = x => { const j = Math.floor((t(x) - a) / w); return j >= 0 && j < nb ? j : -1; };
    for (let i = 0; i < N; i++) { const j = k(v[i]); if (j >= 0) all[j]++; }
    for (const i of SEL) { const j = k(v[i]); if (j >= 0) sel[j]++; }
    const centres = all.map((_, j) => log ? Math.pow(10, a + (j + 0.5) * w) : a + (j + 0.5) * w);
    const widths = all.map((_, j) => log ? Math.pow(10, a + (j + 1) * w) - Math.pow(10, a + j * w) : w);
    traces = [
      { type: "bar", x: centres, y: all, width: widths, name: "all fitted", marker: { color: css("--null") }, hovertemplate: "%{x:.3~g}: %{y}<extra>all</extra>" },
      { type: "bar", x: centres, y: sel, width: widths, name: "selection", marker: { color: css("--series-1") }, hovertemplate: "%{x:.3~g}: %{y}<extra>selection</extra>" },
    ];
    L.barmode = "overlay"; L.bargap = 0;
    L.xaxis = { ...L.xaxis, type: log ? "log" : "linear", dtick: log ? logTick(st) : undefined, title: { ...L.xaxis.title, text: axisTitle(M, state.h) } };
    L.yaxis = { ...L.yaxis, type: state.hly ? "log" : "linear", title: { ...L.yaxis.title, text: "sources" } };
    L.dragmode = "select"; L.selectdirection = "h";
    caption = `Central 99.8 % of the fitted sources shown${log && st.lo <= 0 ? "; log x: values ≤ 0 left out" : ""}. Drag horizontally to set a range.`;
  }
  document.getElementById("caption").textContent = caption;
  await Plotly.react(plotDiv, traces, L, { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage"] });
}

plotDiv.addEventListener("click", () => {});   // keep plotly's handlers in the same task

function attachPlotEvents() {
  plotDiv.on("plotly_click", ev => {
    const p = ev.points && ev.points[0];
    if (p && p.text && /^\d+$/.test(p.text)) {
      saveNav(p.text);   // the new tab inherits sessionStorage, so ‹ › work there
      window.open(`source.html?id=${p.text}`, "_blank");
    }
  });
  plotDiv.on("plotly_selected", ev => {
    if (!ev) return;
    let rx, ry;
    if (ev.range) { rx = ev.range.x; ry = ev.range.y; }
    else if (ev.lassoPoints) {
      rx = [Math.min(...ev.lassoPoints.x), Math.max(...ev.lassoPoints.x)];
      ry = [Math.min(...ev.lassoPoints.y), Math.max(...ev.lassoPoints.y)];
    } else return;
    const ax = { plane: ["rho", "f"], scatter: [state.x, state.y], cmd: ["bp_rp", state.cmdy], hist: [state.h, null] }[state.tab];
    const setR = (c, r) => {
      if (!c || !r) return;
      const a = +(+Math.min(...r)).toPrecision(4), b = +(+Math.max(...r)).toPrecision(4);
      state.ranges[c] = [a, b];
      if (!state.filters.includes(c)) state.filters.push(c);
    };
    setR(ax[0], rx); if (state.tab !== "hist") setR(ax[1], ry);
    buildFilters(); buildChecks(); update();
  });
}

// ------------------------------------------------------------------ table, nav, CSV
async function renderTable() {
  const cols = await loadCols([...TABLE, state.sort].filter((c, i, a) => COLS.includes(c) && a.indexOf(c) === i));
  const key = cols[state.sort];
  const idx = Array.from(SEL);
  if (key) idx.sort((i, j) => {
    const a = key[i], b = key[j];
    if (!(a === a)) return 1; if (!(b === b)) return -1;
    return state.dir * (a - b);
  });
  sorted = idx;
  resetTabs();
  const head = `<tr><th class="l">source_id</th><th class="l">class</th>` +
    TABLE.map(c => `<th data-c="${c}" class="${c === state.sort ? "sorted" : ""}" title="${esc(colInfo(M, c).desc)}">${esc(colInfo(M, c).label)}${c === state.sort ? (state.dir < 0 ? " ▾" : " ▴") : ""}</th>`).join("") +
    `<th>model</th></tr>`;
  const body = idx.slice(0, 200).map(i => `<tr data-s="${sid(i)}"><td class="l mono"><a href="source.html?id=${sid(i)}">${sid(i)}</a></td>` +
    `<td class="l"><span class="dot" style="background:${classColour(base.cls[i])}"></span>${M.classes[base.cls[i]].id}</td>` +
    TABLE.map(c => `<td>${fmt(cols[c][i], colInfo(M, c).nd)}</td>`).join("") +
    `<td>${M.models[base.model[i]]}</td></tr>`).join("");
  const t = document.getElementById("table");
  t.innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
  t.querySelectorAll("th[data-c]").forEach(th => th.onclick = () => {
    const c = th.dataset.c;
    if (state.sort === c) state.dir = -state.dir; else { state.sort = c; state.dir = -1; }
    renderTable(); writeHash();
  });
  t.querySelectorAll("tbody a").forEach(a => a.onclick = () => saveNav(a.closest("tr").dataset.s));
}
let sorted = [];

let tabPos = 0;
const tabBtn = document.getElementById("opentabs");
function resetTabs() { tabPos = 0; labelTabs(); }
function labelTabs() {
  const n = Math.min(tabPos + 10, sorted.length);
  tabBtn.textContent = tabPos < sorted.length ? `open ${tabPos + 1}–${n} in tabs` : "all opened";
  tabBtn.disabled = tabPos >= sorted.length;
}
function openTabs(ids, navIds) {
  saveNav(navIds);   // new tabs inherit sessionStorage, so ‹ › work there
  let opened = 0;
  for (const id of ids) {
    if (!window.open(`source.html?id=${id}`, "_blank")) break;   // pop-up blocker
    opened++;
  }
  if (opened < ids.length)
    alert(`The browser blocked ${ids.length - opened} of ${ids.length} tabs. Allow pop-ups for this site and click again.`);
  return opened;
}
tabBtn.onclick = () => {
  const ids = sorted.slice(tabPos, tabPos + 10).map(sid);
  if (!ids.length) return;
  tabPos += openTabs(ids); labelTabs();
};
document.getElementById("randtabs").onclick = () => {
  // partial Fisher-Yates: 10 distinct, uniform over the selection
  const a = Array.from(SEL), k = Math.min(10, a.length);
  for (let i = 0; i < k; i++) {
    const j = i + Math.floor(Math.random() * (a.length - i));
    [a[i], a[j]] = [a[j], a[i]];
  }
  const ids = a.slice(0, k).map(sid);
  if (ids.length) openTabs(ids, ids);
};

function saveNav(navIds) {
  const ids = Array.isArray(navIds) ? navIds : sorted.slice(0, 5000).map(sid);
  sessionStorage.setItem("pairs_nav", JSON.stringify({ ids, back: location.href }));
}

document.getElementById("csv").onclick = async () => {
  const names = [...new Set([...TABLE, ...state.filters])];
  const cols = await loadCols(names);
  const lines = [["source_id", "class", "model", ...names].join(",")];
  for (const i of sorted.length === SEL.length ? sorted : SEL)
    lines.push([sid(i), M.classes[base.cls[i]].id, M.models[base.model[i]], ...names.map(c => Number.isFinite(cols[c][i]) ? +cols[c][i].toPrecision(7) : "")].join(","));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
  a.download = "gaia_pairs_selection.csv"; a.click();
};
document.getElementById("share").onclick = () => navigator.clipboard.writeText(location.href);
document.getElementById("reset").onclick = () => {
  state.ranges = {}; state.filters = [...DEFAULT_FILTERS]; state.cls = [0, 1, 2, 3]; state.models = [0, 1]; state.samples = [0];
  buildChecks(); buildFilters(); update();
};

// ------------------------------------------------------------------ main loop
async function update() {
  await computeSelection();
  const pct = (100 * SEL.length / N).toFixed(1);
  document.getElementById("count").textContent = `${SEL.length.toLocaleString()} of ${N.toLocaleString()} fitted sources selected (${pct} %)`;
  writeHash();
  await Promise.all([render(), renderTable()]);
  drawMinis();
}

function setTab(t) {
  state.tab = t;
  document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("on", b.dataset.tab === t));
  buildControls(); render(); writeHash();
}

readHash();
document.querySelectorAll("#tabs button").forEach(b => b.onclick = () => setTab(b.dataset.tab));
initTheme(() => { buildChecks(); render(); drawMinis(); renderTable(); });
buildChecks();
await buildFilters();
document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("on", b.dataset.tab === state.tab));
buildControls();
await update();
attachPlotEvents();
window.addEventListener("resize", () => drawMinis());
