import { VERSIONS, CURRENT, meta, sourceRow, fmt, fmtCut, colInfo, esc, initTheme, classColour, randomSource, initSearch } from "./common.js";
import { loadRmap, residualViewer } from "./resid.js";
import { planetRow, renderPlanet, verdictBadge } from "./planet.js";

const query = new URLSearchParams(location.search);
const sid = query.get("id") || "", random = query.get("random");
const content = document.getElementById("content"), navDiv = document.getElementById("nav"), switchDiv = document.getElementById("version");
const nav = JSON.parse(sessionStorage.getItem("pairs_nav") || "null");
let version = query.get("v") in VERSIONS ? +query.get("v") : CURRENT;
let M, r;  // metadata and catalogue row of the version being rendered
initTheme();

const url = (id, more = "") => `source.html?id=${id}${more}${version === CURRENT ? "" : `&v=${version}`}`;

initSearch(id => location.href = url(id));
const candidate = await planetRow(sid).catch(() => null);  // a DR4 planet candidate, in the catalogue or not

// prev / next within the explorer's sorted selection
function renderNav() {
  if (random) {
    const what = random === "pair" ? "pair" : "star";
    navDiv.innerHTML = `<a href="index.html">← start page</a><span><button class="btn" id="again">another random ${what}</button></span>`;
    document.getElementById("again").onclick = async () => {
      location.href = url(await randomSource(random), `&random=${what === "pair" ? "pair" : "any"}`);
    };
  } else if (nav && nav.ids.includes(sid)) {
    const k = nav.ids.indexOf(sid);
    const link = (j, t) => j >= 0 && j < nav.ids.length ? `<a href="${url(nav.ids[j])}">${t}</a>` : `<span class="muted">${t}</span>`;
    navDiv.innerHTML = `<a href="${esc(nav.back)}">← back to selection</a>
      <span>${link(k - 1, "‹ previous")} &nbsp; ${k + 1} / ${nav.ids.length} &nbsp; ${link(k + 1, "next ›")}</span>`;
  } else {
    navDiv.innerHTML = candidate && !r ? `<a href="planets.html">← planet candidates</a><span></span>` : `<a href="explore.html">← explore</a><span></span>`;
  }
}

document.addEventListener("keydown", e => {
  if (["INPUT", "SELECT"].includes(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "v" && !switchDiv.hidden) show(version === CURRENT ? CURRENT - 1 : CURRENT);
  if (random || !nav || !nav.ids.includes(sid)) return;
  const k = nav.ids.indexOf(sid) + { ArrowLeft: -1, ArrowRight: 1 }[e.key];
  if (k >= 0 && k < nav.ids.length) location.href = url(nav.ids[k]);
});

// ------------------------------------------------------------------ versions of the catalogue
// Each version is rendered once into a box of its own, so that switching back and forth is immediate.
const pages = {}, boxes = {}, redraw = {}, viewer = {};  // viewer: choices shared by the residual maps of all versions

function load(k) {
  return pages[k] ??= Promise.all([meta(k), /^\d+$/.test(sid) ? sourceRow(sid, k) : null]).then(([m, row]) => ({ m, row }));
}

function summary({ m, row }) {
  if (!row) return "not in the list";
  if (row.status !== "ok") return row.status;
  const c = { pair: "pair", near_floor: "pair near the floor", null: "no detection", outside_range: "no detection (ρ > 250 mas)", suspect: "suspect" }[row.cls] || row.cls;
  return row.cls === "null" ? c : `${c}, ρ = ${fmt(row.rho, 1)} mas, f = ${fmt(row.f, 2)}`;
}

async function show(k) {
  let page;
  try { page = await load(k); } catch (e) {
    console.error(e);
    if (k !== CURRENT) return show(CURRENT);
    content.innerHTML = candidate ? "" : "<p>Could not load the catalogue, please try again.</p>";
    return;
  }
  version = k; M = page.m; r = page.row;
  history.replaceState(null, "", url(sid, random ? `&random=${random}` : ""));
  renderNav();
  const first = !boxes[k];
  if (first) {
    if (!Object.keys(boxes).length) content.innerHTML = "";
    boxes[k] = content.appendChild(document.createElement("div"));
    render(boxes[k]);
  }
  for (const [n, box] of Object.entries(boxes)) box.hidden = +n !== k;
  switchDiv.querySelectorAll("button").forEach(b => b.classList.toggle("on", +b.dataset.v === version));
  compare();
  if (first) redraw[k] = await showResidual(boxes[k], k);
  else redraw[k]?.();
}

// the other version in one line
async function compare() {
  const here = version, other = here === CURRENT ? CURRENT - 1 : CURRENT;
  const [a, b] = await Promise.all([here, other].map(k => load(k).catch(() => null)));
  if (here !== version) return;
  switchDiv.hidden = !a?.row || !b?.row;
  if (switchDiv.hidden) return;
  const changed = a.row.cls !== b.row.cls;
  document.getElementById("other").innerHTML = `v${other}: ${esc(summary(b))}${changed ? " · <b>class changed</b>" : ""}`;
  // in the same line, so that the page does not move when switching
  switchDiv.classList.toggle("old", here !== CURRENT);
  document.getElementById("old").innerHTML = here === CURRENT ? "" :
    `This is the earlier version (<a href="${VERSIONS[here].paper}">paper</a>, <a href="about.html#new">what is new</a>).`;
}

switchDiv.querySelectorAll("button").forEach(b => b.onclick = () => show(+b.dataset.v));
document.title = `${sid || "Source"} — Gaia DR4 close pairs`;

function v(name, unit = true) {
  const c = colInfo(M, name);
  const x = r[name];
  return fmt(x, c.nd) + (unit && c.unit && x !== null ? ` ${c.unit}` : "");
}

function pm(name, ename, nd, unit) {
  if (r[name] === null) return "–";
  return `${fmt(r[name], nd)} ± ${fmt(r[ename], nd)}${unit ? " " + unit : ""}`;
}

// a star that we have not fitted: how to do it yourself (the commands follow "Try it on one star" in the README)
function renderUnknown(box) {
  const REPO = "https://github.com/ivh/gaia-binaries", isId = /^\d{5,19}$/.test(sid);
  const pre = t => `<div class="cmd"><pre>${t}</pre><button class="btn" data-copy>copy</button></div>`;
  box.innerHTML = `<h1 class="mono">${isId ? "Gaia DR4 " : ""}${esc(sid || "no source_id given")}</h1>
    <p>${isId ? "We have not fitted this star." : "This is not a Gaia DR4 source_id."} The catalogue has stars with G &lt; 13 that looked like possible pairs (RUWE &gt; 1.4 and a high IPD harmonic amplitude;
      see <a href="about.html">Method</a>) and a random control sample. We also tested the <a href="planets.html">planet candidates</a>. A source_id from DR3 may differ in DR4.</p>` + (isId ? `
    <h2>Fit it yourself</h2>
    <p>The images of every star are public, and so is our code. You need git and <a href="https://docs.astral.sh/uv/">uv</a>. Get the code once:</p>
    ${pre(`git clone ${REPO}\ncd gaia-binaries\nuv sync --locked`)}
    <p>For a star with <b>11 &lt; G &lt; 13</b>, fetch its images, fit a pair and draw the residual maps. For <b>G &lt; 11</b> write <code>templates_all</code> instead of <code>templates_faint_all</code>.</p>
    ${pre(`uv run scripts/dza.py EpochImage try ${sid}\nuv run scripts/joint_fit.py try/${sid}.parquet data/epoch_image/templates_faint_all --noplot\nuv run scripts/pair_residuals.py try/${sid}.parquet data/epoch_image/templates_faint_all`)}
    <p>For a fainter star, <b>13 &lt; G &lt; 19.5</b>, replace the last two commands by this one, with the magnitude and colour of the star:</p>
    ${pre(`uv run scripts/fit_1d.py try/${sid}.parquet --g 15.9 --bp-rp 1.2`)}
    <p class="note">The download is small, but the first star in a region of the sky takes about a minute longer. The fit always returns a best pair, also for a single star.
      What counts is how much χ² drops from the single star to the pair, divided by the number of windows: below 0.5 for 95&nbsp;% of the stars in our control sample without a detection, but 10 or more for half of the pairs.
      More in the <a href="${REPO}#try-it-on-one-star">README</a>.</p>` : "");
  box.querySelectorAll("[data-copy]").forEach(b => b.onclick = async () => {
    await navigator.clipboard.writeText(b.previousElementSibling.textContent + "\n");
    b.textContent = "copied"; setTimeout(() => b.textContent = "copy", 1500);
  });
}

function render(box) {
  if (!r) {
    if (!candidate) renderUnknown(box);
    return;
  }
  const cls = M.classes.findIndex(c => c.id === r.cls);
  const statusText = { ok: "", failed: /too_bright/.test(r.flag || "") ? "Too bright: all windows are saturated, so there is no fit." : version === 1 ? "The fit failed for this source." : "No fit: no usable two-dimensional windows.", unfitted: "Epoch images fetched, fit not run yet.",
    unfetched: "Not processed." }[r.status];
  const head = `<h1><span class="mono">Gaia DR4 ${sid}</span></h1>
    <p>${cls >= 0 && r.status === "ok" ? `<span class="badge"><span class="dot" style="background:${classColour(cls)}"></span>${esc(M.classes[cls].label)}</span>` : ""}
    ${r.cls === "outside_range" ? '<span class="badge">no detection (ρ &gt; 250 mas)</span>' : ""}
    ${statusText ? `<span class="badge">${statusText}</span>` : ""}
    ${r.sample === 2 ? `<span class="badge">control sample only (not a target)</span>` : r.sample === 3 ? `<span class="badge">target, also in the control sample</span>` : ""}
    ${r.ra !== null && r.ra !== undefined ? `&nbsp; <span class="mono small">RA ${fmt(r.ra, 5)}°, Dec ${fmt(r.dec, 5)}° (J2017.5)</span>` : ""}</p>
    ${candidate ? `<p class="also">Also a DR4 planet candidate: ${verdictBadge(candidate.verdict)} <a href="#candidate">see below</a></p>` : ""}`;

  const star = `<table class="kv">
    <tr><td>G</td><td>${v("g")}</td></tr>
    <tr><td>BP−RP</td><td>${v("bp_rp")}</td></tr>
    <tr><td>parallax</td><td>${r.parallax !== null && r.parallax !== undefined ? pm("parallax", "parallax_error", 3, "mas") : "–"}</td></tr>
    <tr><td>RUWE</td><td>${v("ruwe")}</td></tr>
    <tr><td>IPD harmonic amp.</td><td>${v("hamp")} (${v("hamp_rel")} × p90 of single stars)</td></tr>
    <tr><td>IPD multi-peak</td><td>${v("mp")}</td></tr>
    <tr><td>ecliptic latitude</td><td>${v("ecl_lat")}</td></tr>
    <tr><td>template library</td><td>${r.library}</td></tr></table>`;

  const img = `<section class="residual" hidden><div class="rmap"></div>
    <p class="note">Each row is one AF window; its along-scan samples (59 mas wide) are placed relative to the single-star centre, colour = residual / window flux.
    Left: data minus best single star. Right: data minus best pair model. A pair shows up as an antisymmetric pattern
    on the left that moves with scan angle and vanishes on the right. Rows sorted by time show motion of the companion
    and changes of the LSF; by CCD, residuals of single detectors.</p></section>`;

  let fit = "";
  if (r.status === "ok") {
    const quad = r.model === "quad";
    // explanations as tooltips (dotted labels), so the numbers and the residual map fit on one screen
    const tip = (label, t) => `<td><span class="tip" title="${t}">${label}</span></td>`;
    const qv = r.q === null ? "–" : r.q < 1e-4 ? "&lt; 0.0001" : fmtCut(r.q, M.rules.q_det, 4);
    fit = `<div class="fit2"><table class="kv">
      <tr><td>separation ρ</td><td><b>${pm("rho", "e_rho", 1, "mas")}</b>${r.sep_au !== null ? ` <span class="muted">${fmt(r.sep_au, 0)} au</span>` : ""}</td></tr>
      <tr><td>position angle</td><td><b>${pm("pa", "e_pa", 1, "°")}</b></td></tr>
      <tr><td>flux ratio f</td><td><b>${pm("f", "e_f", 3)}</b> <span class="muted">ΔG ${fmt(r.dG, 2)}</span></td></tr>
      <tr><td>Δα*, Δδ (mas)</td><td>${pm("dra", "e_dra", 1)}, ${pm("ddec", "e_ddec", 1)}</td></tr>
      <tr>${tip("motion (mas/yr)", "relative proper motion of the companion in α*, δ")}<td>${pm("mu_ra", "e_mu_ra", 2)}, ${pm("mu_dec", "e_mu_dec", 2)}</td></tr>
      ${quad ? `<tr>${tip("accel. (mas/yr²)", "relative acceleration of the companion in α*, δ")}<td>${pm("acc_ra", "e_acc_ra", 2)}, ${pm("acc_dec", "e_acc_dec", 2)}</td></tr>` : ""}
      <tr>${tip("epoch", "reference epoch of the position: mean epoch of the data")}<td>${fmt(r.tref, 3)}</td></tr>
    </table><table class="kv">
      <tr>${tip("q-value", `false-discovery rate at this G, ρ, f and Δχ²/N_win; detected if q &lt; ${M.rules.q_det}`)}<td><b>${qv}</b></td></tr>
      <tr>${tip("Δχ²/N_win", "χ² improvement of the pair model over a single star, per window")}<td><b>${fmt(r.dchi2_win, 2)}</b></td></tr>
      <tr>${tip("model", `acceleration lowers χ² by ${fmt(r.quad_gain_win, 2)} per window; preferred if &gt; ${M.rules.quad}`)}<td>${quad ? "with acceleration" : "linear motion"}</td></tr>
      <tr>${tip("mirror Δχ²/N_win", "best solution in the opposite orientation (components swapped)")}<td>${fmt(r.mirror_dchi2_win, 2)}</td></tr>
      <tr>${tip("χ² 1 / lin / quad", `single star / linear / with acceleration; dof ${r.dof}`)}<td>${fmt(r.chi2_single, 0)} / ${fmt(r.chi2_lin, 0)} / ${fmt(r.chi2_quad, 0)}</td></tr>
      <tr>${tip("windows / transits", "AF windows and field-of-view transits used in the fit")}<td>${r.n_win} / ${r.n_tr}</td></tr></table></div>
      ${warnNote(r)}
      ${img}
      ${models(r)}
      <p class="note">Errors: formal × ${M.rules.boot}${" "}and a ${M.rules.floor} mas per-axis floor in quadrature for positions${M.rules.sys ? ", plus a term that grows towards close and faint companions" : ""} (recipe from the
      <a href="about.html">calibration</a>, no per-source bootstrap). ${r.cls === "near_floor" ? "<b>Below 40 mas</b> field-coherent LSF width changes can produce false pairs; check before use." : ""}
      ${r.cls === "suspect" ? `<b>Suspect</b> (${esc(r.flag)}): ${/bad_windows/.test(r.flag) ? `${(100 * r.bad_frac).toFixed(0)} % of the windows are saturated or were taken with several gates, which no template describes; ${r.neighbour_sep === undefined ? "the fit is not judged." : `they are left out, but ${r.n_win < 100 ? "too few others remain" : "the light of a neighbour disturbs the others"}, so the fit is not judged.`}` : /too_bright/.test(r.flag) ? "at this brightness every single star looks like a close pair, so the fit is not judged." : /red|lpv/.test(r.flag) ? "close near-equal solution of a very red star or long-period variable; such stars give false pairs of this kind many times more often than other targets, so the detection is not credible." : "probably a runaway solution, parameters not meaningful."}` : ""}
      ${r.cls === "outside_range" ? "<b>Outside the catalogue range.</b> This fit passes the q cut but exceeds 250 mas. We retain the measurements for inspection and exclude it from detections." : ""}
      ${r.cls === "null" ? "Not detected: the pair parameters are those of the best (insignificant) pair model." : ""}</p>`;
  }

  // CfA mirrors: CDS Strasbourg is offline after a security incident (since 2026-11)
  const links = r.ra !== null && r.ra !== undefined ? `<p class="small">
    <a href="https://simbad.cfa.harvard.edu/simbad/sim-coo?Coord=${r.ra}%20${r.dec}&Radius=5&Radius.unit=arcsec" target="_blank" rel="noopener">SIMBAD (5″)</a> ·
    <a href="https://vizier.cfa.harvard.edu/viz-bin/VizieR?-c=${r.ra}%20${r.dec}&-c.rs=5&-source=B/wds/wds" target="_blank" rel="noopener">WDS (5″)</a> ·
    <a href="https://aladin.cds.unistra.fr/AladinLite/?target=${r.ra}%20${r.dec}&fov=0.05" target="_blank" rel="noopener">Aladin Lite</a></p>` : "";

  box.innerHTML = head + `<div class="src-grid">
    <div><div class="card"><h3 style="margin-top:0">Source</h3>${star}${links}</div>
      ${r.status === "ok" ? `<div class="card" style="margin-top:1rem"><h3 style="margin-top:0">Relative position of the fainter component</h3>${sky(r)}
        <p class="note">Primary at the origin, north up, east left. Lines: fitted relative tracks over the DR4 interval
        (2014.6–2020.0), solid = linear motion, dashed = with acceleration; the preferred model is drawn bold. Dot and ellipse:
        position at the reference epoch with its 1σ error (preferred model); dashed circle: mirror position.</p></div>` : ""}</div>
    <div>${r.status === "ok" ? `<div class="card"><h3 style="margin-top:0">Pair fit</h3>${fit}</div>` : ""}</div></div>`;
}

async function showResidual(box, k) {
  const sec = box.querySelector(".residual");
  const d = sec && await loadRmap(`${VERSIONS[k].plots}/${sid}.rmap`).catch(() => null);
  if (!d) return null;
  sec.hidden = false;
  return residualViewer(sec.querySelector(".rmap"), d, viewer);
}

// both fits side by side, plus the Kepler checks of the acceleration fit
function models(r) {
  if (r.lin_rho === null || r.lin_rho === undefined) return "";
  const q = r.model === "quad";
  const val = (p, name, nd, unit = "") => {
    const x = r[p + name], e = r[p + "e_" + name];
    if (x === null || x === undefined) return "–";
    return `${fmt(x, nd)}${e !== null && e !== undefined ? ` ± ${fmt(e, nd)}` : ""}${unit ? " " + unit : ""}`;
  };
  const row = (label, f) => `<tr><td>${label}</td><td${q ? "" : ` class="pref"`}>${f("lin_")}</td><td${q ? ` class="pref"` : ""}>${f("quad_")}</td></tr>`;
  const chi = p => fmt(p === "lin_" ? r.chi2_lin : r.chi2_quad, 0);
  const table = `<table class="kv cmp">
    <tr><th></th><th${q ? "" : ` class="pref"`}>linear${q ? "" : " (preferred)"}</th><th${q ? ` class="pref"` : ""}>with acceleration${q ? " (preferred)" : ""}</th></tr>
    ${row("Δχ²/N_win", p => fmt(r[p + "dchi2_win"], 2))}
    ${row("χ²", chi)}
    ${row("ρ", p => val(p, "rho", 1, "mas"))}
    ${row("PA", p => val(p, "pa", 1, "°"))}
    ${row("Δα*", p => val(p, "dra", 1, "mas"))}
    ${row("Δδ", p => val(p, "ddec", 1, "mas"))}
    ${row("f", p => val(p, "f", 3))}
    ${row("μ_α*", p => val(p, "mu_ra", 2, "mas/yr"))}
    ${row("μ_δ", p => val(p, "mu_dec", 2, "mas/yr"))}
    ${row("a_α*", p => p === "lin_" ? "–" : val(p, "acc_ra", 2, "mas/yr²"))}
    ${row("a_δ", p => p === "lin_" ? "–" : val(p, "acc_dec", 2, "mas/yr²"))}
  </table>`;
  const kep = `<table class="kv">
    <tr><td>positions differ by</td><td>${fmt(r.lq_dpos, 1)} mas <span class="muted">(at tref; σ(pos) ≈ ${fmt(Math.hypot(r.e_dra, r.e_ddec), 1)} mas)</span></td></tr>
    <tr><td>angle(a, −ρ)</td><td>${fmt(r.quad_acc_angle, 0)}° <span class="muted">(Kepler: 0°, a points to the primary)</span></td></tr>
    <tr><td>tangential a</td><td>${fmt(r.quad_acc_tan_sig, 1)} σ <span class="muted">(Kepler: ~0)</span></td></tr>
    <tr><td>mass needed</td><td>${r.quad_mdyn_min === null || r.quad_mdyn_min === undefined ? "– (no parallax)" : `≥ ${fmt(r.quad_mdyn_min, r.quad_mdyn_min < 10 ? 2 : 0)} M☉`}
      <span class="muted">(for |a| at r = ρ; plausible: below the system mass)</span></td></tr></table>`;
  return `<h3>Linear vs. accelerated motion</h3>${table}
    <p class="note">Both models are fitted to every source; the preferred one supplies the values above. Acceleration checks
    (a constant acceleration only approximates the orbit over the 5.5 yr):</p>${kep}`;
}

function track(p, r) {
  const T0 = 2014.57, T1 = 2020.05, pts = [];
  for (let k = 0; k <= 60; k++) {
    const t = T0 + (T1 - T0) * k / 60, tau = t - r.tref, a = 0.5 * tau * tau;
    pts.push([r[p + "dra"] + r[p + "mu_ra"] * tau + a * (r[p + "acc_ra"] || 0),
              r[p + "ddec"] + r[p + "mu_dec"] * tau + a * (r[p + "acc_dec"] || 0)]);
  }
  return pts;
}

function sky(r) {
  const S = 300, c = S / 2;
  const both = r.lin_dra !== null && r.lin_dra !== undefined;
  const pref = both ? (r.model === "quad" ? "quad_" : "lin_") : "";
  const other = pref === "quad_" ? "lin_" : "quad_";
  const pts = track(pref, r), pts2 = both ? track(other, r) : [];
  const ext = Math.max(r.rho * 1.25, ...pts.map(p => Math.hypot(...p)), ...pts2.map(p => Math.hypot(...p)), 20);
  const sc = (S / 2 - 22) / ext;
  const X = x => c - x * sc, Y = y => c - y * sc;   // east left
  const path = P => P.map((p, k) => `${k ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
  const nice = [1, 2, 5, 10, 20, 50, 100, 200, 500].find(s => s * sc > 40) || 500;
  const ex = Math.max(r.e_dra * sc, 1.5), ey = Math.max(r.e_ddec * sc, 1.5);
  const dash = p => p === "quad_" ? ` stroke-dasharray="6 3"` : "";
  const legend = both ? `<g class="legend">
      <line class="track" x1="${S - 92}" y1="14" x2="${S - 70}" y2="14"${dash(pref)}/><text x="${S - 66}" y="18">${pref === "lin_" ? "linear" : "accel."}</text>
      <line class="track2" x1="${S - 92}" y1="30" x2="${S - 70}" y2="30"${dash(other)}/><text x="${S - 66}" y="34">${other === "lin_" ? "linear" : "accel."}</text></g>` : "";
  return `<svg class="sky" viewBox="0 0 ${S} ${S}" width="100%" style="max-width:${S}px">
    <line class="axis" x1="${c}" y1="8" x2="${c}" y2="${S - 8}"/><line class="axis" x1="8" y1="${c}" x2="${S - 8}" y2="${c}"/>
    <text x="${c + 4}" y="16">N</text><text x="12" y="${c - 4}">E</text>
    <circle class="mirror" cx="${X(-r.dra)}" cy="${Y(-r.ddec)}" r="5"/>
    ${both ? `<path class="track2" d="${path(pts2)}"${dash(other)}/>` : ""}
    <path class="track" d="${path(pts)}"${dash(pref)}/>${legend}
    <ellipse class="ell" cx="${X(r.dra)}" cy="${Y(r.ddec)}" rx="${ex}" ry="${ey}"/>
    <circle class="comp" cx="${X(r.dra)}" cy="${Y(r.ddec)}" r="4.5"/>
    <circle class="prim" cx="${c}" cy="${c}" r="4"/>
    <line class="axis" x1="${S - 14 - nice * sc}" y1="${S - 14}" x2="${S - 14}" y2="${S - 14}" style="stroke:var(--text-secondary);stroke-width:2"/>
    <text x="${S - 14 - nice * sc / 2}" y="${S - 19}" text-anchor="middle">${nice} mas</text></svg>`;
}

// v1: very red stars and LPVs give false close pairs in this region; detections there are suspect
function fakeRegion(r) {
  const R = M.rules, where = `(ρ < ${R.red_rho} mas${R.red_f ? `, f > ${R.red_f}` : ""})`;
  if (!(r.rho < R.red_rho && r.f > R.red_f)) return `This fit lies outside the region where such stars give false pairs ${where}.`;
  return `This fit lies in the region where such stars give false pairs ${where}${r.cls === "suspect" ? ", hence suspect" : ""}.`;
}

function warnNote(r) {
  if (!r.warn) return "";
  // inside the function: the page renders at top level before a module-level const would be initialised
  const WARN = {
    dr4_secondary: "This star is the secondary of a resolved DR4 pair. Light from the brighter neighbour may bias the fit.",
    near_neighbour: () => `DR4 resolves a companion within ${M.rules.neighbour}″. Its light crosses the edge of the window at some scan angles (slanted streaks in the residual map) and can produce or distort a close pair.`,
    poor_fit: () => `The pair model leaves a reduced χ² above ${M.rules.poor_fit} (median ${version === 1 ? 0.3 : 0.2}): light from a neighbour, saturation or a wrong model. Check the residual map.`,
    weak: "Accepted only with the larger null sample. The companion is probably real, but for half of these pairs its position or flux ratio does not reproduce between the two halves of the mission.",
    red: () => `Very red star (BP−RP > ${M.rules.red_bprp}). ${M.rules.red_rho ? fakeRegion(r) : "Few such single stars could be tested. Below 40 mas they may look like close pairs more often than others."}`,
    lpv: () => `DR4 long-period variable.${M.rules.red_lpv ? " " + fakeRegion(r) : ""}`,
    faint_close: () => `Faint companion (f < ${M.rules.f_faint}) closer than ${M.rules.faint_close} mas: in injections such fits are often misplaced; treat the position as unreliable.`,
    faint_wide: () => `Faint companion (f < ${M.rules.faint_wide_f}) beyond ${M.rules.faint_wide} mas: in injections ρ comes out too small (fits near 115 mas for 180 mas injected).`,
  };
  const items = r.warn.split(",").map(w => WARN[w] ? `<li><b>${esc(w)}</b>: ${typeof WARN[w] === "function" ? WARN[w]() : WARN[w]}</li>` : `<li>${esc(w)}</li>`);
  return `<div class="note"><b>Warnings</b> (do not change the class):<ul>${items.join("")}</ul></div>`;
}

await show(version);
if (candidate) {
  const box = document.getElementById("planet");
  await renderPlanet(box, candidate, !!r);
  if (location.hash === "#candidate") document.getElementById("candidate")?.scrollIntoView();
}
