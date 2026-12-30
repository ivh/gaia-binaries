// The DR4 planet candidates: data access, verdicts and the star page (data: scripts/planet_site.py).
import { fmt, esc, css } from "./common.js";
import { loadRmap, residualViewer } from "./resid.js";

export const DATA = "data/planets";
// colour, plot symbol and one-line meaning of each verdict, in the order of the menus
export const VERDICT = {
  pair: { label: "luminous companion", colour: "--series-1", symbol: "circle",
    text: "The images show the light of a companion that follows the DR4 orbit at the separation expected for two similar stars. This is most likely a pair of stars, not a star with a planet or brown dwarf." },
  pair_orbit: { label: "luminous companion, DR4 orbit doubtful", colour: "--series-2", symbol: "diamond",
    text: "The images show a strong companion that does not follow the DR4 orbit. A single, usually longer orbit explains both the images and the epoch astrometry, so we count this star as a pair." },
  signal: { label: "unclear signal", colour: "--series-3", symbol: "square",
    text: "A second star improves the fit to the images, but it does not follow the DR4 orbit well enough or its separation is not the expected one. It can be a pair with a wrong DR4 orbit, a third star around a real planet host, or an error of our LSF." },
  none: { label: "no light from a companion", colour: "--null", symbol: "circle",
    text: "Two similar stars on the DR4 orbit would be far enough apart to show in the images, and they do not. This makes a pair of similar stars unlikely, but does not confirm a planet: a faint companion star would also go unseen." },
  close: { label: "too close to tell", colour: "--null", symbol: "x",
    text: "Even two similar stars on the DR4 orbit would stay so close together that the images could hardly show them. The test says nothing about the nature of the companion." },
};

let _meta;
export function planetMeta() {
  return _meta ??= fetch(`${DATA}/meta.json`, { cache: "no-cache" }).then(r => { if (!r.ok) throw new Error(`planets: ${r.status}`); return r.json(); });
}

async function part(name) {
  const m = await planetMeta();
  const r = await fetch(`${DATA}/${name}.json?v=${encodeURIComponent(m.built)}`);
  if (!r.ok) throw new Error(`planets/${name}: ${r.status}`);
  return r.json();
}

export const planetTable = () => part("table");

// all we know about one candidate, null for any other star
export async function planetRow(sid) {
  if (!/^\d{1,19}$/.test(sid)) return null;
  const m = await planetMeta();
  return (await part(Number((BigInt(sid) >> 35n) % BigInt(m.buckets))))[sid] ?? null;
}

const has = x => x !== null && x !== undefined;
const pm = (r, k, nd, unit = "") => has(r[k]) ? `${fmt(r[k], nd)}${has(r[`e_${k}`]) ? ` ± ${fmt(r[`e_${k}`], nd)}` : ""}${unit ? ` ${unit}` : ""}` : "–";
const tip = (label, t) => `<td><span class="tip" title="${esc(t)}">${label}</span></td>`;

export function verdictBadge(v) {
  return `<span class="badge"><span class="dot" style="background:var(${VERDICT[v].colour})"></span>${VERDICT[v].label}</span>`;
}

const REFERENCE = { Petigura2026: "Petigura et al. 2026", Stefansson2025: "Stefánsson et al. 2025", Kalinowski2026: "Kalinowski et al. 2026" };
const SPEC = { SB2: "double-lined: two stars", single: "single-lined", companion: "confirmed planet or brown dwarf" };

// the page of a candidate; inCatalogue: the star also has a fit of the pair catalogue above
export async function renderPlanet(box, r, inCatalogue) {
  const sid = r.source_id, R = (await planetMeta()).rules, ok = b => b ? "✓" : "✗";
  const head = inCatalogue ? `<h2 id="candidate">DR4 planet candidate ${esc(r.gaia_candidate_id)}</h2>` : `<h1><span class="mono">Gaia DR4 ${sid}</span></h1>`;
  const ratio = r.size / r.expected, near = Math.abs(Math.log(ratio)) < Math.log(R.factor), copies = Math.round(18 * r.rank);
  const extra = [];
  if (r.wd_candidate) extra.push("<b>Candidate white dwarf</b> by its colour and brightness. The expected separation assumes 0.65 M☉ for each star. Few stars as blue as this define our LSF.");
  if (r.third) extra.push("The images show a strong companion, but one orbit does not explain both the images and the epoch astrometry. It may be a <b>third star</b> around a closer pair or a planet host.");
  if (r.orbit === "faint") extra.push("The companion is <b>fainter than expected</b> for two main-sequence stars whose photocentre moves so little. It can be a false alarm or an unrelated or third star.");
  if (r.orbit === "images") extra.push("The orbit below comes <b>from the images alone</b>, because they disagree with the DR4 orbit.");
  if (r.verdict === "pair" && r.orbit === "none") extra.push("The images disagree with details of the DR4 orbit, and we found no other well-determined one.");
  if (r.verdict === "pair" && r.bp_rp < 1.7 && r.g < 13 && r.spec !== "SB2") extra.push("<b>Check before use:</b> 1.1 % of single stars pass the test at this brightness and colour. As few of these candidates are pairs, about a third of the flagged ones can be false alarms.");
  if (r.verdict === "none" && r.bp_rp > 1.7 && r.g > 13 && r.g < 17) extra.push("About 59 % of the testable candidates of this colour and brightness are pairs of stars, and the test misses some of them.");
  const why = inCatalogue ? `<p class="note"><b>Why this can differ from the catalogue above.</b> The catalogue searches for a companion without knowing its orbit, and describes its motion by a line or a parabola.
    Here the DR4 orbit is given and only its scale and the flux ratio are free. This is more sensitive to close pairs with periods of a few years, but only if the DR4 orbit is right.</p>` : "";

  const star = `<table class="kv">
    <tr><td>DR4 candidate</td><td>${esc(r.gaia_candidate_id)}</td></tr>
    <tr>${tip("selected by", "origin in gaia_exoplanet_candidates")}<td>${esc(r.origin.replaceAll(";", ", "))}</td></tr>
    <tr>${tip("DR4 period", "of the photocentre orbit")}<td>${fmt(r.period_yr, 2)} yr</td></tr>
    <tr><td>DR4 eccentricity</td><td>${fmt(r.eccentricity, 2)}</td></tr>
    <tr><td>G</td><td>${fmt(r.g, 2)} mag</td></tr><tr><td>BP−RP</td><td>${fmt(r.bp_rp, 2)} mag</td></tr>
    <tr>${tip("M_G", "from the parallax, without extinction")}<td>${fmt(r.abs_g, 2)} mag</td></tr><tr><td>parallax</td><td>${fmt(r.parallax, 3)} mas</td></tr>
    <tr><td>spectroscopy</td><td>${r.spec ? `${SPEC[r.spec] || esc(r.spec)}${r.spec_note ? ` (${esc(r.spec_note)})` : ""} <span class="muted">${esc(REFERENCE[r.spec_reference] || r.spec_reference)}</span>` : "–"}</td></tr></table>
    <p class="small"><a href="https://simbad.cfa.harvard.edu/simbad/sim-coo?Coord=${r.ra}%20${r.dec}&Radius=5&Radius.unit=arcsec" target="_blank" rel="noopener">SIMBAD (5″)</a> ·
    <a href="https://aladin.cds.unistra.fr/AladinLite/?target=${r.ra}%20${r.dec}&fov=0.05" target="_blank" rel="noopener">Aladin Lite</a></p>`;

  const test = `<table class="kv test">
    <tr>${tip("better than a single star", "gain: by how much the pair on the DR4 orbit lowers χ², per window")}<td>${ok(r.gain > R.gain)}</td><td><b>${fmt(r.gain, 2)}</b> per window</td><td class="muted">needs &gt; ${R.gain}</td></tr>
    <tr>${tip("follows the DR4 orbit", "The same orbit turned on the sky (11 copies) or shifted in time (7 copies) should not fit as well.")}<td>${ok(copies <= R.rank)}</td><td><b>${copies}</b> of 18 wrong orbits fit as well</td><td class="muted">at most ${R.rank}</td></tr>
    <tr>${tip("has the expected size", "largest separation on the sky: fitted, and expected for two similar stars of this brightness, period and parallax")}<td>${r.gain > R.gain ? ok(near) : "–"}</td>
      <td>${r.gain > R.gain ? `<b>${fmt(r.size, 0)}</b> mas, ` : ""}expected ${fmt(r.expected, 0)}${r.gain > R.gain ? "" : " mas"}</td><td class="muted">within a factor ${R.factor}</td></tr></table>`;

  const orbit = has(r.a) ? `<div class="card" style="margin-top:1rem"><h3 style="margin-top:0">Relative orbit</h3>${orbitPlot(r)}
      <p class="note">Star 2 around star 1 (origin), north up, east left. Thick: the time of the data, 2014.6–2020.0. Dot: 2017.5.</p>
      <table class="kv"><tr><td>source</td><td>${{ dr4: "DR4 orbit improved by the images", images: "images alone", faint: "DR4 orbit improved by the images" }[r.orbit]}</td></tr>
      <tr><td>quality</td><td>${r.good ? "well determined" : "poorly determined"}${r.ambiguous ? ", another period fits almost as well" : ""}</td></tr>
      <tr><td>period</td><td>${pm(r, "P_yr", 2, "yr")}</td></tr><tr><td>semi-major axis</td><td>${pm(r, "a", 1, "mas")}</td></tr><tr><td>eccentricity</td><td>${pm(r, "e", 2)}</td></tr>
      <tr><td>inclination</td><td>${pm(r, "i", 0, "°")}</td></tr>
      ${r.orbit === "faint" ? "" : `<tr><td>total mass</td><td>${pm(r, "mass", 2, "M☉")}</td></tr>`}
      <tr>${tip("light of star 2", "its share of the light of both stars")}<td>${pm(r, "light_fraction", 2)}</td></tr></table></div>` : "";

  box.innerHTML = `${head}<p>${verdictBadge(r.verdict)} ${inCatalogue ? "" : `<span class="badge">DR4 planet candidate ${esc(r.gaia_candidate_id)}</span> &nbsp; <span class="mono small">RA ${fmt(r.ra, 5)}°, Dec ${fmt(r.dec, 5)}° (J2017.5)</span>`}</p>
    <div class="src-grid"><div><div class="card"><h3 style="margin-top:0">${inCatalogue ? "Candidate" : "Source"}</h3>${star}</div>${orbit}</div>
    <div><div class="card"><h3 style="margin-top:0">Is the companion a star?</h3><p style="margin-top:0">${VERDICT[r.verdict].text}</p>
      ${extra.map(t => `<p class="note">${t}</p>`).join("")}${test}${why}
      <section class="evidence" hidden></section>
      <section class="residual" hidden><div class="rmap"></div><p class="note">Each row is one AF window; its along-scan samples (59 mas wide) are placed relative to the single-star centre, colour = residual / window flux.
      Left: data minus best single star. Right: data minus best pair. <i>DR4 orbit</i>: only scale and flux ratio fitted. <i>Relative orbit</i>: the one drawn on this page. <i>Accelerated</i>: free motion that ignores the DR4 orbit.</p></section>
      <p class="note missing" hidden>The residual map of this star is not available.</p>
      <p class="note">How the test works and how reliable it is: <a href="about.html#planets">Method</a>. All candidates: <a href="planets.html">overview</a>.</p></div></div></div>`;

  const d = await loadRmap(`plots_planets/${sid}.rmap`).catch(() => null);
  if (!d) { box.querySelector(".missing").hidden = false; return; }
  const ev = box.querySelector(".evidence"), rs = box.querySelector(".residual");
  ev.innerHTML = evidence(d.h.test, r, R); ev.hidden = false; hover(ev);
  rs.hidden = false; residualViewer(rs.querySelector(".rmap"), d);
}

// ------------------------------------------------------------------ plots
const steps = max => [1, 2, 5, 10, 20, 50, 100, 200].find(s => max / s <= 5) || 500;

// separation along scan of each transit against that on the DR4 orbit, and the gains of the wrong orbits
function evidence(t, r, R) {
  const W = 340, H = 300, L = 46, B = 40, T = 12, top = Math.max(20, ...t.pred, ...t.sep) * 1.08;
  const X = v => L + v / top * (W - L - 10), Y = v => H - B - Math.min(v, top) / top * (H - B - T), st = steps(top), ticks = [];
  for (let v = 0; v <= top; v += st) ticks.push(v);
  const n = t.sep.length;
  const a = `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-label="Separation along scan of ${n} transits against the DR4 orbit">
    ${ticks.map(v => `<line class="grid" x1="${L}" x2="${W - 10}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${v}</text><text x="${X(v)}" y="${H - B + 15}" text-anchor="middle">${v}</text>`).join("")}
    <line class="ref" x1="${X(0)}" y1="${Y(0)}" x2="${X(top)}" y2="${Y(top)}"/>
    ${t.sep.map((s, k) => `<line class="err" x1="${X(t.pred[k])}" x2="${X(t.pred[k])}" y1="${Y(t.lo[k])}" y2="${Y(t.hi[k])}"/>`).join("")}
    ${t.sep.map((s, k) => `<circle class="pt" cx="${X(t.pred[k])}" cy="${Y(s)}" r="4" data-t="${t.year[k].toFixed(2)}: ${fmt(s, 0)} mas (${fmt(t.lo[k], 0)}–${fmt(t.hi[k], 0)}), DR4 orbit ${fmt(t.pred[k], 0)} mas"/>`).join("")}
    <text class="ttl" x="${(L + W - 10) / 2}" y="${H - 6}" text-anchor="middle">on the DR4 orbit [mas]</text>
    <text class="ttl" transform="translate(12 ${(H - B + T) / 2}) rotate(-90)" text-anchor="middle">measured in the images [mas]</text></svg>`;

  // turned by 0…165° -> −90…75°; shifted by k/8 of a period -> −4/8…3/8
  const turned = [[0, t.gain], ...t.turned.map((g, k) => [15 * (k + 1), g])].map(([x, g]) => [x > 90 ? x - 180 : x, g]).sort((p, q) => p[0] - q[0]);
  const shifted = [[0, t.gain], ...t.shifted.map((g, k) => [(k + 1) / 8, g])].map(([x, g]) => [x > 0.5 ? x - 1 : x, g]).sort((p, q) => p[0] - q[0]);
  const max = Math.max(t.gain, R.gain, ...t.turned, ...t.shifted) * 1.1, h = 142;
  const small = (pts, x0, x1, tk, title, name) => {
    const X = v => L + (v - x0) / (x1 - x0) * (W - L - 10), Y = v => h - 34 - v / max * (h - 44);
    const lim = max > 40 * R.gain ? "" : `<line class="ref" x1="${L}" x2="${W - 10}" y1="${Y(R.gain)}" y2="${Y(R.gain)}"/>`;
    return `<svg viewBox="0 0 ${W} ${h}" class="chart" role="img" aria-label="Gain against ${title}">
      ${[0, max / 1.1].map(v => `<line class="grid" x1="${L}" x2="${W - 10}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${v === 0 ? 0 : +v.toPrecision(2)}</text>`).join("")}${lim}
      ${tk.map(([v, s]) => `<text x="${X(v)}" y="${h - 20}" text-anchor="middle">${s}</text>`).join("")}
      <path class="wrong" d="${pts.map((p, k) => `${k ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("")}"/>
      ${pts.map(([x, g]) => `<circle class="${x ? "wrong" : "pt"}" cx="${X(x)}" cy="${Y(g)}" r="${x ? 4 : 5.5}" data-t="${x ? name(x) : "DR4 orbit"}: gain ${fmt(g, 2)}"/>`).join("")}
      <text class="ttl" x="${(L + W - 10) / 2}" y="${h - 4}" text-anchor="middle">${title}</text>
      <text class="ttl" transform="translate(12 ${(h - 34) / 2 + 4}) rotate(-90)" text-anchor="middle">gain</text></svg>`;
  };
  const b = small(turned, -90, 90, [[-90, "−90°"], [-45, "−45°"], [0, "0"], [45, "45°"], [90, "90°"]], "orbit turned on the sky", x => `turned by ${x}°`);
  const c = small(shifted, -0.5, 0.5, [[-0.5, "−½"], [-0.25, "−¼"], [0, "0"], [0.25, "¼"], [0.5, "½"]], "orbit shifted in time [periods]", x => `shifted by ${x} periods`);
  return `<h3>Do the images follow the DR4 orbit?</h3><div class="ev"><figure>${a}</figure><figure>${b}${c}</figure></div><p class="mono small ev-info">&nbsp;</p>
    <p class="note">Left: separation of the two stars along scan in each of ${n} transits, from the shape of the image, against that on the DR4 orbit. ${t.seen
      ? `The orbit is scaled to the best fit, ${fmt(t.scale, 0)} mas at its widest. For a pair on this orbit the points follow the line.`
      : `The orbit is scaled to what two similar stars would show, ${fmt(t.scale, 0)} mas at its widest. Such a pair would follow the line, a single star stays near zero.`}
      Bars: range that the image allows. Right: gain of the DR4 orbit (large dot) and of the 18 wrong orbits${max > 40 * R.gain ? "" : `, dashed: limit of ${R.gain}`}. A real pair on this orbit peaks at zero.</p>`;
}

function hover(el) {
  const info = el.querySelector(".ev-info");
  el.querySelectorAll("[data-t]").forEach(c => {
    c.insertAdjacentHTML("beforeend", `<title>${c.dataset.t}</title>`);
    c.onpointerenter = () => info.textContent = c.dataset.t;
    c.onpointerleave = () => info.textContent = "\u00a0";
  });
}

function position(r, t) {
  const rad = Math.PI / 180, C = Math.cos, S = Math.sin, w = r.omega * rad, O = r.Omega * rad, ci = C(r.i * rad), m = 2 * Math.PI * (((t - r.T0) / r.P_yr) % 1);
  let E = m + r.e * S(m);
  for (let k = 0; k < 30; k++) E -= (E - r.e * S(E) - m) / (1 - r.e * C(E));
  const x = r.a * (C(E) - r.e), y = r.a * Math.sqrt(1 - r.e * r.e) * S(E);
  return [x * (C(w) * S(O) + S(w) * C(O) * ci) + y * (-S(w) * S(O) + C(w) * C(O) * ci), x * (C(w) * C(O) - S(w) * S(O) * ci) + y * (-S(w) * C(O) - C(w) * S(O) * ci)];  // east, north
}

function orbitPlot(r) {
  const S = 300, T0 = 2014.57, T1 = 2020.05, line = (a, b, n) => Array.from({ length: n + 1 }, (_, k) => position(r, a + (b - a) * k / n));
  const all = line(r.T0, r.T0 + r.P_yr, 240), seen = line(T0, Math.min(T1, T0 + r.P_yr), 240), now = position(r, 2017.5);
  const ext = Math.max(10, ...all.map(p => Math.hypot(...p))) * 1.08, sc = (S / 2 - 14) / ext, X = v => S / 2 - v * sc, Y = v => S / 2 - v * sc;
  const path = P => P.map((p, k) => `${k ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
  const nice = [1, 2, 5, 10, 20, 50, 100, 200, 500].find(s => s * sc > 40) || 500;
  return `<svg class="sky" viewBox="0 0 ${S} ${S}" width="100%" style="max-width:${S}px" role="img" aria-label="Relative orbit">
    <line class="axis" x1="${S / 2}" y1="8" x2="${S / 2}" y2="${S - 8}"/><line class="axis" x1="8" y1="${S / 2}" x2="${S - 8}" y2="${S / 2}"/><text x="${S / 2 + 4}" y="16">N</text><text x="12" y="${S / 2 - 4}">E</text>
    <path class="track2" d="${path(all)}"/><path class="track" d="${path(seen)}"/><circle class="prim" cx="${S / 2}" cy="${S / 2}" r="4"/><circle class="comp" cx="${X(now[0])}" cy="${Y(now[1])}" r="4.5"/>
    <line x1="${S - 14 - nice * sc}" y1="${S - 14}" x2="${S - 14}" y2="${S - 14}" style="stroke:var(--text-secondary);stroke-width:2"/><text x="${S - 14 - nice * sc / 2}" y="${S - 19}" text-anchor="middle">${nice} mas</text></svg>`;
}

export const verdictColour = v => css(VERDICT[v].colour);
