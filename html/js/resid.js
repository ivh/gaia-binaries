// Interactive residual maps from the .rmap files (format: scripts/site_plots.py).
import { css } from "./common.js";

const TYPES = { "<f8": Float64Array, "<f4": Float32Array, "<i8": BigInt64Array, "|u1": Uint8Array, "|i1": Int8Array };

export async function loadRmap(url) {
  const r = await fetch(url);
  if (!r.ok) return null;
  let buf = new Uint8Array(await r.arrayBuffer());
  // the web server may already have undone the gzip (Content-Encoding)
  if (buf[0] === 0x1f && buf[1] === 0x8b)
    buf = new Uint8Array(await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  if (new TextDecoder().decode(buf.subarray(0, 4)) !== "RMAP") return null;
  const n = new DataView(buf.buffer, buf.byteOffset).getUint32(4, true);
  const h = JSON.parse(new TextDecoder().decode(buf.subarray(8, 8 + n)));
  let off = 8 + n + (-(8 + n) & 7);
  const a = {};
  for (const [name, dt, shape] of h.arrays) {
    const T = TYPES[dt], len = shape.reduce((x, y) => x * y, 1);
    a[name] = new T(buf.slice(off, off + len * T.BYTES_PER_ELEMENT).buffer);
    off += len * T.BYTES_PER_ELEMENT; off += -off & 7;
  }
  const [s, R] = h.code, k = Math.asinh(R / s) / 127;
  const lut = new Float32Array(256);
  for (let c = -128; c < 128; c++) lut[c & 255] = c === -128 ? NaN : s * Math.sinh(c * k);
  const nb = h.arrays.find(x => x[0] === "map_single")[2][1], maps = {};
  for (const name of Object.keys(a).filter(x => x.startsWith("map_")))
    maps[name.slice(4)] = fill(Float32Array.from(a[name], c => lut[c & 255]), nb, Math.round(29.5 / h.dx));
  return { h, w: a, maps, nb };
}

// AL samples are 59 mas wide but land in single 10-mas bins: show each across its width (nearest sample within r bins)
function fill(D, nb, r) {
  const out = D.slice();
  for (let o = 0; o < D.length; o += nb)
    for (let j = 0; j < nb; j++) {
      if (D[o + j] === D[o + j]) continue;
      for (let s = 1; s <= r; s++) {
        if (j - s >= 0 && D[o + j - s] === D[o + j - s]) { out[o + j] = D[o + j - s]; break; }
        if (j + s < nb && D[o + j + s] === D[o + j + s]) { out[o + j] = D[o + j + s]; break; }
      }
    }
  return out;
}

// matplotlib RdBu_r anchors
const RDBU = ["#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7", "#fddbc7", "#f4a582", "#d6604d", "#b2182b", "#67001f"]
  .map(c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16)));
const CMAP = Array.from({ length: 256 }, (_, i) => {
  const t = i / 255 * 10, j = Math.min(9, Math.floor(t)), u = t - j;
  return RDBU[j].map((v, q) => Math.round(v + (RDBU[j + 1][q] - v) * u));
});
const MODEL = { lin: "linear motion", quad: "with acceleration", dr4: "on the DR4 orbit", orbit: "relative orbit" }, BUTTON = { lin: "linear", quad: "accelerated", dr4: "DR4 orbit", orbit: "relative orbit" };
const SORTS = {
  theta: { label: "scan angle", key: (d, k) => d.w.theta[k] },
  time: { label: "time", key: (d, k) => d.w.year[k] },
  ccd: { label: "CCD", title: "FoV, CCD row, AF strip", key: (d, k) => d.w.fov[k] * 1e4 + d.w.row[k] * 100 + d.w.strip[k] + d.w.year[k] / 1e4 },
};
const M = { l: 54, r: 8, t: 22, b: 40, gap: 12 };

// st: choices shared by the viewers of a star (its versions), so that both show the same rows and colours. Returns a function that redraws with them.
export function residualViewer(el, d, st = {}) {
  const models = d.h.models.map(m => m.name);
  st.sort ??= "theta"; st.gain ??= 0; st.vmax ??= d.h.vmax;
  let hover = null;
  const model = () => st.model in d.maps ? st.model : d.h.chosen in d.maps ? d.h.chosen : models[0];
  el.innerHTML = `<div class="controls rm-ctl">
      <b>Residual map</b>
      <span title="pair model">${models.map(m => `<button class="btn" data-m="${m}">${BUTTON[m] || m}${m === d.h.chosen ? " (preferred)" : ""}</button>`).join(" ")}</span>
      <label>rows by <select>${Object.entries(SORTS).map(([k, s]) => `<option value="${k}"${s.title ? ` title="${s.title}"` : ""}>${s.label}</option>`).join("")}</select></label>
      <label title="colour scale: residual / window flux">colour <input type="range" min="-3" max="2" step="0.25" value="0" style="vertical-align:middle;width:5.5rem">
        <span style="display:inline-block;vertical-align:middle;width:4.5rem;height:0.6rem;border-radius:2px;background:linear-gradient(to right, ${RDBU.map(c => `rgb(${c})`).join(", ")})"></span>
        <span class="mono lim"></span></label></div>
    <canvas style="width:100%;height:440px;display:block;touch-action:none"></canvas>
    <div class="mono small rm-info" style="min-height:2.6em;white-space:pre-wrap"></div>`;
  const cv = el.querySelector("canvas"), info = el.querySelector(".rm-info");
  const base = document.createElement("canvas");
  let geo = null, order = null;

  el.querySelectorAll("button[data-m]").forEach(b => b.onclick = () => { st.model = b.dataset.m; draw(); });
  el.querySelector("select").onchange = e => { st.sort = e.target.value; draw(); };
  el.querySelector("input").oninput = e => { st.gain = +e.target.value; draw(); };

  function sortOrder() {
    const key = SORTS[st.sort].key, idx = Array.from({ length: d.h.nw }, (_, k) => k);
    const kv = idx.map(k => key(d, k));
    return idx.sort((a, b) => kv[a] - kv[b]);
  }

  function panelImage(ctx, D, x0, y0, wd, hd, lim) {
    const img = ctx.createImageData(wd, hd), px = img.data, NW = d.h.nw, nb = d.nb;
    const row = new Float32Array(nb), cnt = new Uint16Array(nb), col = Array.from({ length: wd }, (_, x) => Math.floor(x * nb / wd));
    for (let y = 0; y < hd; y++) {
      const yy = hd - 1 - y;   // first row of the order at the bottom
      const k0 = Math.floor(yy * NW / hd), k1 = Math.max(k0 + 1, Math.floor((yy + 1) * NW / hd));
      row.fill(0); cnt.fill(0);
      for (let k = k0; k < k1; k++) {
        const o = order[k] * nb;
        for (let j = 0; j < nb; j++) { const v = D[o + j]; if (v === v) { row[j] += v; cnt[j]++; } }
      }
      for (let x = 0; x < wd; x++) {
        const j = col[x], p = 4 * (y * wd + x);
        if (!cnt[j]) continue;
        const c = CMAP[Math.max(0, Math.min(255, Math.round((row[j] / cnt[j] / lim + 1) * 127.5)))];
        px[p] = c[0]; px[p + 1] = c[1]; px[p + 2] = c[2]; px[p + 3] = 255;
      }
    }
    ctx.putImageData(img, x0, y0);
  }

  function yTicks(ph) {
    const out = [], NW = d.h.nw, key = k => SORTS[st.sort].key(d, order[k]);
    const at = k => M.t + ph * (1 - k / NW);
    if (st.sort === "ccd") {
      const grp = k => d.w.fov[order[k]] * 10 + d.w.row[order[k]];
      let lastY = 1e9;
      for (let k0 = 0, k1; k0 < NW; k0 = k1) {
        for (k1 = k0 + 1; k1 < NW && grp(k1) === grp(k0); k1++);
        const y = at((k0 + k1) / 2), w = order[k0];
        if (lastY - y >= 12) { out.push([y, `F${d.w.fov[w]} R${d.w.row[w]}`]); lastY = y; }
      }
      return out;
    }
    // rows are not uniform in the sort key: label evenly spaced rows with their own value
    const n = Math.max(2, Math.floor(ph / 45));
    for (let i = 0; i < n; i++) {
      const k = Math.round(i * (NW - 1) / (n - 1)), w = order[k];
      out.push([at(k + 0.5), st.sort === "theta" ? `${d.w.theta[w].toFixed(0)}°` : d.w.year[w].toFixed(2)]);
    }
    return out;
  }

  function draw() {
    const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    if (!W) return;
    for (const c of [cv, base]) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    const ctx = base.getContext("2d");
    order = sortOrder();
    const lim = st.vmax * 2 ** st.gain;
    el.querySelector("select").value = st.sort; el.querySelector("input").value = st.gain;
    el.querySelector(".lim").textContent = `±${lim.toPrecision(2)}`;
    el.querySelectorAll("button[data-m]").forEach(b => b.style.fontWeight = b.dataset.m === model() ? 700 : 400);
    const pw = (W - M.l - M.r - M.gap) / 2, ph = H - M.t - M.b;
    geo = { pw, ph, x: [M.l, M.l + pw + M.gap] };
    const text = css("--text-primary"), sec = css("--text-secondary"), border = css("--border");
    const m = d.h.models.find(x => x.name === model());
    const narrow = pw < 260;
    const c1 = m.chi2_single.toFixed(0);
    const titles = narrow ? [`single star (χ² ${c1})`, `pair (χ² ${m.chi2.toFixed(0)})`]
      : [`data − best single star   (χ² ${c1})`, `data − pair, ${MODEL[model()] || model()}   (χ² ${m.chi2.toFixed(0)})`];
    [d.maps.single, d.maps[model()]].forEach((D, p) =>
      panelImage(ctx, D, Math.round(geo.x[p] * dpr), Math.round(M.t * dpr), Math.round(pw * dpr), Math.round(ph * dpr), lim));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.font = "12px system-ui, sans-serif"; ctx.lineWidth = 1;
    const x0 = d.h.x0 - d.h.dx / 2, span = d.nb * d.h.dx;
    for (let p = 0; p < 2; p++) {
      const px = geo.x[p];
      ctx.strokeStyle = border; ctx.strokeRect(px + 0.5, M.t + 0.5, pw - 1, ph - 1);
      ctx.fillStyle = text; ctx.textAlign = "center"; ctx.fillText(titles[p], px + pw / 2, M.t - 7);
      ctx.fillStyle = sec;
      for (const t of narrow ? [-400, 0, 400] : [-400, -200, 0, 200, 400]) {
        const x = px + (t - x0) / span * pw;
        ctx.fillRect(x, M.t + ph, 1, 4);
        ctx.textAlign = t === -400 ? "left" : t === 400 ? "right" : "center";
        ctx.fillText(t, x, M.t + ph + 16);
      }
    }
    ctx.textAlign = "center"; ctx.fillStyle = sec;
    ctx.fillText("AL offset from single-star centre [mas]", M.l + pw + M.gap / 2, M.t + ph + 32);
    ctx.textAlign = "right";
    for (const [y, lab] of yTicks(ph)) { ctx.fillRect(M.l - 4, y, 4, 1); ctx.fillText(lab, M.l - 6, y + 4); }
    overlay();
  }

  function overlay() {
    const ctx = cv.getContext("2d"), dpr = window.devicePixelRatio || 1;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(base, 0, 0);
    if (!hover) {
      info.textContent = `${d.h.nw} AF windows. Hover over a map for a window's time, scan angle and CCD.`;
      return;
    }
    const { k, j, y } = hover, w = order[k], nb = d.nb;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.strokeStyle = css("--text-primary"); ctx.globalAlpha = 0.6;
    for (const px of geo.x) ctx.strokeRect(px - 3.5, y - 1.5, geo.pw + 7, 3);
    ctx.globalAlpha = 1;
    const g = d.w.gate[w] & 255, flags = g & 0xf0 ? ` (flag bits 0x${(g & 0xf0).toString(16)})` : "";
    const val = v => v === v ? v.toFixed(4) : "–";
    const xb = d.h.x0 + j * d.h.dx;
    info.textContent = `window ${k + 1}/${d.h.nw}: ${d.w.year[w].toFixed(3)}, θ ${d.w.theta[w].toFixed(1)}°, FoV ${d.w.fov[w]}, ` +
      `CCD row ${d.w.row[w]}, AF${d.w.strip[w]}, gate ${g & 15}${flags}, transit ${d.w.tid[w]}\n` +
      `at ${xb.toFixed(0)} mas: single ${val(d.maps.single[w * nb + j])}, pair ${val(d.maps[model()][w * nb + j])}` +
      (d.h.nw > geo.ph ? `  (one pixel row averages ~${(d.h.nw / geo.ph).toFixed(1)} windows)` : "");
  }

  cv.addEventListener("pointermove", e => {
    if (!geo) return;
    const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const p = geo.x.findIndex(px => x >= px && x < px + geo.pw);
    if (p < 0 || y < M.t || y >= M.t + geo.ph) { if (hover) { hover = null; overlay(); } return; }
    const k = Math.min(d.h.nw - 1, Math.floor((1 - (y - M.t) / geo.ph) * d.h.nw));
    const j = Math.min(d.nb - 1, Math.floor((x - geo.x[p]) / geo.pw * d.nb));
    hover = { k, j, y: M.t + geo.ph * (1 - (k + 0.5) / d.h.nw) };
    overlay();
  });
  cv.addEventListener("pointerleave", () => { hover = null; overlay(); });
  // as tall as the window allows below the canvas top (as laid out at load), so the whole map fits on one screen
  const top = cv.getBoundingClientRect().top + window.scrollY;
  st.height ??= Math.round(Math.min(560, Math.max(340, window.innerHeight - top - 12)));
  cv.style.height = `${st.height}px`;
  new ResizeObserver(() => draw()).observe(cv);
  new MutationObserver(() => draw()).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => draw());
  draw();
  return draw;
}
