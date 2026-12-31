// Shared helpers: metadata, lazily loaded binary columns, per-source shards, formatting, theme.

// Published versions of the catalogue. Only the page of a star can show an earlier one, everything else shows CURRENT.
export const CURRENT = 2;
export const VERSIONS = {
  2: { data: "data", plots: "plots_v2" },
  1: { data: "data_v1", plots: "plots", paper: "https://arxiv.org/abs/2612.32202v1" },
};
const _meta = {};
const _cols = new Map();

export async function meta(version = CURRENT) {
  // always ask the server whether it changed: everything else is addressed by its build time
  _meta[version] ??= fetch(`${VERSIONS[version].data}/meta.json`, { cache: "no-cache" }).then(r => {
    if (!r.ok) throw new Error(`version ${version}: ${r.status}`);
    return r.json();
  });
  return _meta[version];
}

// address of a data file of a build, so that a cached file of an older build is never mixed in
async function dataUrl(path, version = CURRENT) {
  return `${VERSIONS[version].data}/${path}?v=${encodeURIComponent((await meta(version)).built)}`;
}

const KIND = { source_id: "i64", cls: "u8", model: "u8", sample: "u8" };

export function loadCol(name) {
  if (!_cols.has(name)) {
    const kind = KIND[name] || "f32";
    _cols.set(name, dataUrl(`col/${name}.${kind}`).then(u => fetch(u)).then(r => {
      if (!r.ok) throw new Error(`column ${name}: ${r.status}`);
      return r.arrayBuffer();
    }).then(b => kind === "i64" ? new BigInt64Array(b) : kind === "u8" ? new Uint8Array(b) : new Float32Array(b)));
  }
  return _cols.get(name);
}

export async function loadCols(names) {
  const arr = await Promise.all(names.map(loadCol));
  return Object.fromEntries(names.map((n, i) => [n, arr[i]]));
}

// all catalogue columns of one source, from the shard whose first id is <= sid
export async function sourceRow(sid, version = CURRENT) {
  const m = await meta(version);
  const id = BigInt(sid);
  let lo = 0, hi = m.shards.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (BigInt(m.shards[mid]) <= id) lo = mid; else hi = mid - 1;
  }
  const sh = await (await fetch(await dataUrl(`src/${lo}.json`, version))).json();
  const row = sh.rows.find(r => r[0] === String(sid));
  if (!row) return null;
  return Object.fromEntries(sh.cols.map((c, i) => [c, row[i]]));
}

// source_id of a random star: "pair" (main sample of the targets) or "any" fitted star, control sample included
export async function randomSource(kind) {
  const m = await meta();
  const [cls, sample] = await Promise.all([loadCol("cls"), loadCol("sample")]);
  const pair = m.classes.findIndex(c => c.id === "pair");
  let k;
  do k = Math.floor(Math.random() * cls.length); while (kind === "pair" && !(cls[k] === pair && (sample[k] & 1)));
  // eight bytes are enough; servers without range support send the whole column
  const r = await fetch(await dataUrl("col/source_id.i64"), { headers: { Range: `bytes=${8 * k}-${8 * k + 7}` } });
  if (!r.ok) throw new Error(`source_id: ${r.status}`);
  return new BigInt64Array(await r.arrayBuffer())[r.status === 206 ? 0 : k].toString();
}

export function fmt(v, nd = 2) {
  if (v === null || v === undefined || (typeof v === "number" && !isFinite(v))) return "–";
  if (typeof v !== "number") return String(v);
  if (Math.abs(v) >= 1e5 || (Math.abs(v) < 1e-3 && v !== 0)) return v.toExponential(2);
  return v.toFixed(nd);
}

// as fmt, but with more decimals where rounding would put v on the other side of the cut
export function fmtCut(v, cut, nd) {
  let s = fmt(v, nd);
  while (typeof v === "number" && isFinite(v) && nd < 8 && (+s < cut) !== (v < cut)) s = v.toFixed(++nd);
  return s;
}

export function colInfo(m, name) {
  return m.columns.find(c => c.name === name) || { name, label: name, unit: "", nd: 2 };
}

export function axisTitle(m, name) {
  const c = colInfo(m, name);
  return c.unit ? `${c.label} [${c.unit}]` : c.label;
}

export function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export const CLASS_VAR = ["--series-1", "--series-2", "--null", "--null"];

export function classColour(k) {
  return css(CLASS_VAR[k]);
}

export function initTheme(onChange) {
  const saved = localStorage.getItem("theme");
  if (saved) document.documentElement.dataset.theme = saved;
  const b = document.querySelector("button.theme");
  if (b) b.onclick = () => {
    const dark = css("color-scheme") === "dark";
    document.documentElement.dataset.theme = dark ? "light" : "dark";
    localStorage.setItem("theme", document.documentElement.dataset.theme);
    onChange && onChange();
  };
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => onChange && onChange());
}

export function plotLayoutBase() {
  const text = css("--text-primary"), sec = css("--text-secondary"), grid = css("--grid");
  const ax = { gridcolor: grid, zerolinecolor: grid, linecolor: css("--border"), tickcolor: css("--border"),
               color: sec, title: { font: { color: text, size: 13 } } };
  return {
    paper_bgcolor: css("--surface-1"), plot_bgcolor: css("--surface-1"),
    font: { family: "system-ui, sans-serif", size: 12, color: sec },
    margin: { l: 64, r: 20, t: 16, b: 52 }, xaxis: { ...ax }, yaxis: { ...ax },
    legend: { orientation: "h", y: 1.02, yanchor: "bottom", x: 0, font: { color: text } },
    hoverlabel: { font: { family: "ui-monospace, monospace", size: 12 } },
    dragmode: "select",
  };
}

export function esc(s) {
  return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

// source_id of what was typed into a search field: a DR4 source_id or the number of a planet candidate (Gaia-ASOI-01072). null if it is neither
export async function lookup(text) {
  const v = text.trim().replace(/^Gaia\s*DR4\s*/i, "");
  if (/^\d+$/.test(v)) return v;
  const m = v.match(/^(?:Gaia-)?ASOI-?(\d+)$/i);
  if (!m) return null;
  const { planetTable } = await import("./planet.js");
  const t = await planetTable(), k = t.gaia_candidate_id.indexOf(`Gaia-ASOI-${m[1].padStart(5, "0")}`);
  return k < 0 ? null : t.source_id[k];
}

// the search field of a page; go: what to do with a source_id
export function initSearch(go = id => location.href = `source.html?id=${id}`) {
  const form = document.getElementById("go"), field = document.getElementById("goid");
  field.oninput = () => field.setCustomValidity("");
  form.onsubmit = async e => {
    e.preventDefault();
    const id = await lookup(field.value).catch(() => null);
    if (id) return go(id);
    field.setCustomValidity("Enter a Gaia DR4 source_id or a candidate such as Gaia-ASOI-01072"); field.reportValidity();
  };
}
