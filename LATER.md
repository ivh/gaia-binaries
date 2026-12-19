# Open points

Done items are removed; see git history (last long version: 8eda1f5).

## State (2026-12-18 evening)
arXiv submitted (astro-ph.SR, cross-list IM, CC BY 4.0), announced Monday 2026-12-21. Zenodo record published:
10.5281/zenodo.25374000 (concept 10.5281/zenodo.25373999), one tar built from c85a558 (`data/release/gaia_dr4_pairs_c85a558.tar`).
GitHub repository public, main at c85a558.

## Monday, once the paper is announced
1. Zenodo metadata (edit, no new version): arXiv ID as related identifier "is supplement to" and in place of
   "(arXiv identifier to follow)" in the description; also version "1.0", keywords, GitHub URL as "is supplemented by".
2. Link the paper from the site (`html/index.html`, "in preparation" in `html/about.html`, `html/download.html`), from `README.md`,
   `scripts/release_README.md` (with the citation) and the GitHub repository description.
If the arXiv submission is pulled for edits before then: rebuild the release and upload it as a new Zenodo version.

## Later
- Submit to A&A (A&A wants line numbers back: drop the two `\nolinenumbers` added in a703dbe).
- arXiv v1 is a703dbe (Box 524, no line numbers); Zenodo v1 is c85a558 (old postal box 516, line numbers). Text and numbers are the same,
  so no new Zenodo version for this alone.
- CDS at acceptance, then replace the `% TODO` in the paper's release section with the reference.
- Ask J. A. Docobo for the 2023.6 measure of HU 1320: not published (circular 213 gives only the date, INT4 closed in 2018).
- Site residual viewer (`html/js/resid.js`, tested on the 95 local sources): render `plots/<sid>.rmap` on boom for both catalogues
  (`site_plots.py`; ~0.4 s CPU and 40 kB per source, ~17 GB in total; fits and LSF caches must not change meanwhile), rsync to the web
  server, then delete the `plots/*.webp` there: source.js no longer reads them. The local webps were drawn from the Dec 9 fits,
  check whether the server's are as old.

Never rsync the site with `--delete`: the residual plots and the image mirror (`html/images/`) live only on the web server.

## Method, if there is ever another full refit
- Benchmark the compiled fitter on boom before budgeting a full run. Build with `uv run scripts/fit_native.py`, use `GAIA_FIT_BACKEND=native`
  and check against `GAIA_FIT_BACKEND=numpy` in separate fit directories. Include sources with >200 transits. The local tests cover the laptop only.
- Decode the gate bits in `lsf.read_windows` (drop `gates & 0xF0`) and drop saturated windows, instead of excluding stars.
- Short periods: a search seeded on the images (grid in P, e, phase). BAG 7 (P = 2.8 yr) shows that the signal is there: chi2 3844 on the ORB6 track against 63 209
  for our best fit.
- Faint pairs (f < 0.1) sometimes have several minima; report the runner-up, not only the mirror.
- 26 stars with G < 13 have 1-D windows and fail an assert; 4 singular matrices, 2 non-finite starts (the `.failed` markers list them).
- Why fits run away (rho > 600 mas, f -> 0), and a criterion from orbital physics instead of fixed cuts. Plausibility flag for accelerations.
- A detection statistic that does not dilute a signal seen in only part of the scans. Is 40 mas enough as a floor for the bright library?
- More template stars over many fields, matched in G and colour; more ORB6 pairs with recent speckle below 70 mas and at larger contrast.

## Science for a follow-up (or for others)
- Epoch radial velocities for all detections with G_RVS < 14: line-of-sight acceleration and total masses. 1246037121434919552: double-lined fit of its spectra.
- Per-window forward model of the blend centroid (the astrometric fits of the pilot pairs stay at chi2/dof 60-200); Hipparcos-Gaia astrometry for HIP 69214.
- Seasonal relative positions with covariances for orbit computers. Scan-angle signal of the epoch photometry per pair.
- Windows without across-scan resolution (G = 13-16).
