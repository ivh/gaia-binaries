# Open points

Done items are removed; see git history (last long version: 8eda1f5).

## Before publication, in this order
1. Add the sessions since 2026-12-16 to `docs/sessions/` (the AI section says the release holds all logs).
2. Finish the paper edits (AI section: Astra's release work).
3. Rebuild the release at the final revision (`make_release.py --local`) and upload it as a new version of the Zenodo record
   (10.5281/zenodo.25374000). The current archive is from 63ad473 and lacks the new title, abstract and the near-floor numbers of `q_validate.py`.
4. CDS: submit the catalogue, then replace the `% TODO` in the paper's release section with the reference. Make the GitHub repository public.
5. Ask J. A. Docobo for the 2023.6 measure of HU 1320: not published (circular 213 gives only the date, INT4 closed in 2018).
6. Once the paper is on arXiv: link it from the site (`html/index.html`, "in preparation" in `html/about.html`, `html/download.html`), from
   `README.md` and `scripts/release_README.md` (with the citation), and from the GitHub repository description.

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
- Site: interactive residual viewer (toggle models, sort by time or scan angle).
