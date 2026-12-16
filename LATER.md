# Open points

Done items are removed; see git history (last long version: 8eda1f5).

## Before publication, in this order
(Steps 1-3, the final catalogue, all paper numbers and the site data, were done on 2026-12-16. Final build: 178,775 pairs + 10,066 near the floor.)

4. Release: `make_release.py --server` on boom, copy its three files, `make_release.py --local` on the laptop; mirror of the epoch images (423 GB, DZA tile-tar layout) on the astro.uu.se server; DOI, repository URL, CDS. Make the GitHub repository public (the site links it already).
5. Test as a stranger, on a machine that has never seen the project: `reproduce.py --sample 100 --seed 1 --fetch`, and `--paper` in full. No mode has been run
   with real refits yet, and the paper invites sceptics to do just that. Then remove the last `\todo`.
6. Add the sessions since 2026-12-16 to `docs/sessions/`.
7. Ask J. A. Docobo for the 2023.6 measure of HU 1320: not published (circular 213 gives only the date, INT4 closed in 2018).
8. Once the paper is on arXiv: link it from the site (`html/index.html`, "in preparation" in `html/about.html`, `html/download.html`), from
   `README.md` and `scripts/release_README.md` (with the citation), and from the GitHub repository description.

## Method, if there is ever another full refit
- Speed up the fitter first: time grows as size^1.17, and sources with ~200 transits take 3-4x longer still (up to 23 min per model). Fit lin and quad in one
  process, profile on a 200-transit source, schedule the heaviest first.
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
