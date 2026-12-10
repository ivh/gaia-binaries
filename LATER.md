# Later (deferred side-quests)

## After the full run: results database and browsing site
- **Ingestion script** (DONE as scripts/ingest.py except cross-matches; one table, one row per source, from data/fullrun/fits/{lin,quad}): apply the blind model
  choice (quad if chi2 drops by > 0.5/window), detection class (dchi2/window > 3, > 5 if f < 0.1), errors from the
  recipe (formal x5 + 1.9 mas/axis floor in quadrature; no bootstraps in the full run), .failed flags, input
  columns (G, BP-RP, RUWE, hamp, hamp_p90, ecl_lat, mp; flag the 0.36 % without BP-RP: fitted without colour term), cross-matches WDS / ORB6 / NSS. Logic exists in
  choose_model.py, null_summary.py, boot_summary.py. Output SQLite (site backend, a download option)
  + FITS/ECSV/parquet (what astronomers want); the paper catalogue goes to CDS/VizieR anyway.
- **Plots**: residual maps as in scripts/pair_residuals.py: 1.5 s and 150 KB per source (2026-12-09 timing) ->
  1e5 plots 42 core-h / 15 GB; all 4.3e5 7.5 core-days / 65 GB. Separate pass after the fits (images are kept).
  Try palette PNG / WebP (probably 2-3x smaller, untested).
- **Site**: static prototype in html/ (2026-12-10, built from 93k boom fits in data/fullrun_boom; pipeline in CLAUDE.md
  Scripts). Open: plot hosting (plots 15-65 GB, columns ~35 MB + shards ~120 MB at full scale; university web server,
  Zenodo 50 GB per record with DOI, or object storage; not GitHub Pages, 1 GB); residual maps on boom for all
  detections (site_plots.py); WDS/ORB6/NSS cross-matches in ingest.py.
- Maybe later: an interactive residual viewer in the browser (toggle single/pair model, sort by time or scan
  angle, hover per window). Much more work than static PNGs.
- **Full-run failures** (3 of ~95k sources by 2026-12-10): 1944073004734892160 and 1948314851865330176 have 1-D
  windows despite G < 13 (assert in joint_fit); 1944073004734918400 hits a singular matrix in np.linalg.inv.
  Check the final failed list after the run; retry by deleting fits/<model>/<sid>.failed.

## Runaway fits (found while building the site, 2026-12-10, 93k fits)
- 894 fits classed `suspect` by ad-hoc cuts in ingest.py: rho > 600 mas (68), |mu_rel| > 100 mas/yr (885; 20 of them
  passed the detection rule), chi2_single NaN (88, mostly the rho > 600 ones). Two "detections" at rho = 6e5 and
  1.8e9 mas (450211567322380032, 1862790405060141184). Understand why LM runs away (f -> 0 with a free position?
  wide companion outside the window?), why chi2_single is NaN, and replace the cuts by a validated criterion
  (e.g. rho bound by the window half-width, mu_rel by orbital physics at the given rho/parallax).
- CMD of detections shows a red-giant branch (BP-RP 2-6, M_G ~ -2), many near the 40-mas floor: test against the
  LPV / red-giant null set (paper todo "red and variable nulls").

## Carried over from plan.md (removed 2026-12-10; the rest is in paper \todo's)
- Larger template library (a few hundred single stars over many fields, matched in G/colour to targets): needed
  for redder targets (colour term clipped at template range) and to retest the time/scan-angle leak.
- Larger ORB6/INT4 calibration set with recent speckle, incl. rho < 70 mas and larger Delta m.
- Pilot follow-ups: SB2 fit of the epoch RVS spectra of 1246037121434919552; per-window forward model of the blend
  centroid in photocentre.py (chi2/dof 60-200 now); k_RVS vs k_G (colour); HGCA in a joint fit for HIP 69214 (= 1246,
  Kervella PMa S/N 6.4).
- From the full-run output: twins vs RUWE in the 1 % control; epoch RVs for all detections with G_RVS < 14 (z, total
  mass); intermediate data product (seasonal relative positions with covariances, f fixed); SA_PHOTO check per pair.
- Joint Keplerian fit as the default model for detected pairs (with period profile).
- Binary-statistics discussion after the full run; AL-only windows (G 13-16) as an extension.

## EPSL transits drive spurious accelerations (found 2026-12-10, 1976393183398098816)
- Its quad fit (rho 43, f 0.15, |a| 10.7 mas/yr^2 at 89 deg to -r, ~20x the Kepler maximum for 3 Msun at plx 2.04) is a
  U-turn track. 11 of its 100 transits are EPSL (2014.595-2014.599, all theta ~ 143 deg); they carry 4.7k of the 11.7k
  single-star chi2. Without them lin and quad agree (quad gain 1 in total): rho 73.6, PA 271.8, f 0.06, mu 2.2 mas/yr;
  time chunks 2014.7-15.9 / 15.9-18.1 / 18.2-20.0 all give rho 70-75, PA 271-272. LSF time bins start at 2016.0,
  so EPSL is not separately calibrated. Options: drop transits before ~2014.66, or give EPSL its own LSF time bin.
- Catalogue-wide (93k fits): of 970 quad fits with |a|/err > 5, 25 % have a more than 58 deg from -r, and 45 % of
  all quad fits exceed the Kepler maximum |a| for 3 Msun at rho = r. Physical-plausibility flag for quad fits, and
  count EPSL transits per source (transit_id) to see how many detections they affect.
