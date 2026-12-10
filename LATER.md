# Later (deferred side-quests)

## After the full run: results database and browsing site
- **Ingestion script** (one table, one row per source, from data/fullrun/fits/{lin,quad}): apply the blind model
  choice (quad if chi2 drops by > 0.5/window), detection class (dchi2/window > 3, > 5 if f < 0.1), errors from the
  recipe (formal x5 + 1.9 mas/axis floor in quadrature; no bootstraps in the full run), .failed flags, input
  columns (G, BP-RP, RUWE, hamp, hamp_p90, ecl_lat, mp; flag the 0.36 % without BP-RP: fitted without colour term), cross-matches WDS / ORB6 / NSS. Logic exists in
  choose_model.py, null_summary.py, boot_summary.py. Output SQLite (site backend, a download option)
  + FITS/ECSV/parquet (what astronomers want); the paper catalogue goes to CDS/VizieR anyway.
- **Plots**: residual maps as in scripts/pair_residuals.py: 1.5 s and 150 KB per source (2026-12-09 timing) ->
  1e5 plots 42 core-h / 15 GB; all 4.3e5 7.5 core-days / 65 GB. Separate pass after the fits (images are kept).
  Try palette PNG / WebP (probably 2-3x smaller, untested).
- **Site**: Datasette (https://datasette.io) on the SQLite file: faceting, sorting, SQL, CSV/JSON export, a
  custom template showing each source's plots by URL. Plot hosting: university web server, Zenodo (50 GB per
  record, DOI) or object storage; not GitHub Pages (1 GB).
- Maybe later: an interactive residual viewer in the browser (toggle single/pair model, sort by time or scan
  angle, hover per window). Much more work than static PNGs.
- **Full-run failures** (3 of ~95k sources by 2026-12-10): 1944073004734892160 and 1948314851865330176 have 1-D
  windows despite G < 13 (assert in joint_fit); 1944073004734918400 hits a singular matrix in np.linalg.inv.
  Check the final failed list after the run; retry by deleting fits/<model>/<sid>.failed.
