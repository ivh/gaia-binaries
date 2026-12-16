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
- **Full-run failures (final, 2026-12-14)**: targets 14 of 353 837, control 18 of 72 872 (both models fail).
  1-D windows despite G < 13 (assert in joint_fit), 26: targets 1944073004734892160, 1948314851865330176,
  2946199994282611200, 2963996552049322496, 3692180425693195776, 4976628088198255744, 4977328236589241856,
  5434554786883227008, 5507243706750645888, 5508320403509792256; control 1831175494401029760, 1901878764976334080,
  2063229416304378624, 2966320885269443456, 3371298024535018496, 4913415652884478848, 4930318238982171008,
  5596675714828353792, 5612732501599649408, 5778665401967178112, 5813137427980798336, 5862209044317784960,
  5923012380860465280, 6104170081299956480, 6111076285635317632, 6841631668417228288.
  Singular matrix (np.linalg.inv), 4: 1944073004734918400, 2034702312284213376; control 4718779279903509760,
  5445164215095394304. Non-finite residuals at the initial point, 2: 5350358584502438528, 2944434075525436544.
  Retry by deleting fits/<model>/<sid>.failed after fixing.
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

## Pre-decontamination transits dropped (2026-12-10; lsf.REV_MIN = 1317): refit the full run
- Found via 1976393183398098816 (quad fit = U-turn, |a| 20x the Kepler maximum, at 89 deg to -r). Template and
  single-star residuals (400 bright full-run nulls) per OBMT rev: before the first decontamination (2014-09-23, rev
  ~1317; EPSL and the first month of NSL) the LSF is broader (core 1-2.3 % of window flux low, growing with time),
  chi2/window 5-15x each source's median; right after it back to normal (1.5x, then ~1x). No data rev 1315-1389.
  70 % of bright sources have such transits, median 2 % of their transits (max 12 %).
- Validation with the cut (data/epoch_image/*_v6_*): bright NSS nulls dchi2/win 90 % 1.26 -> 0.68 (max 669956216039990656
  3.3 -> 4.0, f = 0.05, still < 5); null quad gain max 0.49 -> 0.27 (faint 0.17 -> 0.10); pilot pairs +10-25 % dchi2,
  positions within a few mas except the ~33-mas ones (PA 10-17 deg); faint nulls 90 % 0.22 -> 0.09; faint ORB6 robust
  drho/rho 3.4 -> 2.5 %, PA 2.9 -> 2.1 deg. Bright ORB6 (13 w/o HU 1320) mixed: drho/rho -0.8 +- 2.9 % -> -1.6 +- 3.6 %
  (A 730 -8 -> -12 %, lost 20/98 transits; A 883AB -2 -> -6 %, no transits lost: library change alone), PA rms
  1.57 -> 1.32 deg, robust rms 2.5 -> 1.7 % / 0.5 -> 0.3 deg. 1976393183398098816 now lin: rho 71.3, PA 272.4, f 0.07.
- After the full run: move fits/ aside, merge the code on boom, rerun `full_run.py fit` (all sources: the libraries
  changed, ~15 h at -j 100). Then: quad threshold (0.5 was set by the 0.48 null max, now 0.27), injection grid,
  paper numbers (calibration, noise model, thresholds). New runaway: faint null 77821032127794432 quad (rho 394,
  f 1e-69, chi2_single NaN).
- Catalogue-wide plausibility flag for quad fits still useful: of 970 quad fits with |a|/err > 5 in the 93k v4 fits,
  25 % have a more than 58 deg from -r; 45 % of quad fits exceed the Kepler |a| maximum for 3 Msun at rho = r.
- **Before any future full refit: speed up the fitter first.** Fit time grows with the data per source
  (t ~ size^1.17 over 49k fits: 19 s at 0.8 MB, 55 s at 2 MB), and the ~200-transit sources near tile 5003 took
  200 s (median) to 23 min per model, 3-4x above that law. The v5 refit (2026-12-10/13) needed ~3000+ core-hours.
  Ideas: profile joint_fit on a 200-transit source (seed grid and per-window x0 profiling scale with the number of
  windows); fit lin and quad in one process (shared reading, LSF lookup and seeds); in full_run, pin per source
  (`(k // 2) % 2`), not per job (lin went to socket 0, the slower quad to socket 1); schedule the heaviest sources first.

## In-sample checks on the partial v5 run (2026-12-12, 192.8k fitted; redo on the final run)
- LPV / red (paper todo l.1401): data/xmatch/lpv.parquet (scripts/fetch_lpv.py). Red giants are not an excess
  (pair rate 0.22 vs 0.35 overall, same rho distribution). BP-RP > 3 (LPV or not) gives close near-equal fakes
  (rho 40-50, f > 0.6). Now class suspect (flag red/lpv); no colour threshold, no red templates.
- Matched nulls (todo l.825): targets with an astrometric NSS orbit (Orbital, AstroSpectroSB1) and predicted
  a(1+e) < 10 mas (17.7k; scripts/xmatch_nss.py): 0.2 % classed pair, almost all at rho 40-50 mas. Scaled to the run:
  ~460 false pairs of 68k, 12.5 % of bright pairs at 40-50 mas, < 2 % elsewhere. Bright nulls: 6 % have dchi2/win > 3
  (mostly near_floor); quad gain > 0.5 in 0.6 % (bright) / 0.2 % (faint). Caveat: hosts with an accepted orbit are
  biased towards clean single-LSF images. SB1/EB hosts at < 10 mas: 33 % pairs (tertiaries: their RUWE/hamp cannot
  come from the inner orbit). Consider raising NEAR_FLOOR_RHO to ~50 for the bright library.
- DR4-resolved calibration (todo l.623) is impossible inside the run: no target has a resolved companion < 600 mas
  (mp <= 2 removes them); needs its own small fetch of nss_resolved_pair primaries at 160-250 mas.
- Wide resolved companions at 1-1.5" lower the pair rate (0.07-0.15) and do not align with fitted PAs.
- Yield: 35 % detected is far above the yield model's ~10 % per RUWE-selected target; the model ignored the hamp cut.

## Detection thresholds: recalibrate on the matched null sets, add a candidate class (2026-12-11)
- Builds on the paper todo "matched null sets from the full run" (Sect. disc_nulls: NSS P > 1 yr with expected
  separation < 10 mas, RUWE < 1.2 controls, red giants/LPVs). Use them not only to re-check but to *set* the
  thresholds from a chosen false-alarm rate (e.g. 99.9th percentile), separately for bright/faint library and
  f >= 0.1 / f < 0.1; same for the quad threshold. Do it on the refitted (rev-cut) run.
- Current rules are conservative and rest on 24 bright NSS nulls: f >= 0.1 nulls <= 2.4 (v6: 90 % 0.68), and the
  f < 0.1 threshold of 5 on a single star (669956216039990656, f = 0.05 at 55 mas, 3.3 -> 4.0 with the cut), which
  may itself be a real faint companion.
- v4 catalogue (93k fits): 4900 non-detections at dchi2/win 2-3 (median rho 53 mas) and 2363 at 3-5 (all f < 0.1,
  median rho 112 mas) — many look real by eye. Add a `candidate` class between the null tail and the strict
  threshold (site + catalogue) instead of calling them "no detection".
- dchi2/win is a mean over all windows: a signal confined to part of the scan angles or epochs is diluted.
  Consider a statistic less sensitive to that (e.g. total dchi2 against the null distribution at the same N_win).
- 2026-12-12 partly done: selections/det_threshold.ecsv (scripts/det_threshold.py), 0.995 quantile of 17k in-sample
  NSS nulls per G bin; f < 0.1 still floored at 5 pending the injection run data/epoch_image/inject_nss_faint.
  Open: candidate class, quad threshold, total-dchi2 statistic, final-run recalibration.
- 2026-12-14 done: detection by local-FDR q-value (paper, site, figures updated). Open: q could serve the candidate
  class (e.g. 0.03 <= q < 0.1); cite Storey (2003) for the q-value (\todo in Sect. disc_nulls).

## Release: mirror of the downloaded epoch data (Tom, 2026-12-12)
- When making everything public, also package the fetched per-source epoch images (data/fullrun/images, parquet;
  328 GB for ~2e5 sources on 2026-12-12, so ~0.6 TB for all 3.5e5 targets) into reasonably sized chunks (e.g. per HEALPix tile, a few GB each,
  with a source_id -> chunk index), so the release doubles as a mirror for these sources. Check DZA/ESA terms
  (DR4 data are public; credit both) and hosting limits (Zenodo 50 GB per record -> several records, or the university).

## Replication: one master script for the whole chain (Tom, 2026-12-13)
- A single entry point (e.g. `scripts/run_all.py --n 1000 --seed 1` or `--all`) that reproduces the catalogue on a
  random subset of the targets of a chosen size, or on everything: target_list (query/build) -> random subset ->
  full_run fetch + fit (lin/quad) -> xmatch_nss + fetch_lpv -> ingest -> det_threshold -> ingest again ->
  site_plots/build_site (optional) -> paper_figs. Template libraries and the validation sets (selections/,
  injection grids, ORB6 and DR4 resolved-pair calibrations) as optional stages.
- Notes: det_threshold needs enough in-sample nulls (17k from 2.2e5 targets; a small subset should reuse the shipped
  selections/det_threshold.ecsv rather than recalibrate); TAP steps need the chunking/retries already in the scripts;
  pin the code version and record it with the outputs (data/fullrun/CODE_VERSION style).

## Offline replication (2026-12-13)
- After the run (lsf.py must not change while it fits): an offline guard in lsf.colour_of (e.g. GAIA_OFFLINE=1 ->
  raise instead of querying TAP on a cache miss), so a replication never touches the archive.
- Release as local inputs, next to the image mirror: data/targets/{targets,control_list}.ecsv, data/xmatch/,
  data/xmatch_control/, data/colours.ecsv, data/astrometry.parquet, the fit results (data/fullrun{,_control}/fits),
  selections/, template libraries (data/epoch_image/templates_*all), ORB6/WDS files, and the empirical LSF as FITS
  (scripts/export_lsf.py -> data/release/lsf/, reader scripts/lsf_release.py; verified identical to lsf.get_lsf).
  fetch_inputs.py regenerates the inputs from the archive; finalize.py and the master script should only read them.

## Short-period orbits (2026-12-13)
- kepler_fit.py seeds P from the linear/quadratic track and cannot find orbits that close within the window. BAG 7
  (P = 2.8 yr, grade 1): the ORB6 track gives chi2 3844 against 63209 for our best fit (single 154368), so the images
  contain it. Needs a search over short periods seeded on the images (grid in P, e, phase evaluated directly on the
  image chi2). TOK 594Aa,Ab (P = 3.8 yr, grade 3): ORB6 track worse than our quadratic fit (11504 vs 7460), open.
  Full-run detections with large remaining chi2/window and no good quad fit are candidates for short periods.

## Formal errors of the full run (2026-12-15, deferred)
- joint_fit before 5e16bb4 took sqrt(|diag(cov)|): for ~10 % of fits (calib/pilot v7: 3/28, 6/52) the Hessian is not
  positive definite and the formal errors (hence the recipe errors 3.6 x formal) are meaningless but look normal; fits
  made since then write NaN. `scripts/hessian_refresh.py LIST ROOT` recomputes only the Hessian at the stored solution
  (verified bit-identical to the new joint_fit, NaN included), ~6 s per fit: all ~975k fit files ~1600 core-h, the
  detections only (~400k files, both models) ~700 core-h. Back up the fit dirs first; then re-ingest. Paper caveat in
  Sect. errors has a \todo.
- Pilot period profiles (Table profile, Sect. disc_photo bullets): rerun with the continuation fix in
  data/epoch_image/kep_v7 (prof_v7.sh, 2026-12-15 evening); the first continuation attempt is in kep_v7/prof_try1
  (still jumpy: phase was not rescaled). Update the table and the 412879539795591552 RV statement on near-sky-plane
  solutions from the new *_Pprofile.ecsv; check that chi2(P) is smooth first.


## Mixed-gate windows (2026-12-16): fix before the final rebuild
- epoch_image.gates is a bit field (DR4 data model): 0-3 gate, 4 gate release, 5 several gates in the window, 6 differs from the
  on-board table, 7 reconstructed on ground (negative in a signed byte). lsf.read_windows drops only ids >= 64 (bit 6); bits 4, 5, 7
  are fitted with the LSF of one gate and without a gate term. Triggered by bright neighbours.
- Test on 47 local sources (scripts/saturation.py): dropping them (variant strict) takes reduced chi2 from 2-18 to < 1.5 where they
  are > 5 % of the windows, moves 15 of 18 such pairs by > 3 mas (up to 300) and removes 5 detections. 36 of 41 poor_fit pairs of
  the data/ac8 sample have > 5 % such windows, 1 of 64 ordinary pairs. Below 2 % of the windows: almost no effect.
- Templates: see saturation.py; the cached LSF libraries stay as they are, so only affected sources need a refit.
- Saturated windows (expected flux > 3e6 e-): harmless at <= 3 % of the windows (all the local test has), but 146 targets have > 20 %, mostly
  100 % (G < 4.9 saturates even in the shortest gate).
- Decided (Tom, 2026-12-16): no refit. Stars with > 5 % affected windows (5971 targets, 988 control) are excluded: flag bad_windows, class
  suspect, also out of the nulls and the q map (qvalue.BAD_MAX, ingest.apply_gates, column bad_frac). Counts: XMATCH/gates.parquet
  (= saturation.py count; on boom copy data/catalogue/gates_{targets,control}.parquet to data/xmatch{,_control}/gates.parquet first).
- 1-5 % does not matter (data/gate_test, 120 detections, 2026-12-16): without the bad windows 16 of 117 move > 3 mas, without as many random
  good ones 16 of 119; > 1 sigma 7 and 6; lost 3 and 1; no systematic change of rho (p = 0.39) or f (ratio 0.9996). BAD_MAX = 0.05 stays.
  Side result for the paper: 14 of 52 pairs with f < 0.1 move > 3 mas when 1-5 % random windows are dropped (2 of 67 brighter ones); of the 14,
  7 have no formal error (Hessian not positive definite; 17 of the 52), 4 move > 1 sigma, 3 less. Three move by 39-96 mas. An undefined error
  is thus a useful warning (the sigma counts above skip these pairs).
- Redraw the residual maps with `results_gallery.py --redraw` (same 18 stars): the caption of fig:breakdown explains its top right star
  (4040125037923627520, gain 1.7, needs 3.5; recheck both numbers with the new q map).
- Before release: the paper now advertises reproduce.py (Sect. release, Sect. ai), but no mode has been run with real refits or on the final
  archive. Run `--sample 100 --seed 1 --fetch` on a clean machine and `--paper` in full, then remove the todo. Add this session to docs/sessions.
- After the Hessians: finalize.py --control (rebuild the q map, so not --keep-thresholds), figures, site, all paper numbers; paper
  text on the cut, the gates (Sect. epochimages says only ids >= 64 are dropped), poor_fit and the 250 mas limit.
