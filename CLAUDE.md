# Gaia DR4 playground

Goal: find low-hanging fruit in the fresh Gaia DR4 (released 2026-12-02), i.e. science the DPAC
papers and the first week of community papers have not done.

Python via `uv` (project deps in pyproject.toml: astroquery ≥0.4.12, pyvo, astropy, requests, scipy, pyarrow,
fastparquet, …). Deferred / next steps: `LATER.md` and the `\todo`s in the paper. Paper draft: `paper/gaia_pairs.tex` (latexmk -pdf; on boom, without TeX installed: `cd paper && uvx tecto -X compile gaia_pairs.tex`, Tectonic, ~10 s).
Data go to `data/` (not versioned). Scripts in `scripts/`.

## What DR4 is
- 66 months of data: 2014-07-25 → 2020-01-20 (DR3 was 34 months). Ref epoch **J2017.5**, TCB, Gaia-CRF4.
- ~2.8 billion sources processed; `gaiadr4.gaia_source` = 2.0 billion "high-quality" ones;
  `all_source_*` tables hold all 2.79 billion. ~400 TB in total, mostly epoch data.
- **New: epoch data for everything**: epoch astrometry (1.3e11 CCD-transit rows), epoch photometry
  (G/BP/RP per transit plus per CCD), epoch BP/RP spectra, epoch RVS spectra + epoch RVs (G_RVS < 14,
  ~40 M sources), epoch images (window samples), crowded-field products.
- Non-single stars: `nss_two_body_orbit` 5.9 M, `nss_acceleration_astro` 3.4 M, `nss_masses`,
  `nss_resolved_pair` 22.8 M, `rvs_two_body_orbit` 0.64 M. Exoplanets: `gaia_exoplanet_candidates`,
  `vari_planetary_transit` (1007). BHs: `bh_two_body_orbit`.
- APs: `ap_xp` (~1e9 GSP-Phot), `ap_rvs`/`ap_chem` (36 M GSP-Spec, 21 elements), epoch APs only for
  ~9k UCDs (`ap_xp_epoch`) and ~8k Cepheids/RR Lyr (`ap_rvs_epoch`).
- Variability: `vari_summary` 403 M, `vari_classifier_result` 315 M, specialised `vari_*` tables
  (cepheid, rrlyrae, eclipsing_binary, long_period_variable, microlensing, planetary_transit, yso,
  flaring_star, compact_companion, rotation_modulation, short_timescale, agn, …).
- Performance-verification tables: `lmc_smc_members`, `m31_m33_members`, `gbms`, `nearest_stars_dynamics`,
  `resolved_pair_orbit`, `astrometric_satellite_detections`, `asteroid_family_proper_elements`, …
- Full table list: TAP `/tables` endpoint (120 tables in schema `gaiadr4`); cached copy is easy to
  regenerate with `curl https://gea.esac.esa.int/tap-server/tap/tables`.

## Access
- Archive UI: https://gea.esac.esa.int/archive/  (TAP: https://gea.esac.esa.int/tap-server/tap)
- Catalogue tables → **TAP/ADQL**, schema `gaiadr4`. Anonymous works.
  `Gaia.launch_job(...)` (sync, small) / `Gaia.launch_job_async(...)` (big). Set `Gaia.ROW_LIMIT = -1`.
  Anonymous async result size is capped; log in (`Gaia.login()`) for larger jobs and user tables.
- Epoch data → **DataLink**, not TAP. Raw endpoint
  `https://gea.esac.esa.int/data-server/data?RETRIEVAL_TYPE=<T>&ID=<source_id>&RELEASE=Gaia+DR4&FORMAT=csv&DATA_STRUCTURE=DATAMODEL_GAIA`
  or `Gaia.load_data(ids, data_release='Gaia DR4', retrieval_type=<T>, data_structure=...)`.
  `DATA_STRUCTURE` must be `DATAMODEL_GAIA` (arrays kept, one file for all ids) or `DATAMODEL_STANDARD`
  (one file per source, zipped). Retrieval types (from astroquery 0.4.12):
  EPOCH_ASTROMETRY, EPOCH_ASTROMETRY_BRIGHT, EPOCH_ASTROMETRY_CROWDED_FIELD, EPOCH_PHOTOMETRY,
  EPOCH_PHOTOMETRY_CCD, EPOCH_PHOTOMETRY_CROWDED_FIELD, EPOCH_SPECTRUM_RVS, EPOCH_SPECTRUM_XP,
  EPOCH_SPECTRUM_XP_CROWDING, EPOCH_SPECTRUM_XP_SSO, EPOCH_PARAMETERS_RVS_SINGLE,
  EPOCH_PARAMETERS_RVS_DOUBLE, EPOCH_FLAGS_NSS, EPOCH_FLAGS_VARI, EPOCH_IMAGE, RESIDUAL_IMAGE,
  CROWDED_FIELD_IMAGE (fits only), MEAN_SPECTRUM_RVS, MEAN_SPECTRUM_XP, MEAN_SPECTRUM_XP_GRAVLENS, MCMC_GSP_PHOT.
  Old DR3 names (`RVS`, `XP_CONTINUOUS`) are rejected for DR4.
  To find which sources have a product: `all_source_flags.has_epoch_astrometry` etc.
- Bulk: https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/ and the ESA CDN
  (cdn.gea.esac.esa.int/Gaia/gdr4/; no EpochImage/EpochAstrometry there as of 2026-12-06).
- **DZA mirror (best route for epoch images):** https://gaia.dzastro.de/ serves every table, incl.
  EpochImage (104 TB) and EpochAstrometry, as HEALPix-tile tars of parquet files (rows sorted by
  source_id) on an XRootD server with HTTP range support:
  `https://xrootd01.desrc.tudastro.de:1095/data-gaia/tiles/<Table>/<Table>-<tile>.tar`, tile from
  `healpix-tiles-min-max-source-id.csv`. `scripts/dza.py` indexes a tile once (~1 min, cached in
  data/dza/index). Default fetch is **page-level**: parquet OffsetIndex -> only the pages holding the
  source's rows, decoded via a minimal per-column parquet file (fastparquet thrift for footer surgery;
  ThriftObject.copy() objects reject attribute writes, so re-parse and modify in place). 3–4 MB, 2–3 s per
  source with the minimal column set (dza.COLUMNS); falls back to column chunks (~86 MB) on failure.
  Verified identical to DataLink. Parquet `af19_samples` is nested per CCD (lsf.arr flattens).
- Other partners: ARI TAP has dr4.* catalogue tables (epoch astrometry/photometry via DataLink, no
  images); AIP claims a full mirror (502 on 2026-12-06); CDS no DataLink tables; Flatiron epoch data later.
- Docs (data model = the reference for column meaning/units):
  https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/
  Known issues: https://www.cosmos.esa.int/web/gaia/dr4-known-issues
  Tutorials: https://github.com/esa/gaia-jupyter-notebooks/tree/main/data-release-4-tutorials
- Server state: in release week (2026-12-04/06) ESA DataLink reset most connections and both ESA and ARI
  TAP were intermittently overloaded (503/502). Use the DZA mirror for epoch data; for TAP, fall back to
  ARI (`https://gaia.ari.uni-heidelberg.de/tap`, same `gaiadr4` schema); keep queries light (source_id
  ranges, TOP N), heavy three-table joins time out. Colours for the LSF colour term are cached in
  `data/colours.ecsv` (pre-fill it from target tables before parallel runs).
- epoch_astrometry (DATAMODEL_GAIA csv): one row per FoV transit; per-CCD columns are 10-element
  arrays serialised as `"(a, b, ...)"`: [SM, AF1..AF9] (AF9 null in CCD row 4).
  `obs_time_tcb` = ns since J2010.0 TCB (per CCD); `centroid_pos_al` = local-plane w [mas] about
  (ra0, dec0); `scan_pos_angle` θ per CCD [deg]; `parallax_factor_al` one per transit.
  Model: w = Δα* sinθ + Δδ cosθ + ϖ f_AL + (μα* sinθ + μδ cosθ)(t − 2017.5).
  Use only `used_by_agis_al`; **don't use SM** (AL errors badly underestimated, Hernández+2026).
  AGIS weights = centroid_pos_error_al² + agis_source_excess_noise²; leave the excess noise out when
  hunting for orbital signal, or it gets absorbed. Discard |w| > window size (rare huge outliers).
- epoch_photometry: one row per transit, `g_obs_time` etc. in **days** since J2010.0 (TCB), not ns.
  Error renormalisation coefficients are on the known-issues page.
- epoch RVS parameters: `obs_time_rv` days since J2010.0; `radial_velocity` per transit, `rv_systematic_corr`.
- `ap_xp_epoch` / `ap_rvs_epoch` time stamps are OBMT ns, not TCB (known issue).
- ~3 M NSS-derived gaia_source rows have no parallax/pm (JerkColour, OrbitalPoorlyConstrained, …).
- NSS rows in gaia_source also have ruwe / ipd_* NULL (18 % of G<13): take them from
  `all_source_astrometry` (single-star solution).
- 2026-12-06: ESA async TAP failed ("Job is not active"); ARI sync in small random_index chunks works
  (~40 s per 50k random_index with a join to all_source_flags).
- `has_epoch_rv` is wrong for many sources: require `all_source_rvs.external_apparent_grvs < 14`.
- Parallax zero point ≈ −46 µas from QSOs (calibration term ΔC(1,0) unconstrained); a
  `tentative_parallax_bias` column exists in gaia_source (Lindegren+2026 recipe).
- ADQL dialect here rejects `CASE WHEN`; GROUP BY/COUNT fine. Big joins (e.g. nss × gaia_source) time
  out in sync mode → use async.
- Emission-line stars (`all_source_rvs.fraction_emission_lines`) have RVs nulled, but their epoch RVS
  spectra ARE served (checked: 29 epochs for 429302051629352960).
- epoch RVS spectrum: 961 px, 846–870 nm at 0.025 nm, barycentric frame, normalised; NaN at edges.
- epoch_image (DATAMODEL_GAIA csv, one row per transit): `af19_samples` flattened AF1..AF9, 2-D windows
  (g_class 0/1, G<13) are 18 AL × 12 AC (AF1 18×6), per TDI line in increasing AC order; sample
  size 58.9 mas AL × 177 mas AC; `sample_pos_al/ac` = local-plane coords [mas] of sample (0,0).
  No obs times: epoch from transit_id (OBMT rev = 204800*((tid>>17)&0x3FFFFFFFFFF)/21600e9;
  year ≈ 2010 + (1666.4375 + (rev-1078.3795)/4)/365.25). Scan angle θ: w = Δα* sinθ + Δδ cosθ (verified).
  Centre profiles with a peak fit, not a flux centroid (window truncation bias up to 20 mas).
- Don't look up DR4 sources by DR3 source_id; join through `gaiadr4.dr3_neighbourhood`.
- `vari_*`: ~16% of VARIABLE sources show scan-law periods; spurious variability is deliberately not removed.

## Literature
Zotero collection `Astronomy/Gaia DR4` (tag `gaia-dr4`): Content & Properties, astrometric solution,
parallax-bias recipe (no PDF yet), Sahlmann exoplanet orbits, brown-dwarf desert, dormant BHs,
epoch RVS, APs, general variability, transiting planets. All DR4 papers: arXiv 2612.02xxx–2612.06xxx
(A&A special issue, DOIs 10.1051/0004-6361/20266xxxx; aanda.org blocks scripted downloads).
Paper list: https://www.cosmos.esa.int/web/gaia/dr4-papers
Paper style: write like an experienced author who homes in on the important points, not an eager grad student
cramming everything in. Lead each paragraph with its point, short sentences, only the numbers a reader needs to judge
a claim (quote a result once, table or text), detail into tables, captions or Appendix A; superseded numbers and the
reasons for changes go to Appendix A (development history), the main text has the current method only.
Figures: draw at printed size (A&A text width 17 cm = 6.69 in, column 8.8 cm = 3.46 in; scripts use TW/CW) with 7-8 pt
fonts, so lettering matches the text (A&A guideline; WCAG-style contrast, colour-blind-safe maps such as RdBu, blue/orange).
Before claiming an idea is new, search arXiv for community DR4 papers since 2026-12-02.
Bibliography (`paper/gaia_pairs.bib`): add new papers only as the ADS BibTeX export
(`https://api.adsabs.harvard.edu/v1/export/bibtex/<bibcode>`, token in Keychain `ads-api-token`), not
hand-written entries (exception, agreed 2026-12-13: sources ADS does not index, e.g. the IAU Double Star Information
Circulars, get a hand-made @MISC entry with URL and the note 'not in ADS', like Docobo2024); keep our citation key, and also add the paper to Zotero (tag `gaia-pairs`;
DR4 papers in `Astronomy/Gaia DR4`, others in `Astronomy/Binary stars`).

## Epoch-image pair fitting (current main project, see memory gaia-dr4-ideas)
- LSF: empirical per (fov, CCD row, AF strip) cubic B-spline from template single stars, plus additive
  corrections per **gate**, per time bin and linear in BP−RP (backfitted; colours cached in
  `data/colours.ecsv`, filled via TAP). Gate (shortened integration for bright stars)
  is the dominant LSF systematic (up to 2–4 % of window flux in the core); unresolved pairs are bright,
  so they sit at other gates than typical templates. Gate ids >= 64 (= base gate + 96, flagged) are
  dropped. Templates: G 7.5–11, ruwe<1.15, no multi-peak, colour near target; pooled library works
  across fields (`data/epoch_image/templates_all`, cached as `*_lsf.pkl`).
- Fit: companion position/motion (+ quadratic) at the mean data epoch, flux ratio f; per-window x0, F
  profiled out; seeds from per-transit |w| scans at f=0.8 and 0.15 plus a coarse (rho, PA) grid at f=0.1
  (faint wide companions); Levenberg-Marquardt with analytic variable-projection Jacobian, warm-started x0,
  f=exp(s) unbounded (f>1 = swapped components); separate f<1 fit for the mirror solution. ~5 s per source
  (`--powell` = old optimiser, ~45 s, misses faint wide minima). Formal (Hessian) errors are ~10x too small.
- Validation: injections 60–150 mas recovered to ≤3 % in ρ, ≤4° PA, f exact. 14 ORB6 pairs with
  orbit data after 2018 (ρ 68–193 mas): excluding HU 1320/HU 445 (12 pairs) median |Δpos| 2.2 mas,
  Δρ/ρ mean −1.2 %, rms 3.8 %, PA rms 0.7°; all 14: Δρ/ρ rms 11 % (the MAD values 1.9 %/0.4° flatter).
  Injections were started at the truth (bias test only, no blind recovery yet).
- Paper draft (A&A class, methods written): `paper/gaia_pairs.tex`, build with `latexmk -pdf` (boom: `uvx tecto -X compile gaia_pairs.tex`).
  Fast periastron passages (e.g. HU 445AB) need a Keplerian model; `chi2_orb6track` tests the
  published orbit directly. HU 1320 disagrees strongly with its ORB6 orbit (unexplained).
- FINAL RUN (2026-12-14, finalize.py --control, BUILD_INFO): 353,823 targets fitted (14 failed), 191,245 detected
  (54.1 %) with the q-value rule (below). Control (72,854 fitted): 6.3 % detected; only 42 % of its detections pass the
  target selection (52 % at 60-200 mas), mostly lost to the multi-peak cut; twins (f>0.6) 50 % of detections at RUWE<1.1
  vs 9-24 % at RUWE>1.4. NSS-orbit test on 449 (282 detected): same agreement as below. Paper numbers updated.
- Detection rule (since 2026-12-14): local false-discovery q-value (scripts/qvalue.py, map data/catalogue/qmap.npz built by
  finalize; ingest Q_DET = 0.03). FDR(t) = N_t/N_n * S_n(t)/S_t(t), kernel-weighted tail counts of in-sample nulls and targets
  near (G, log rho, log f); q = cummin over t <= d. Null fits pile up at rho < 30 and f < 0.06, so location is evidence.
  Floor: half a null x G-wide null tail fraction (a flat floor missed bright 180-mas pairs at dchi2/win 950). 5-fold
  out-of-fold FDR: 0.9 % (G>=11), 1.5 % (G<11); A_h-weighted 2.6 % (old G-bin rule: 2.6 % with 9 % fewer detections).
  Injection check at 35-60 mas: data/epoch_image/inject_q_{faint,bright}. inject_eval.py --qmap scores injections.
- Review fixes (2026-12-15, docs/paper-review-2026-12-15.md): joint_fit 5e16bb4 adopts a better mirror-start solution
  (the old code kept the worse one: 47.7k full-run fits had chi2_opp < chi2; refitted via scripts/mirror_refit.py, old
  fits in data/fullrun*/premirror/), chi_m from fits ending in the opposite orientation, NaN for negative variances
  (the ~650k older fits still hide them: LATER.md, hessian_refresh.py). Detections 192,689 -> 190,170, mostly via the
  q map (refitted nulls gained dchi2). kepler_fit: inclination 2 atan(R^1/4), Omega/omega convention, one orientation
  per orbit. Validation sets rerun with the final code as *_v7_* (calib, faint_orb6, nssnull, pilot, inject_grid,
  faint_inject; paper_figs reads them); Kepler re-analysis in data/epoch_image/kep_v7 (kep_v7.sh, prof_v7.sh).
  kepler_profile.py got continuation sweeps; the pilot profile table is still v4 (todo in the paper).
- Separation range (since 2026-12-16): main sample (`cls == "pair"`) is 40-250 mas (ingest.PAIR_MAX; first 200), wider accepted fits are
  `outside_range`, not detections. Reason: reduced chi2 > 1 in 1 % of fits at 40-200, 5 % at 200-250, 50 % at 250-300, 93 % beyond
  (neighbour light). Warnings poor_fit (reduced chi2 > 1) and dr4_secondary mark the bad ones at any separation. 179,510 pairs +
  10,296 near floor. Target selection keeps 65 % of control pairs at 40-200 but 6 % at 200-250 (multi-peak cut): quote the two
  ranges separately. `scripts/reclass.py CAT XMATCH` re-applies the rule to a finished catalogue without the fit files.
- Wide-seed refits (joint_fit --wide, 2026-12-14): rule in scripts/wide_list.py on the DEFAULT fit, for all targets
  alike (nulls included, never select by null membership): lin if f < 0.1 and q < 0.3 (97,736 targets, 2,850 control;
  frozen lists data/targets/{refit_wide_q,control_wide_q}.ecsv - never regenerate from a post-adoption catalogue), quad
  where the wide lin gains > 0.1/win or quad is chosen. First round (old-rule list, 58k): 11.6 % moved to a better
  minimum, median rho 126 -> 175 mas. ingest.py --wide / finalize adopt them (column wide); --no-wide to switch off.
  Chain: data/fullrun/wide2.sh in tmux window wide2, log data/fullrun/fit_wide2.log.
- Superseded G-bin thresholds (2026-12-12 to 12-14, frozen, still filled as thr_det): per G bin and fitted f ≥/< 0.1 from selections/det_threshold.ecsv
  (scripts/det_threshold.py: 99.5 % of in-sample nulls = full-run targets with an astrometric NSS orbit and
  a(1+e) < 10 mas, 17k). f ≥ 0.1: 9.2 (G<9), 8.0 (9-11), 3.7 (11-11.5), 1.7-2.5 (fainter); f < 0.1: 4.9 (G<11),
  0.35-0.9 (fainter). Bright stars are systematics-limited, not worse. Faint-companion injections into 120 of
  these nulls (data/epoch_image/inject_nss_faint): f=0.05-0.1 at 60-130 mas recovered with ~10 % misplaced;
  < 60 mas or f < 0.06 at > 150 mas unreliable -> warn faint_close / faint_wide (ingest.py). BP-RP > 3 / DR4 LPV: suspect only for detections with rho < 60, f > 0.4 (flag red/lpv), else warn red/lpv. Runaway (rho > 600, mu_rel > 100) suspect only if detected; no single chi2 always suspect.
  Old rule (3, or 5 if f < 0.1) is the fallback without the table. RUWE≈1 nulls are too easy.
  Older injection grid (data/epoch_image/inject_grid_lm2, old rule): complete from 60 mas for f≥0.1, from 40 mas
  for f≥0.3; f=0.05 from 90–130 mas, f=0.03 only at 180 mas.
- DR4 resolved-pair calibration (scripts/resolved_calib.py, data/epoch_image/resolved_calib, 71 pairs 160-250 mas,
  DR4 rel. pos. errors 0.24 mas): all detected, 4 near-equal mirrored; others median |dpos| 1.7 mas, drho/rho -0.5 %
  (robust 1.0 %), PA robust 0.28 deg, dG 0.00 +- 0.16; dG >= 2: rho low in all 11 (median -2.7 %). The ESA TAP
  three-table join times out: query in 0.5 % random_index chunks (cached in data/resolved_calib_chunks).
- NSS-orbit test (scripts/nss_orbit_fit.py, nss_orbit_summary.py; data/epoch_image/nss_orbit_test): 418 full-run targets with
  astrometric NSS orbits P 2-6 yr, a_rel >= 40 mas (257 detected). NSS t_periastron counts from J2017.5; 'Orbital' rows have
  Campbell elements only (Thiele-Innes NaN). Detected: NSS shape beats quad 71 %, physical sign s<0 96 %, free Kepler
  reproduces shape 73 %; q median 0.84 (beta, not beta_eff); M_dyn = (a_rel/plx)^3/P^2 median 1.35 Msun, 1.13 x MS.
- Pilot (26 sources): 8/8 WDS controls, 5 strong new pairs (71–132 mas with the chosen model), 1 tentative
  (~33 mas). The first 4 pass the geometric photocentre test (a_phot ∥ −a_rel); with beta_eff q is MS-like for 3;
  1670777776049708416: k = −0.61 ± 0.50, heavier companion allowed, not required; 4437544958802101376 (Keplerian)
  probably heavier (q 1.3–1.5). 929455872320756736: photocentre test inconclusive.
- Model choice (blind): quadratic if it lowers chi2 by > 0.5/window (null max 0.48). Calibration with that rule:
  13 pairs w/o HU 1320: Δρ/ρ −0.8 % ± 2.9 %, PA rms 1.6°, median 2.4 mas (LM fits: data/epoch_image/*_lm3_*).
  Errors (since 2026-12-15, calib_v7): bootstrap = 3.6 × formal, floor 1.3 mas/axis (0.5-2.5); catalogue recipe
  3.6 × formal ⊕ 1.3 mas (ingest BOOT_FACTOR, FLOOR). Was ×5 ⊕ 1.9 with the v4 (pre-cut) calibration.
- 2026-12-09 independent check (/tmp/check.md) addressed: current runs are data/epoch_image/*_v4_* (consistent
  profiling: single-star and ORB6-track chi2 use the same per-window min of cold/warm-from-best-x0 as the fit;
  bootstrap = std, n_boot_mirror recorded). Pilot numbers always from the chosen model (pilot_v4_chosen).
  photocentre.py --beta-eff: centroid response of the blend (beta_eff < f/(1+f)) -> q lower; k error includes the
  image-acceleration bootstrap error. Period-profile ranges quoted for dchi2 < 25 and < 100 (heuristic cuts).
  Frozen samples + how they were made: selections/README.md (some picks were manual).
- LM fit subtleties: warm-start x0 only from the best point so far (rejected trial steps trapped x0 and froze
  bootstraps); the reported chi2 is the per-window min of warm and cold (grid) profiling, as the cold profiler
  sometimes lands in a worse x0 minimum at high S/N.
- G 11-13 (scripts/faint_sets.py, templates_bf_*): ~1 mag less contrast (f>=0.3 from 60 mas, f=0.1 from 90 mas
  with rho biased low); faint nulls <= 0.64; red ORB6 pairs fine for P>30 yr, P<20 yr need Keplerian. Pooling
  faint templates inflates the global noise model and hurts bright fits -> libraries per magnitude range.
- Transits before the first decontamination (OBMT rev < 1317, 2014-09-23; EPSL included) are dropped in
  lsf.read_windows (REV_MIN): broader LSF, single stars fit 5-15x worse, mimics close near-equal pairs and fake
  accelerations. Full-run fits on boom up to 102d87d predate the cut (see LATER.md).
- CTI is measurable in template residuals (asymmetry vs source_dist_to_last_ci, 0.04 % of flux) but harmless;
  the real floor (~25 mas) comes from field-coherent visit-to-visit LSF width changes (scripts/cti_test.py).
  `dza.py ... --cols a,b,c` gives page-level reads for EpochAstrometry (~2.5 MB/source instead of 130 MB).
- Full run: scripts/target_list.py (query/control/build; ESA async is fast again, ARI only sync fallback;
  in_gaia_source is boolean at ESA), scripts/full_run.py (fetch per tile with DZA_MAX_MBPS cap + circuit breaker,
  fit with library by G: <11 templates_all, >=11 templates_faint_all). Server run (2026-12-09, data/fullrun): one fetcher is
  latency-bound at ~2 MB/s, so 3 tmux shards (`--shard i --shards 3`, DZA_MAX_MBPS=1.6, DZA_PAUSE=5 s between tiles)
  give ~4.8 MB/s; fitter -j 100 in tmux `fullfit`, pinned per source with `numactl --cpunodebind` (no --membind:
  with a node's RAM full of page cache, bound allocations stall in reclaim). Set NUMPY_MADVISE_HUGEPAGE=0 for all fits
  (`tmux set-environment -g`): numpy madvises huge pages, and with RAM full of page cache each fault stalls in
  compaction (compact_stall in /proc/vmstat, ~26 % sys time); same fit 193 s -> 54 s, identical results. Fit time ~5-10 s per model. Relative hamp cut: scripts/hamp_ref.py.
- ipd_gof_harmonic_amplitude of single stars depends on ecliptic latitude (median 0.41 at |beta|<10, 0.05 at
  >60): never use a fixed hamp cut. lsf.py template dirs accept DZA parquet as well as csv.
- Per-CCD time LSF corrections (LSF_TIME_PER_CCD=1): with LM neither help nor hurt (Powell-era 'overfitting' was
  the optimiser); off by default.
- Keplerian: scripts/kepler_fit.py (images, optionally + photocentre, --joint), scripts/kepler_profile.py
  (chi2 vs fixed P). Short arcs leave P, e, a degenerate; q (from photocentre) is robust across P.
  scipy Powell *with bounds* returned points worse than its start here: use unbounded transforms.
- `scripts/batch_fit.py`, `choose_model.py`, `inject_grid.py`/`inject_eval.py`, `null_summary.py`: batch tools.
- CPU: run fits sequentially and niced; the laptop fan objects to 6 parallel runs.

## Scripts
- Catalogue + website (static html/, plain JS + vendored Plotly; generated html/{data,plots,download,vendor} not
  versioned). Order: `scripts/ingest.py data/targets/targets.ecsv data/fullrun data/catalogue/fullrun.parquet`
  -> `scripts/fill_astrometry.py data/targets/targets.ecsv` (TAP, ra/dec/plx cache) -> ingest again (adds them)
  -> `scripts/site_plots.py CAT data/fullrun html/plots -j 32` (residual WebPs, ~1.5 s + 0.4 GB each)
  -> `scripts/build_site.py CAT --code-version $(git rev-parse --short HEAD)`;
  serve with `cd html && python3 -m http.server 8765 --bind 127.0.0.1` (ES modules/fetch need http; on boom view via
  `ssh -L 8765:127.0.0.1:8765 boom`, never bind publicly). All of this only reads data/fullrun and is safe while the
  full run is fitting (ingest skips half-written fit files); keep site_plots -j well below the free cores.
- Server `boom` (full run in ~/gaia/data/fullrun, fit -j 100 of 344 cores): from the laptop, read-only ssh/rsync is
  allowed for fetching output; never edit or interfere there. boom cannot reach the private GitHub repo: the laptop
  pushes to it directly (`git push ssh://boom/home/tom/gaia main:refs/heads/laptop`, when Tom asks), then
  `git merge --ff-only laptop` on boom; joint_fit.py/lsf.py/full_run.py must not change during the run.
- Network and local steps are separate. `scripts/fetch_inputs.py [--control] [--images] [--dry-run]` does all
  network access once (target lists, control list, LPVs, NSS cross-matches of whole lists, colours, astrometry, DZA
  images). `scripts/finalize.py [--control] [--keep-thresholds] [--dry-run]` then runs on local files only: ingest ->
  det_threshold -> ingest (-> control: ingest, control_stats) -> classes_tree, paper_figs, paper; refuses to start if an
  input is missing; writes data/catalogue/BUILD_INFO. Site afterwards (site_plots, build_site).
- `scripts/export_lsf.py data/release/lsf [--check IMAGES...]` — the two LSF libraries (pickled caches) as FITS on the
  joint_fit grid (0.5 mas, +-650), + README; `scripts/lsf_release.py` reads them with numpy/astropy only. Verified
  bit-identical to lsf.get_lsf (all gate groups and time bins). Noise: bright A=0.012 B=0.0051, faint A=0.023 B=0.0088.
- `scripts/control_stats.py prepare|analyse` — 1 % control (data/targets/control_list.ecsv, data/fullrun_control):
  selection completeness, twins vs RUWE, thresholds on an unselected sample. `ingest.py --xmatch DIR` per list.
- Release: `scripts/make_release.py [OUT]` -> data/release/archive (tier 1, 2.4 GB: catalogue, inputs, validation, fits,
  code, README from scripts/release_README.md, SHA256SUMS; zstd via Python's compression.zstd, the conda zstd binary on
  boom is broken). Tested 2026-12-15: unpacked into an empty dir, `finalize.py --control` runs offline. Epoch-image mirror
  (tier 2, 423 GB, DZA tile-tar layout) still to do; host https://www.astro.uu.se/gaia-dr4-binaries/ (older server).
  Gaia data licence: CC BY-NC 3.0 IGO, credit ESA/Gaia/DPAC; DZA states no terms.
- `scripts/q_validate.py` (5-fold out-of-fold FDR, A_h-weighted false alarms, Table thr), `scripts/nss_beta_eff.py`
  (centroid response for the NSS-orbit pairs; needs images), `scripts/wide_list.py` (wide-refit rule).
- `scripts/epoch_image_look.py <csv> [--lsf-from single.csv] [--companion DRA DDEC] [--orb6 NAME]` —
  epoch-image windows, AL residuals vs an empirical LSF sorted by scan angle, ORB6 track + variance test.
- `scripts/orb6.py data/orb6orbits.txt` — parse USNO Sixth Orbit Catalog, ρ/θ at any epoch.
- `scripts/fetch_datalink.py TYPE outdir ids|table.ecsv` — batched, retrying DataLink download.
- `scripts/lsf.py` — epoch-image window reader, empirical LSF library (+gate/time corrections), noise model.
- `scripts/lsf_diag.py` — which factors (gate, time, colour, FoV, row…) the LSF residuals depend on.
- `scripts/joint_fit.py TARGET.csv TEMPLATE_DIR [--orb6 NAME] [--quad] [--inject ...]` — pair fit.
- `scripts/calib_summary.py data/epoch_image/calibrun` — joint-fit results vs ORB6.
- `scripts/dza.py TABLE OUTDIR ids|table.ecsv` — fetch per-source rows from the DZA mirror (parquet).
- `scripts/tar_index.py URL` — list members of a remote tar via range requests.
- `scripts/pair_residuals.py TARGET TEMPLATE_DIR` — data−single vs data−pair residual maps.
- `scripts/pilot_summary.py RUNDIR targets.ecsv` — blind pilot summary (new / known WDS / nulls).
- `scripts/photocentre.py EA.parquet IMAGE_joint.ecsv` — photocentre acceleration from epoch astrometry
  vs relative acceleration from images -> k = beta − B -> mass ratio q (consistency check of pairs).
- `scripts/fig_concept.py` — Fig. 1 of the paper (B 1870: geometry, profiles along/across the pair, width vs scan
  direction against the ORB6 prediction).
- `scripts/paper_figs.py` — injection-grid, detection-class and calibration figures for the paper.
- `scripts/fit_pair.py` — older two-stage (per-transit w, then |w| orbit) fitter, superseded.
- `scripts/fetch_example.py [source_id]` — TAP row + NSS orbit, epoch astrometry (5-par fit, AL
  residuals) and epoch photometry for one source; default Gaia BH3. Output in `data/<source_id>/`.
