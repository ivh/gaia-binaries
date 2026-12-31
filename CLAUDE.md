# Close pairs in Gaia DR4 epoch images

Started 2026-12-04 as a search for low-hanging fruit in the fresh Gaia DR4 (released 2026-12-02); since then one project: measuring pairs
at 40-250 mas in the public epoch images. Paper: `paper/gaia_pairs.tex`. Overview for outsiders: `README.md`. Open points: `LATER.md` and the
`\todo`s in the paper. How the method came about: Appendix A of the paper, `docs/sessions/`, git history.

Python via `uv` (pyproject.toml). Data go to `data/` (not versioned). Paper: `cd paper && latexmk -pdf gaia_pairs.tex` (without TeX:
`uvx tecto -X compile gaia_pairs.tex`).

**Branches** (public repo, github.com/ivh/gaia-binaries): work goes to `main`. The published versions are the tags `v1` (c85a558) and `v2` (ac8e094, 2026-12-31: arXiv v2, Zenodo 10.5281/zenodo.25717994, the site). For larger changes to `html/` use a branch:
what neon pulls is live at once.

## The method as it is now
Numbers belong in the paper and `data/catalogue_v2/results_numbers.json`, not here.
- **v1 = git tag `v1`** (c85a558; arXiv v1, Zenodo). The code on `main` has the current method only: no switches to reproduce v1, whose fits it reads but no longer makes or classifies. Folders of v2: `scripts/paths.py`
  (fits `data/fullrun_v2{,_control}`, catalogue `data/catalogue_v2`, lists `data/targets/v2`). `data/catalogue/` holds the published v1 catalogue, write-protected; the frozen validation samples were drawn from it.
- **v2 (2026-12-27)**: the LSF of all new fits (charge, time steps per FoV, red stars per CCD): built by `lsf_v2.py`, exported to `lsf/v2/`, see `LATER.md`. For G = 13-19.5 (1-D windows) `lsf_1d.py` with its own file and
  the fitter `fit_1d.py`, see `docs/faint_extension.md`. Folders of fits record
  their LSF in a file `LSF` (none = v1); tools that evaluate existing fits follow it (`lsf.match_fits`). The item LSF below describes the base profiles, which come from v1. Paper: v2 in the main text, v1 only in Appendix app:v1.
- **LSF** (`lsf.py`): cubic B-spline per (FoV, CCD row, AF strip) from single template stars, plus additive corrections per gate, per time bin and
  linear in BP-RP. Two libraries, split at G = 11: `data/epoch_image/templates_all` and `templates_faint_all` (caches `*_lsf.pkl`; pooling them hurts
  the bright fits). The cache does not notice changes in `read_windows`. Windows dropped: OBMT rev < 1317 (before the first decontamination), gate
  flags or expected saturation (>3e6 electrons from G and gate), shape other than 18×12 or peak within 2 samples of the edge. For catalogue fits pass `joint_fit.py --g G` (automatic in full_run and null_companions). Omitting G retains the original selection for calibration and older fits.
- **Fit** (`joint_fit.py`): companion position and linear motion (+ acceleration with `--quad`) at the mean epoch, flux ratio f = exp(s); position and
  flux of each window profiled out, so only the image shape counts. Levenberg-Marquardt from many seeds incl. the mirror solution. Acceleration kept if
  chi2 drops by > 0.5 per window. x0 warm starts only from the best point so far; the reported chi2 is the per-window minimum of warm and cold profiling.
- **Competing solutions**: `alt_*` is the best distinct alternative found for the same model. Require 5 mas rms track difference (one vote per transit, modulo a global sign flip) or a factor of 1.5 in f. No detection cut on the penalty.
- **Wide seeds** (`--wide`): refit for f < 0.1 and q < 0.3 in the *default* fit (`wide_list.py`), nulls included. `finalize.py --no-wide` writes the
  lists (one per sample, both models are refitted). They are frozen within one generation of default fits: `wide_list.py` neither overwrites them nor accepts a catalogue that has adopted wide fits.
- **Detection** (`qvalue.py`): q-value (tail-area false-discovery rate, not the "local FDR" of the statistics literature) near (G, rho, f); q < 0.03. Nulls: targets with an astrometric NSS
  orbit, a(1+e) < 10 mas; from 60 mas outwards without those that have a confirmed third star (`null_companions.py`) and with the low-RUWE stars of the control sample. Do not use the latter closer in (false pairs at high A_h). Null fits pile up at rho < 30 mas and f < 0.06. The older threshold per G bin is only kept as column `thr_det`.
- **Classes** (`ingest.py`): pair (40-250 mas), near_floor (< 40), outside_range (> 250, mostly neighbour light), null, suspect. Suspect = bad_windows
  (> 5 % of the windows saturated or mixed-gate *and* fewer than 100 good ones left or a DR4 neighbour < 2", `qvalue.bad_windows`, tested by `window_eval.py`; also out of the nulls and the q map; counts in `data/xmatch*/gates.parquet` from `saturation.py count`),
  too_bright (G < 5.6, likewise out of the q map), no single-star chi2, runaway. Warnings leave the class: poor_fit (reduced chi2 > 1), dr4_secondary, near_neighbour (DR4 companion < 1.6"),
  weak (not detected with the NSS nulls alone), faint_close, faint_wide, red, lpv. `reclass.py` re-applies the window and range rules to a finished catalogue.
- **Errors**: 4.1 x formal; for positions also 1.3 mas per axis and 1.0 mas x (1+f)^2/4f x (100 mas/rho)^1.5 in quadrature, which also gives the error of f (df/f = 2 drho/rho) plus 0.005 (`position_errors.py`, 2026-12-29). NaN where the Hessian is not positive definite; for faint pairs a missing error
  is a warning sign in itself.
- **Control sample**: random 1 % of G < 13, fitted alike. The selection keeps 73 % of its pairs at 40-200 mas but 12 % at 200-250 (multi-peak cut): quote
  the two ranges separately. Twin fractions only from the control.
- **Keplerian fits** (`kepler_fit.py`, `kepler_profile.py`): selected pairs only. Short arcs leave P, e, a degenerate, the period profiles have not converged
  (no masses from them), and orbits that close within the window are not found without a starting orbit.
- Not worth doing again: per-CCD time corrections, per-visit LSF corrections (do not move the floor), CTI (harmless), a fixed harmonic-amplitude cut
  (depends on ecliptic latitude), median-based statistics for the ORB6 pairs (hid failures).
- Before adding any correction, quantify its gain on the validation sets and weigh it against a more complicated method.

## Pipeline
1. `fetch_inputs.py [--control] [--images]`: all network access (lists, cross-matches, colours, astrometry, DZA images). `saturation.py count` needs the images.
2. `full_run.py fetch|fit` per list (be gentle with the DZA mirror: 3 shards, DZA_MAX_MBPS=1.6, DZA_PAUSE=5, ~5 MB/s in total), `--wide` refits. On neon: `neon.py`.
3. `finalize.py --out DIR --root ROOT` (control in ROOT_control): local files only; stops once for `null_companions.py`. ingest -> q map -> ingest -> control -> classes_tree, nss_orbit_summary, paper_figs, results_figs, paper;
   writes `DIR/BUILD_INFO`. `--keep-thresholds` keeps the q map. Then `results_gallery.py --redraw` (needs images; the caption of
   fig:breakdown describes one of the listed stars) and, if inputs changed, `q_validate.py`, `fig_concept.py`, `fig_firstlook.py`.
4. Site: residual maps on neon with `neon.py start maps` (`site_plots.py`; needs the final catalogue), `build_site.py CAT --code-version REV`; view with
   `cd html && python3 -m http.server 8765 --bind 127.0.0.1` (never bind publicly). Planet candidates (`html/planets.html`, star pages via `js/planet.js`): `planet_site.py table` and `maps`, laptop only, independent of the full run.
5. Release (into a new folder): `export_lsf_v2.py`, `make_release.py --server` (on the server with the fits: fits only) then `--local` (laptop: validation and the rest, after copying both fits archives). Use `--prepare` for the laptop files alone. Check with `reproduce.py` (--paper, --sample N, --all). Epoch images (453 GB) are mirrored separately.

Validation sets live in `data/epoch_image/*_v7_*`, `resolved_calib`, `inject_*`, `data/nss_orbits_v2` (DR4 photocentre orbits: `nss_orbit_run.py`, `nss_beta_eff.py`); how the samples were made: `selections/README.md`.
Every script has a docstring with its usage. Tests: `uv run python -m unittest discover -s tests`.

## Machines
- **neon** (server, EPYC 7551P with 32 cores in 4 NUMA nodes, 256 GB, also hosts the website and the image mirror; other services go first): the full run goes through `scripts/neon.py` (see its docstring), which Tom starts there. The v2 default fits were made there (2026-12-28 to 31), the wide refits on the laptop (`wide_local.py`). Code gets there through GitHub: it is on `main` and gets `git pull --ff-only`, not for fitter files while a run is going. Generated data (`html/data`, `html/download`, maps, `data/targets`) go by rsync, never with `--delete`. All further server work happens on neon too. Slower than boom, and the
  website must stay responsive: few workers, niced. No ssh from here, give Tom the commands. Its checkout is also the live site: changes in `html/` are public as soon as it is pulled. Our own HTTPS access: https://neon.physics.uu.se/gaia-dr4-binaries/ (www.astro.uu.se is only a proxy for it, but the address for readers).
- **boom**: no longer used for computing (since 2026-12-26), stays as a backup. The v1 full run was made there (~/gaia); the timings in the paper and in `LATER.md` are from boom with up to 100 workers.
- While fits or Hessians run, `joint_fit.py`, `lsf.py`, `fit_errors.py` and the LSF caches must not change there: every fit process re-reads them.
- Fits: one thread each, `NUMPY_MADVISE_HUGEPAGE=0` (with RAM full of page cache, huge-page faults make fits 4x slower), pin with
  `numactl --cpunodebind` but never `--membind`.
- Laptop: at most ~3 fits in parallel, niced (fan).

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

# Gaia DR4 reference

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
  `gates` is a bit field per CCD: 0-3 gate (0 = none), 4 gate release, 5 several gates in the window, 6 differs from the on-board table,
  7 reconstructed on ground (negative in a signed byte); CCDs without a window also carry gate 0 (check `n_samp_al`).
  Window flux = 10^(0.4 (18.12 - G)) e- per TDI line for every gate until it saturates at ~3e6 e- (G < 4.9 always).
  Centre profiles with a peak fit, not a flux centroid (window truncation bias up to 20 mas).
- Don't look up DR4 sources by DR3 source_id; join through `gaiadr4.dr3_neighbourhood`.
- `vari_*`: ~16% of VARIABLE sources show scan-law periods; spurious variability is deliberately not removed.
