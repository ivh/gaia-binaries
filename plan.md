# Plan / handoff (epoch-image pair fitting, Gaia DR4)

State 2026-12-06: method validated (calibration on 14 ORB6 pairs, blind injection grid, high-RUWE nulls,
bootstrap errors), pilot of 26 sources done (4 strong new pairs, photocentre-confirmed), Keplerian fits +
period profiles, page-level DZA reader. Paper draft paper/gaia_pairs.tex has the full story incl. Discussion
of caveats. DZA email sent 2026-12-06 (Sunday); wait for their answer before any large fetch.

## Next (in rough order)
1. Throttling for the full run in scripts/dza.py: rate cap (MB/s), max 2 connections, back-off on 5xx,
   circuit breaker after repeated failures, resumable job list sorted by tile/member. Adapt to DZA's reply.
2. Candidate selection: counts DONE (scripts/sample_counts.py -> data/sample_g13_1e-3.ecsv, 0.1 % random_index,
   scripts/full_run_counts.py; paper Table tab:fullrun). G<13: 7.3e6; RUWE>1.4 & mp<=2: 1.1e6 (73 % NSS);
   + hamp>0.3: 4.6e5 = 1.6 TB DZA, but ~240 core-days of joint fits -> CPU is the bottleneck.
   Take RUWE/hamp/mp from all_source_astrometry (null in gaia_source for NSS rows).
   hamp separates image pairs (0.34-2.2) from NSS photocentre nulls (0.01-0.38), checked at G<10.5 only.
   Pseudocolour C - nu_eff_used (all_source_astrometry, data/sample_g13_1e-3.pc.ecsv) is a second blend indicator:
   RUWE>1.4 & hamp>1: 77 % have (C-nu)/sigma > +3 (1 % < -3), hamp<0.3: ~symmetric; NSS fraction falls from
   96 % (hamp<0.1) to 16 % (hamp>1). photocentre.py --colour (free C term): q unchanged within 0.01 except
   1670777776049708416 (2.65 -> 2.53); our dC = -(AGIS C-nu), i.e. sign convention of colour_factor_al.
   2026-12-07: joint fit now LM (~5 s/source, scripts/joint_fit.py), so no pre-screen needed; CPU ~27 core-days for
   4.6e5 sources; the limit is DZA volume. Threshold re-derived (>3, >5 if f<0.1); grid extended to f=0.03/0.05,
   rho=180 (inject_grid_lm3; lm3 = final fitter, all validation sets). Error floor corrected to 1.9 mas/axis. Remaining: G 11-13 validation; photocentre test for 929455872320756736;
   669956216039990656 (NSS null with faint 53-mas companion?);
   hamp of SINGLE stars depends strongly on ecliptic latitude (scan-angle coverage): median 0.41 at |beta|<10,
   0.05 at |beta|>60 (RUWE<1.2, 0.1 % sample); 65 % of single stars near the ecliptic have hamp>0.3. Pilot
   detections vs NSS nulls still separate at matched |beta|, but the full-run cut must be relative, e.g. hamp /
   median_single(|beta|, G). Paper Table 7/8 and Sect. 6.1 need this caveat.
   Faint validation DONE 2026-12-07 (scripts/faint_sets.py; data/epoch_image/faint_*, templates_bf_{all,loo}):
   G 11-13 injections (8 hosts): complete from 60 mas only for f>=0.3; f=0.1 from 90-130 mas with rho biased low
   5-13 mas; f<=0.05 not recovered. Faint nulls: dchi2/win <= 0.64 (threshold 3 very safe; lowering it gains
   only mislocated faint companions). 15 red ORB6 pairs (BP-RP 1.3-3.1, G 9-12.2): all detected; P>30 yr:
   drho/rho -1.2 % +- 1.3 %; P<20 yr need Keplerian, ORB6 track fits images better than our model.
   Pooled bright+faint library degrades bright calibration (-1.7 +- 3.5 % vs -0.8 +- 2.9 %; noise model A,B
   global) -> use G-dependent libraries / noise model in the full run. Paper not yet updated with this.
   2026-12-07 CTI test (scripts/cti_test.py, data/cti_windows.ecsv; EA of templates in data/epoch_astrometry/templates):
   CTI asymmetry vs time since charge injection 14 sigma but 0.04 % of flux, harmless. Found instead: field-coherent
   visit-to-visit width changes (up to +-3e-3, -8e-3 early 2014) -> fake pair 20-30 mas at common PA per field =
   origin of the 25-mas floor. Per-visit correction from co-temporal field stars (visit_corr.py, joint_fit
   --visitcorr) tested: cleaner bright nulls, |drho| at 25 mas 2.4->0.6, floor unchanged -> NOT in standard fit,
   only as a check for candidates near the floor (decided 2026-12-07). Keplerian on 9 short-period red ORB6 pairs: 6/9 ok,
   HDS 184 + YMG 3 search failures (kepler_fit still Powell), JNN 57 off ORB6. 929455872320756736 photocentre
   test inconclusive (direction ok, q>=0.42, but ~3 sigma vs image curvature).
   2026-12-07 full run READY (waiting for DZA): data/targets/targets.ecsv = 3.54e5 sources (G<13, RUWE>1.4, mp<=2,
   hamp > p90 of single stars per (|beta|, G), data/hamp_ref.ecsv), 1788 tiles, 1.24 TB; control
   data/targets/control_1pc.ecsv = 72922 sources (0.26 TB). Run: DZA_MAX_MBPS=5 uv run scripts/full_run.py fetch
   data/targets/targets.ecsv data/fullrun ; uv run scripts/full_run.py fit ... -j 16 --follow (in parallel; keeps
   images, .failed markers, BLAS threads = 1). -j 15 keeps pace with 5 MB/s at 10 s/source: time it on the server.
   Libraries: G<11 templates_all, G>=11 templates_faint_all (split adopted: faint f=0.1 bias 6-14 -> 2-5 mas;
   no background term). ~10 s/source (lin+quad) -> 41 core-days.
   Old: (b) 1 % random control without RUWE/hamp cut (7e4 sources, 0.26 TB).
   (c) extend validation to G 11-13 (79 % of the selected sample is G>11.5). Note: DZA email may have quoted
   the old 1e5 / 0.4 TB estimate; real request is ~1.6 TB (+0.26 TB control).
3. Larger template library (a few hundred single stars over many fields, matched in G/colour to targets):
   the per-CCD time correction neither helps nor hurts with ~50 templates (LM re-test); also needed for redder targets
   (colour term clipped at template range) and to retest the time/scan-angle leak.
4. Second, larger calibration set (more ORB6/INT4 pairs with recent speckle) incl. small rho (< 70 mas) and
   larger Delta m; check HU 1320 against individual speckle measures (INT4).
5. Pilot follow-up, 2026-12-09 (after /tmp/minireview.md): DR4 epoch RVs (data/epoch_rv, DataLink
   EPOCH_PARAMETERS_RVS_SINGLE) are in the paper (Sect. sec:rv). 412879: RV slope -0.43+-0.07 km/s/yr -> z ~ rho,
   M 1.3-1.8 (the low Keplerian mass came from z ~ 0); 4437: periastron-like RV minimum ~2018 plus 1-2 km/s
   short-term variation -> third body; 1246: vbroad 19-30 km/s and RV jump after 2018.9 -> lines separating.
   Open: (a) Keplerian image chi2 is WORSE than the quadratic by 0.8/0.4 per window for 1246/4437 (quadratic accel
   has 8/12 mas/yr2 non-radial component): Keplerian search failing or LSF-biased curvature? Try LM Keplerian /
   more seeds / radial-only acceleration. (b) SB2 fit of epoch RVS spectra for 1246. (c) per-window forward model
   of the blend centroid in photocentre.py (k, parallax; chi2/dof 60-200 now). (d) k_RVS vs k_G (colour).
   (e) HIP 69214 = 1246: Kervella PMa S/N 6.4 -> HGCA in a joint fit. Only 1246 of the 5 is a Hipparcos star.
5b. Review follow-ups that use the full-run output (no extra fetch), 2026-12-09:
   - matched null sets: targets with nss_two_body_orbit P > 1 yr and expected rho < 10 mas (only hamp<2 required by
     DPAC; our 24 nulls have P<1 yr -> hamp<0.5 by DPAC acceptance, Arenou+2026 App. B); control stars RUWE<1.2;
     LPVs / red giants among the targets (vari_long_period_variable). Re-check thresholds 3 / 5 on these.
   - calibration on DR4-resolved pairs at 120-250 mas among the targets (nss_resolved_pair / resolved_pair_orbit):
     rho, PA, relative motion and DeltaG without orbit extrapolation.
   - WDS controls: compare rho/PA with the latest WDS / INT4 measures; INT4 for HU 1320 and the ORB6 pairs.
   - twins vs RUWE in the 1 % control (detected pairs with RUWE<1.4 as a function of f, rho).
   - per-region injections (scan-angle coverage, ecliptic latitude) for the selection function.
   - epoch RVs for all detections with G_RVS < 14 -> z and total mass with Eq. mmin.
   - intermediate data product (seasonal relative positions with covariances, f fixed); SA_PHOTO check per pair.
   - WIDE-COMPANION ALIASING (data/epoch_image/inject_wide, 2026-12-09): companions at 500 mas are found as false
     pairs at 85-210 mas in 8/24 injections (dchi2/win 7-350); started at truth chi2 is 2e4-5e5 lower -> search
     failure (seeds |w|<=250, rho grid <=190). Code frozen during the run: after it, refit all detections with seeds
     to 550 mas (transit_scan wgrid and the coarse rho grid in joint_fit.py) and compare chi2.
6. Joint Keplerian fit as the default model for detected pairs (with period profile); background term in
   the noise model before going to G 11–13.
7b. Catalogue website prototype (2026-12-10), static html/ + plain JS + Plotly (vendored):
   pipeline: scripts/ingest.py data/targets/targets.ecsv ROOT data/catalogue/fullrun.parquet [--sqlite]
   (blind model choice, detection, recipe errors, classes pair/near_floor/null/suspect, flag) ->
   scripts/fill_astrometry.py (ra/dec/plx cache) -> scripts/site_plots.py (residual WebPs, 80 kB each vs 141 kB PNG)
   -> scripts/build_site.py (html/data: one binary file per column, 500-row JSON shards, completeness grids;
   html/download). Pages: index, explore (rho-f plane + completeness, free scatter, CMD, histogram; range filters with
   mini-histograms, box-select sets ranges, URL hash = shareable view, CSV of selection), source (fit, sky track,
   residual map, prev/next through the selection), about, download. Tested with headless Chrome (playwright).
   Built from 93k boom fits copied to data/fullrun_boom (+94 image files); plots rendered with boom's code
   (boom/main ca58e71, fetched as remote-tracking ref, not merged: boom has f1cedff joint_fit NaN-step fix, laptop the paper).
   Open: (a) suspect cuts rho>600 mas / |mu_rel|>100 mas/yr are ad hoc (894 of 93k; 20 'detections' had mu_rel>100);
   (b) red-giant branch among detections in the CMD (BP-RP 2-6, M_G ~ -2): LPV/AGB photocentre or real? -> 5b null set;
   (c) hosting (plots 15-65 GB, data ~35 MB of columns + ~120 MB shards at full scale); (d) residual maps on boom for all
   detections; (e) WDS/ORB6/NSS cross-matches into ingest; (f) merge boom/main into main.
7. Later: binary-statistics discussion after the full run (TODO subsection in the paper); AL-only windows
   (G 13–16) as an extension.
