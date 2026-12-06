# Plan / handoff (epoch-image pair fitting, Gaia DR4)

State 2026-12-06: method validated (calibration on 14 ORB6 pairs, blind injection grid, high-RUWE nulls,
bootstrap errors), pilot of 26 sources done (4 strong new pairs, photocentre-confirmed), Keplerian fits +
period profiles, page-level DZA reader. Paper draft paper/gaia_pairs.tex has the full story incl. Discussion
of caveats. DZA email sent 2026-12-06 (Sunday); wait for their answer before any large fetch.

## Next (in rough order)
1. Throttling for the full run in scripts/dza.py: rate cap (MB/s), max 2 connections, back-off on 5xx,
   circuit breaker after repeated failures, resumable job list sorted by tile/member. Adapt to DZA's reply.
2. Candidate selection for the full run (TAP, light queries): G < 13 (2-D windows), RUWE / astrometric_gof
   elevated, ipd_frac_multi_peak <= 2, no resolved neighbour < ~0.5"; decide whether to include NSS sources
   (useful for q) and where to cut in distance. Estimate counts first (0.1 % random_index sample).
   For binary statistics (paper Sect. 5.8): keep NSS/acceleration sources, and fit a random subsample without
   RUWE preselection to measure whether RUWE selection misses twins (f~1 blends are symmetric).
3. Larger template library (a few hundred single stars over many fields, matched in G/colour to targets):
   the per-CCD time correction failed by overfitting with ~50 templates; also needed for redder targets
   (colour term clipped at template range) and to retest the time/scan-angle leak.
4. Second, larger calibration set (more ORB6/INT4 pairs with recent speckle) incl. small rho (< 70 mas) and
   larger Delta m; check HU 1320 against individual speckle measures (INT4).
5. Open science questions from the pilot: 412879539795591552 mass too low (0.65–1.0 Msun vs ~1.8 expected;
   rho underestimated at f~0.45?); 4437544958802101376 and 1670777776049708416 have faint but heavier
   companions (triple / compact-companion candidates) -> look up spectroscopy, RVS epoch RVs, literature.
6. Joint Keplerian fit as the default model for detected pairs (with period profile); background term in
   the noise model before going to G 11–13.
7. Later: binary-statistics discussion after the full run (TODO subsection in the paper); AL-only windows
   (G 13–16) as an extension.
