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
   Still to do: (b) 1 % random control without RUWE/hamp cut (7e4 sources, 0.26 TB).
   (c) extend validation to G 11-13 (79 % of the selected sample is G>11.5). Note: DZA email may have quoted
   the old 1e5 / 0.4 TB estimate; real request is ~1.6 TB (+0.26 TB control).
3. Larger template library (a few hundred single stars over many fields, matched in G/colour to targets):
   the per-CCD time correction neither helps nor hurts with ~50 templates (LM re-test); also needed for redder targets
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
