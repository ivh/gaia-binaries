# Open points

Done items are removed; see git history (last long version: 8eda1f5).

## State (2026-12-31)
v2 submitted to arXiv (replacement of 2612.32202, package made from 0ce11da). Catalogue `data/catalogue_v2` (built from 0ce11da), release archive `data/release/archive_v2` (`make_release.py`, checked with `reproduce.py --paper`), Zenodo DOI 10.5281/zenodo.25717994.
Going public: publish the Zenodo record, push `main` and `v2`, tag `v2`; then the site: copy `html/{data_v1,data,download,plots_planets,vendor}` to neon (no `--delete`), merge there. The residual maps are in `html/plots_v2` on neon.

## State of v1 (2026-12-22)
Paper out as arXiv:2612.32202 (astro-ph.SR, cross-list IM, CC BY 4.0); linked from Zenodo, the website, `README.md` and the GitHub description.
Zenodo record of v1: 10.5281/zenodo.25374000 (concept 10.5281/zenodo.25373999), one tar built from c85a558
(`data/release/gaia_dr4_pairs_c85a558.tar`).
Zenodo DOI of v2: 10.5281/zenodo.25717994 (from Tom, 2026-12-28; does not resolve before the record is published). Already in the paper's release section; at the release this and the new title ("Close pairs and false planets in Gaia DR4 epoch images", 2026-12-28) also in `README.md`, `scripts/release_README.md`, `html/index.html` and `html/download.html`.

## Later
- **Consider extending the catalogue to 350 mas.** With the v2 cuts this would add 4882 targets and 776 control pairs.
  Inject companions at 200–350 mas with f = 0.01–0.03. The 168 DR4 primaries in the control sample that pass the other
  cuts at 250–350 mas have fitted f >= 0.045 (paper, Appendix app:range).
  Extend the half-mission test for third stars to the additional NSS nulls selected by any of the q maps.
  In `q_validate.py` reapply the runaway cuts to held-out detections, since the stored flags depend on the full map
  (one of the 12 wider NSS nulls has relative motion of 299 mas/yr). Rebuild the q maps and check contamination,
  especially at G < 11 and high A_h, before updating the selection fractions and catalogue and paper numbers.
- Submit to A&A (A&A wants line numbers back: drop the two `\nolinenumbers` added in a703dbe).
- arXiv v1 is a703dbe (Box 524, no line numbers); Zenodo v1 is c85a558 (old postal box 516, line numbers). Text and numbers are the same,
  so no new Zenodo version for this alone.
- CDS at acceptance, then replace the `% TODO` in the paper's release section with the reference.
- Ask J. A. Docobo for the 2023.6 measure of HU 1320: not published (circular 213 gives only the date, INT4 closed in 2018).
- Gallery figures: the residual maps now use the fitter's own profiling (82204cc). For detected pairs the change is invisible
  (rms 3 % of the colour scale, at most 10 %), so the arXiv v1 figures can stay; only runaway nulls at rho > 400 mas change visibly.

Never rsync the site with `--delete`: the residual plots and the image mirror (`html/images/`) live only on the web server.

## v2 of catalogue and paper, for the A&A submission (not before late January 2027)
- **LSF v2 is settled (2026-12-27)**: variant `gvrc` of `scripts/lsf_v2.py`, which is `gvr` (below) plus red terms for each CCD, fitted last. Stars with BP-RP < 1.7 have the same LSF in both, so the tests of `gvr` on normal
  stars stand. The two telescopes need nearly opposite corrections for red stars, which a common one cannot give. On 240 red nulls and injections: detected and right 57 -> 62 +- 2 % (BP-RP > 2.5: 39 -> 47 +- 5 %), false equal pairs
  4.6 -> 1.7 %; in the sample of 600 red stars false pairs below 40 mas at BP-RP > 3.5 7.5 -> 0.6 %. Of 309 control stars
  with BP-RP > 3, 2.3 % pass as close pairs instead of 26 % (normal stars 1.7 %). Since 2026-12-29 such stars (BP-RP > 2.6) are no longer suspect below 40 mas and keep the warning `red`: among single stars with A_h
  above the cut only 78 are this red, 3 of them pass (1-10 %).
- **`gvr` (2026-12-26)**: Base profiles of the two v1 libraries plus charge (Q, Q^2, separately for ungated and gated windows), ten break dates
  with profiles per FoV (the telescopes drift in opposite senses), constants per gate and CCD, seven red nodes to BP-RP 6.5. Self-contained files in `lsf/v2/`, reader `lsf_v2_release.py`, written by
  `export_lsf_v2.py`. Model, fits and tests in `data/lsf_v2/` (`build.log`, `paper.txt`), evaluation `lsf_v2_eval.py`. Story and v1-v2 table: paper, Appendix app:v1. Charge = median rate x exposure of the gate, never the flux
  of the window. Fit the red nodes last, or they spoil the rest.
  - 1800 injections into 1800 new nulls, 3 % false alarms: 67 -> 78 +- 1 % detected and right (red stars 35 -> 57 +- 4). ORB6 1.9 -> 2.1 mas, DR4 pairs 0.59 -> 0.53: no significant change. Bootstrap factor 4.1 and floor 1.3 mas unchanged.
  - Tested without gain: one library for all magnitudes (`ugvr`: same detections, worse chi2 at G < 10.5), AC position on the CCD (variant `gvmr`: windows 8 % better, but +0.1 +- 0.7 % detections in 1560 injections; the first 750 had said +1.6 +- 0.8), linear time per CCD, smaller noise terms, weights from the measured errors.
- **Larger null sample** `selections/nulls_v2.ecsv` (`scripts/null_sample.py`): 900 low-RUWE stars, half of them with high A_h, and 900 NSS nulls. Low-RUWE stars behave like the NSS nulls. All fitted with v1 and v2 (sets
  `nulls_a/b`, `inject_a/b`), so they can enter the q map.
- **v2 full run**: default fits running on neon since 2026-12-28 (`scripts/neon.py`, commit 844028d). Folders: `scripts/paths.py`. Then:
  1. On neon merge the newer `neon.py` (its `pack` adds the tile markers), `pack default`; copy the archive here and unpack. 2. `finalize.py --no-wide`: first catalogue, q map, wide lists. 3. `neon.py manifest`, commit, copy
  `data/targets/v2/` to neon; there `check`, `start wide`, `pack wide`. 4. `finalize.py`: stops for `null_companions.py` (~150 stars, two halves each), then once more. 5. Bootstrap factor and floor are unchanged with v2 (4.1, 1.3 mas).
  6. Residual maps: `neon.py manifest` again (the final `finalize.py` writes `data/targets/v2/maps*.parquet`), commit, copy the lists, on neon `check`, `start maps` -> `html/plots_v2` (0.14 s per map on the laptop, 18 GB in all).
  7. Site, **together with the new arXiv version** (Tom, 2026-12-28): branch `site-v2`, not merged because the site would change at once. Built and tested with 357 stars: v2 everywhere, v1 (numbers, class, residuals) selectable on the
     page of a star (`&v=1`, key `v`), summary of what is new with links to v1 in `html/about.html`. To do: `git merge site-v2`; in `html/js/source.js` the note on errors lacks the new term (`M.rules.sys`, `sys_power`) and `fakeRegion` must go (no `red_rho` any more), also the red rule in `html/about.html`; the rest of `html/about.html` (Method, rules, numbers, columns: still v1), start page (0.7 % false
     pairs; the example is v2 since 2026-12-30), Zenodo link of v2; `build_site.py`, which first moves the v1 data to `html/data_v1/` (it must run where `html/data` is still the v1 build). On the server copy `html/data_v1` before `html/data`; keep `html/plots`.
     **Planet candidates on the site** (2026-12-30, on `site-v2`): `html/planets.html` and a section on the star page, also for the ~6000 candidates outside the catalogue; the search takes ASOI numbers. Data from the laptop: `planet_site.py table` -> `html/data/planets/`, two CSVs in `html/download/`;
     `planet_site.py maps` -> `html/plots_planets/` (~0.2 GB, resumable, ~2 s per star). Copy all three to the server with the rest. Five verdicts: the 55 stars of `companions.ecsv` with one orbit count as pairs, as in the paper. Unpublished like the section itself: nothing of it goes into `v2` before the new arXiv version.
     Photocentre orbits (Sect. sec:res_masses): done with v2 before the full run (2026-12-29: `nss_orbit_run.py data/early_v2`, `nss_beta_eff.py` -> `data/nss_orbits_v2/`), `finalize.py` only makes the summary. With the v1 classes 172 pairs pass instead of 138, median mass ratio 0.73. Compare a few fits in
     `data/early_v2` with those of the full run; they should be the same. For the release: `data/nss_orbits_v2` instead of `nss_orbit_test` in `make_release.py`, and the epoch astrometry in `data/early_v2/astrometry`.
  8. Paper: `paper_numbers.py` (table of old and new values, then `--apply`), the rest by hand; keep a copy of the catalogue of `--no-wide` as `data/catalogue_v2_nowide`. What is new and the comparison with v1: App. app:v1; the list on the site (`site-v2`, `html/about.html`)
     needs the new errors and the growth below 40 mas, and red stars are no longer suspect. Until the wide fits are done, do not change the fitter files listed in `neon.CODE`.
     arXiv comments field: "v2: new line spread function, all stars refitted, more pairs; planet candidates tested; changes from v1 listed in the appendix". Deadline for the announcement before the long weekend: Thu 2026-12-31 14:00 ET
     (20:00 CET), the next one is Mon 2027-01-04 14:00 ET.
     Then let `lsf._save_colours` create `data/` itself (a fresh clone crashed there) and drop `mkdir -p data` from `README.md`.
  **Rehearsed on 2026-12-29** in a copy (~/gaia/rehearsal: v1 fits of both samples, 997 stars with v2 fits): steps 2 and 4, `q_validate.py data/catalogue_v2 --companions data/targets/v2/null_companions.ecsv`, the merge of `site-v2` (no conflict) and `build_site.py` all run. On the laptop: `--no-wide` 10 min,
     `null_companions.py` 9 min, each `finalize.py` 6-12 min. To look at in the real run: (a) single control stars with BP-RP > 2.6 detected below 40 mas: 1343 of 3260 with the v1 fits, ~65 expected with v2; (b) `wide fits adopted: lin N, quad N of M rule members` in the log: N must be M minus the failures, `ingest.py` keeps the default fit of the
     others silently; (c) the curves of completeness on the site still come from v1 injections (`inject_grid_v7` in `build_site.py`); (d) the abstract has 341 words, A&A allows 300.
  **The live site is the `html/` of neon's checkout** (branch `v2` since 2026-12-28): every change to `html/` goes public when it is merged there. Keep those of step 7 out of `v2` until then.
- **After the v2 full run, delete what only v1 needs** (all in git tag v1 and on Zenodo): `lsf.match_fits` and the v1 files in `lsf/`,
  `null_refit.py`, `gained_refit.py`, and other one-off scripts whose result is in the paper. Keep what `lsf_v2.py` needs to build v2 (the v1 base profiles).
  Update the rules in `html/about.html` (still v1, like the catalogue it shows), and in `make_release.py` the list of validation folders and `release_README.md`.
- **Paper**: main text has v2 only. `\todo{x}` marks about 120 numbers that need the full run, x is the v1 value (printed with `\vonetrue`); `\todonote{}` and `\vonefig` flag sections and figures. Tables and numbers of the validation come
  from `scripts/paper_v2.py gvrc --clean`, the comparison with v1 (App. app:v1) from `paper_v2.py gvr`. `inject_grid`, `detection_classes` and `calib_errors` in `paper/figs/` are leftovers of v1 that nothing uses or draws any more.
- **Faint part of the v2 LSF** (G 13-19.5, 1-D windows): `lsf/v2/gaia_dr4_empirical_lsf_v2_1d.fits`, same reader, belongs in every release of v2 (`make_release.py`
  copies all of `lsf/v2`). It is self-contained. Calibration and injections use the frozen `lsf/calibration/gvr_faint.fits`. To rebuild, run `lsf_1d.py build`, `refine` twice and `export`. Subsequent changes to the 2-D library leave this calibration alone. Fitter `fit_1d.py`, tests and plan in `docs/faint_extension.md`.
- **Planet candidates** (paper Sect. sec:planets, `scripts/planet_candidates.py` -> `data/planet_candidates/`): done with v2 and independent of the full run. Inputs: `bright_candidates.py` (G < 13), `faint_orbit_test.py` (G > 13),
  `faint_split.py`, `faint_red.py`, `selections/spectroscopy.ecsv`; black holes `faint_bh.py`. Orbits of the pairs (2026-12-28): `candidate_orbits.py` -> `orbits.ecsv`, `orbit_numbers.json`; `make_release.py` packs both tables. The result is unpublished: **do not push `v2` before Tom decides** (2026-12-27). For the release: the table, and the images of the tested stars
  (DZA has them all). Open: orbits longer than 8 yr (hardly any accepted in the injection test; a joint fit with the epoch astrometry would help), the six well-fitted faint companions such as Gaia-ASOI-08011.
  **The 69 strong companions that the test misses** (2026-12-28, `scripts/candidate_companions.py` -> `companions.ecsv`, `companion_numbers.json`; second version after two reviews by Astra): 55 are consistent with one orbit for images and epoch astrometry, ~59 after correction with the controls. In the paper (share ~59 %).
  Criterion: gain of an additional inner orbit < 50 (37 of 40 known pairs, 14 of 207 simulated triples). Do not judge by the comparison with a separate orbit (`excess`): it misses up to half of the triples. Periods and masses of the single stars are not for publication. A triple each: 6034241519750043136 (0.40 yr), 5007011889437256192, 6442237608681598080;
  also a second orbit: 2962794236080240128, 3174163458049501056 (1.0 yr).
  **Centroid of partly resolved pairs**: the DR4 epoch positions show only 48 +- 8 % of the shift beyond the centre of light that a single-star fit predicts (40 red candidates), 27 +- 2 % for 130 pairs with G < 13 (`nss_beta_eff.py --measure`, used there as `PART`).
  `candidate_orbits.masses` still assumes 100 %: the mass ratios would change by 0.06 of their error, the total masses not at all. Reviewed by Astra 2026-12-28. thanks to the reader who asked about the faint white dwarf (ask first), ADS entry of Shahaf2026bh.
- **Other project**: `~/gaia/novae/newlsf.md` says how to rerun the nova shells with v2.
- **Comparison with the DPAC residual images** (`scripts/dpac_residuals.py`, `data/dpac_check/`): use it to judge every new LSF. Our excess at 150-400 mas (0.6 against 0.14) is largely core
  error (|AL| < 150 mas) spread across scan into that ring, not only the LSF wings. With v2: 1.0 in the core (DPAC 1.1), 0.39 at 150-400 (DPAC 0.13), of which the samples beyond 150 mas along scan leave
  0.20. The mean wing profile is right (0.002 %); what remains is the AC position, monthly drifts per FoV, and a halo that differs between stars (not with G; background light?), which no LSF can describe.
- **DPAC PSF from their residual images**: feasible (inverse-variance drizzle, checked on FLUX_ERROR_MAP), but gives only a mean over CCDs and gates; no use for our LSF.

## Ideas for v2 (review of 2026-12-22)
No major error found. In order of value for effort; the first three need no refits.
- **Position errors** (2026-12-29): new term in `ingest.position_error`, calibrated by `position_errors.py` on SOAR (v2 fits of the 562 stars in `data/early_v2`, made on the laptop with the code of the full run), ORB6 and DR4 pairs. After the full run repeat it with `paths.FITS`
  (the wide refits change some). Weak point: 13 pairs at f < 0.1 below 100 mas. The error of f follows from the same term (`flux_error`): median relative error of the v1 pairs 0.055 -> 0.125. Those of the motion are still 4.1 x formal.
- **DR4 magnitudes of pairs below 250 mas** (2026-12-29, `scripts/resolved_light.py`, App. app:dr4pairs; **handover with next steps: `docs/gaia_magn.md`**): the brighter star often contains the light of both, in all transits or some; 20 of 71 pairs affected. Our f is right (0.02 mag rms against the total light). Not on ESA's known-issues page (2026-12-29); Dsilva+2026 treat blended transits
  in the astrometry only, the photometry papers were not searched. Answered the same day (in the handover): known to DPAC, reaches 0.4", clean magnitude in `all_source_astrometry.raw_g_mean_mag`. The paper now uses it (`scripts/blended_g.py`). No report to the helpdesk. Compare with Evans+2026 when it is out (expected 2027). SOAR is no help for f: noise of 0.1-0.4 mag and redder bands.
- **Flux ratios against SOAR dm** (in the tables, never compared): robust scatter ~0.15 mag for equal pairs, ~0.35 mag at dm = 2-3. Tests f at 40-150 mas.
- **Two kinds of nulls compared on the v1 fits (2026-12-27)**, `scripts/null_compare.py`; `qvalue.py --low-ruwe CONTROL` pools them, the default stays NSS only.
  48 267 low-RUWE control stars (BP-RP < 2.6). Nulls accepted as pairs (40-250 mas) by the present map, out of fold: G > 11 NSS 113 of 29 839, low RUWE 4 of 40 577
  (0 of 3943 above the A_h cut, ~12 expected at the NSS rate for the same A_h); G < 11 NSS 26 of 3203, low RUWE 13 of 7690, all 13 at G < 5.6.
  - **Most of the passing NSS nulls are real third stars** (`scripts/null_refit.py`, `selections/null_refit.ecsv`; v2 on the whole mission and on each half). Companion stays in place (20 mas,
    f within 2x, half the gain; v1-v2 and first-second half): G > 11, 40-250 mas: 68 of 113 NSS nulls, 84 of 117 matched detected pairs, 3 of 52 low-RUWE stars, so 82 % real (95 %: 66-100).
    G < 11: 23 of 26, like the pairs (20 of 23). The contamination of the pairs at G > 11 is then ~0.13 % (< 0.25) instead of 0.72 %. Not so below 40 mas at G < 11: 1 of 7 stays, false with v1, gone with v2.
  - **The pairs gained by pooling are mostly real too** (`scripts/gained_refit.py`, `selections/gained_refit.ecsv`; 15 500 gained pairs at 40-250 mas on v1, after taking the NSS nulls that stay out of
    the null sample). Companion stays: 106 of 200 gained pairs, 4 of 150 nearest low-RUWE stars, 40 of 83 injected companions that v1 turns into gained pairs. So as often as real ones: share 1.1
    (95 %: > 0.86, also after matching the gain); at f > 0.03 0.79 (0.57-1.13), few injections. Without the injections: at least 52 % real. Half of them have positions or f that do not reproduce: needs a warning.
  - **q map of v2 (2026-12-27, built in)**: from 60 mas outwards the NSS nulls without a confirmed companion (`null_companions.py`, both halves of the mission) and the low-RUWE nulls; closer
    in the NSS nulls alone, as in v1. Pooling fails there: at G < 11 below 40 mas 27 instead of 7 of 3183 NSS nulls pass, mostly at high A_h; at 40-60 mas only 68 % (46-101) of the gained pairs are real.
    On the v1 fits: +11 700 pairs, all with the warning `weak`. The contamination does *not* fall, as this note said before: 2.2 and 1.8 % came from different nulls (found by Astra). On the same nulls, without the 98
    confirmed third stars, it is 1.1 % for the NSS map alone and 1.7 % for the pooled one (A_h-weighted, `q_validate.py` now compares the rules this way). The latter was an upper limit: 107 nulls that only the
    pooled map admits had not been tested for a companion; 59 of them have one (`null_refit.py --pooled`). Without these 157 in all: pooled map 1.4 %, 13 900 more detections than the NSS map alone. In the main range (40-250 mas), weighted per
    library: 0.9 % against 0.4 %. `null_companions.py` now tests the nulls that pass either rule.
  - 28 % of the matched detected pairs do not stay either (36 % at f < 0.1), mostly by position: see the position errors at f < 0.1 above.
  - **G < 5.6 is not judged (built in, `qvalue.G_MIN`, flag `too_bright`)**: all 16 low-RUWE stars there look like a pair, also with v2 (23-49 mas, gain 2-25), and there is no NSS null. Refit of the v1
    detections with v2 (`data/null_refit/bright_targets`): 11 of 64 companions stay at G < 5.6, 41 of 58 at G = 5.6-6. The published v1 catalogue has 59 such pairs: mention it on the website and in the
    README of `main`?
  - New fits are needed only at A_h > 1.5 x the cut: 75 % of the targets, but only 837 low-RUWE control stars. About 80 000 exist in the sky, 10 000 would do.
- **Fit everything at G < 13** (7.3 M stars): no target selection left to correct for. Scaled from the control run ~15 000 worker-hours, about a week with
  the 100 workers we had on boom. The download is the bottleneck: ~25 TB, two months at our 5 MB/s, so ask DZA first or run next to the data; ~8 TB to keep the
  windows. Needs the compiled fitter and all items of the next section first. A 10 % random sample (2.5 TB, 6 days, ~1500 worker-hours) may be enough
  for most statistics. The false-alarm rate then matters more: most stars are single.
- Injections down to f = 0.01: 11 072 detections are fainter than anything injected.
- OpenOrbit (El-Badry+2026, arXiv:2612.30798, Zotero APVDGEC3; photocentre orbits, same Gaia data): seeds for short periods and a second set of orbits with
  covariances for the orbit test and masses. No help with position errors or f, and its nulls are filtered too. Overlap with our targets not checked.
- Their scan-angle test (odd harmonics 3-9 in the centroids) on our detections: would check reality and direction of faint companions with data our fit ignores.
- The tangential acceleration of the quadratic fits scatters by 3x its error, so nominal 5 sigma is weaker than it sounds (partly real orbits).

## Method, to do before the v2 full run
- Full run on neon: `scripts/neon.py` (setup, check, bench, start, pack; systemd part untested, there is no Linux here). On neon (2026-12-28, 24 workers, one Python per star) 14.9 worker-seconds per star, 3.1 days for the default fits; native and NumPy give the same chi2.
  Reused processes (`fit_worker.py`) take 28 % less time on the laptop, with identical results.
- Catalogue fits now use `joint_fit.py --g G` (from the target or control list), reject flagged gates and predicted saturation before estimating charge and keep only 18×12 windows. Use fresh fit roots (`clean2d-1` in the LSF marker). The > 5 % rule now excludes only stars with < 100 good windows or a DR4 neighbour < 2" (88 % of them come back; `window_eval.py`, 2026-12-28: false alarms 3.8 +- 1.2 % against 3.3 % for other stars, injections alike). Not shown: that the cuts improve positions (SOAR: no change). The bright validation has these cuts since 2026-12-29 (`paper_v2.py gvrc --clean`; `lsf_v2_eval.final` takes the older fits for stars without affected windows, which are the same).
- Short periods: a search seeded on the images (grid in P, e, phase). BAG 7 (P = 2.8 yr) shows that the signal is there: chi2 3844 on the ORB6 track against 63 209
  for our best fit.
- The fits store the best distinct alternative (`alt_*`). Not worth a warning of its own (638 detected injections, 2026-12-28): it finds wrong solutions no better than the gain (AUC 0.83 against 0.89; 0.80 and 0.78 at fitted f < 0.1), and the alternative is right in 5 of 58 wrong cases. So competing minima do not obviously explain the position errors at f < 0.1 against SOAR either.
- **Failures of the v2 full run** (`.failed` markers; first 16 seen on 2026-12-29). Expected: ~130 stars without any clean window, nearly all G < 4.9 (`no usable 2-D windows`). Those with G < 5.6 are `suspect` (too_bright), as in v1, but have no fit: the site needs a text for them. A bug since v1: 2944434075525436544 ("Residuals are not finite"), one window without signal (AF9 of a transit whose flux fades out from AF7), so `lsf.peak` is NaN. Drop windows
  without a finite peak in `lsf.read_windows`, but only after the wide refits (fitter file); then refit the stars with this error on the laptop. v1 also had 4 singular matrices.
- Why fits run away (rho > 600 mas, f -> 0), and a criterion from orbital physics instead of fixed cuts. Plausibility flag for accelerations.
- A detection statistic that does not dilute a signal seen in only part of the scans. Is 40 mas enough as a floor for the bright library?
- More template stars over many fields, matched in G and colour; more ORB6 pairs with recent speckle below 70 mas and at larger contrast.

## Science for a follow-up (or for others)
- **Double white dwarfs within 100 pc** (2026-12-28; not for this paper). Free pair search at 40-250 mas with `fit_1d.py`; the nearest pairs would show orbital motion and give total masses. A cut in the colour-magnitude diagram
  (parallax > 10 mas, parallax/error > 20, M_G > 10 + 2.6 (BP-RP), M_G > 9) gives 39 900 stars with G > 13, 21 900 of them at G = 13-19.5. It is rough and lets other stars in (6200 within 40 pc are too many): use a proper white-dwarf
  catalogue or probability.
  - First: blue templates for the 1-D LSF, as `faint_red.py` did for M dwarfs. Only 24 of 5361 template stars have BP-RP < 0.5, but 4400 of the sample have BP-RP < 0.4. Single hot white dwarfs would serve as templates and nulls.
  - Cost: ~60 GB from the DZA mirror (6-8 h at 5 MB/s with three processes), about as long for the fits. Quick look: only the stars within 40 pc.
  - Among the planet candidates the photometric cut alone selects 13 WD candidates. For two components of 0.65 M_sun each, six have a predicted maximum projected separation above 16 mas. Two likely pairs in the paper are
    2055988582479610240 (Gaia-ASOI-02560) and 2707796667595813248 (Gaia-ASOI-03036). For the latter the image orbit spans only part of a cycle and disagrees with DR4. Check the period with a longer baseline.
    Revisit the hot stars 6471102606408911360, 643183348419998336, 2098419251579450880 and 5911567667393548288 with the blue LSF. All four favour the grid floor f = 0.2. The first three pass the cuts.
- Epoch radial velocities for all detections with G_RVS < 14: line-of-sight acceleration and total masses. 1246037121434919552: double-lined fit of its spectra.
  (Accelerations, period profiles and velocities of the five pilot pairs were Appendix B of the paper until 2026-12-31, see it in 32537e7.)
- Per-window forward model of the blend centroid (the astrometric fits of the pilot pairs stay at chi2/dof 60-200); Hipparcos-Gaia astrometry for HIP 69214.
- Seasonal relative positions with covariances for orbit computers. Scan-angle signal of the epoch photometry per pair.
- Windows without across-scan resolution (G = 13-16).
- **Which component varies?** Flux ratio per transit folded on a known period (`scripts/variable_component.py`, done 2026-12-23 for 2241904934885637760 after
  a reader's question): f goes from 0.26 to 0.16 at minimum light, so the fainter star is the variable (probably a contact binary, by luminosity), and the implied blend depth (0.097 mag) matches
  Gaia's (0.101, 0.096). To do: run it on all pairs in `vari_eclipsing_binary` and other short-period `vari_*` tables; gives triples with a located inner binary
  and undiluted depths. Needs rho well above 60 mas.
  Trial on 679 similar pairs (`scripts/variable_scan.py`; sample, results and analysis in `data/variable_component/check/`): robust per-transit scatter of f
  is 0.011 (median), < 0.019 for all 84 that Gaia calls not or only possibly variable; 24 of 679 exceed 0.020, some of them very blue or red (LSF colour?).
  Of the 5 in `vari_eclipsing_binary` the fainter star eclipses in 1, the brighter in 4 (`scripts/variable_eclipses.py`; figure and table were in the paper until 2026-12-31, now only a paragraph in Sect. sec:use). A blind period search in f alone finds half the Gaia period for 2 of the 5, and periods for 4 other
  stars (1883499569122163968, 523873005237523584, 3328542307996938496; 6758310604248736384 marginal). Use the MAD of f, not chi2 or rms (single bad transits).
  Prior work: none found for flux ratios per transit; closest are Sivkova+2026 and Decin+2026 (A&A 716, A143, A144), photocentre shifts of variable binaries.
- Same star: its DR4 SB1 orbit (P = 377 d, K = 12.6 km/s) may be a scan-angle artefact of the blend (untested). If so, SB1 orbits of our pairs need a check.
