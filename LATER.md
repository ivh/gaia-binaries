# Open points

Done items are removed; see git history (last long version: 8eda1f5).

## State (2026-12-22)
Paper out as arXiv:2612.32202 (astro-ph.SR, cross-list IM, CC BY 4.0); linked from Zenodo, the website, `README.md` and the GitHub description.
Zenodo record: 10.5281/zenodo.25374000 (concept 10.5281/zenodo.25373999), one tar built from c85a558
(`data/release/gaia_dr4_pairs_c85a558.tar`).

## Later
- Submit to A&A (A&A wants line numbers back: drop the two `\nolinenumbers` added in a703dbe).
- arXiv v1 is a703dbe (Box 524, no line numbers); Zenodo v1 is c85a558 (old postal box 516, line numbers). Text and numbers are the same,
  so no new Zenodo version for this alone.
- CDS at acceptance, then replace the `% TODO` in the paper's release section with the reference.
- Ask J. A. Docobo for the 2023.6 measure of HU 1320: not published (circular 213 gives only the date, INT4 closed in 2018).
- Site: re-render all residual maps on neon with `site_plots.py --redo` (both catalogues), after 82204cc.
- Gallery figures: the residual maps now use the fitter's own profiling (82204cc). For detected pairs the change is invisible
  (rms 3 % of the colour scale, at most 10 %), so the arXiv v1 figures can stay; only runaway nulls at rho > 400 mas change visibly.

Never rsync the site with `--delete`: the residual plots and the image mirror (`html/images/`) live only on the web server.

## v2 of catalogue and paper, for the A&A submission (not before late January 2027)
- **LSF, first iteration (2026-12-24)**: `scripts/lsf_red.py` adds a colour-dependent profile for BP-RP > 1.7 (218 control stars, 83 held out) on top of the released
  libraries; files and test in `data/lsf_red/`. Held-out stars redder than 3: mean residual 0.7-1.5 % -> 0.1 % of the flux (G >= 11). With the v1 LSF a red single star
  looks like a pair with f ~ 0.9 whose rho grows with colour (12 mas at 1.7, 49 mas beyond 5). Not yet used by `joint_fit.py`, nor known to `export_lsf.py`.
  To do: injections with companions of another colour, colour changes of Miras, dependence on CCD and gate.
- **LSF, second iteration (2026-12-26)**: `scripts/lsf_v2.py` (build, fits) and `lsf_v2_eval.py`; model and fits in `data/lsf_v2/`. Released libraries and `joint_fit.py` unchanged.
  - Missing parameter: the **charge per window**. The core broadens with it (brighter-fatter?), also for one star seen through different gates. Use median rate of the star x exposure
    of the gate, not the measured window flux, which rises with sharpness. One global Q^2 profile suffices for the pair fits; separate Q, Q^2 terms for ungated and gated windows remove a
    small trend left at G > 12.
  - The core width also **jumps in time** (e.g. 2016.7, 2017.6, 2018.9), which the four year bins miss: 9 common steps, chosen by eye on the same stars.
  - Charge + steps, 170 injections (30-110 mas, f 0.05-0.8) in NSS nulls, at 5 % false alarms: 68 -> 76-77 % detected and right (+-3). False close pairs (f > 0.2, rho > 20) among nulls at
    G 11-11.6: 54 -> 4 %. ORB6 and DR4 resolved pairs do not move significantly.
  - Not worth it for the pair fits: AC position on the CCD (`transit_id & 0xFFF`; real, lowers chi2, no gain in detections), linear time per CCD.
  - **Noise model**: the constant term is ~3x (faint) and 1.6x (bright) too large, so chi2/dof ~ 0.2, and far too large in the wings. Neither refitting A and B (`+n`) nor weights from the
    measured errors (`+w`) detects more; `+w` may even lose faint companions, but removes the +0.4 mas offset in rho of the resolved pairs. Keep the v1 noise model for now.
  - To do: combine with the red extension; merge the two libraries (split at G = 11) now that charge is modelled; more injections for the choices that are within the errors.
- **Comparison with the DPAC residual images** (`scripts/dpac_residuals.py`, `data/dpac_check/`): use it to judge every new LSF. Our excess at 150-400 mas (0.6 against 0.14) is largely core
  error (|AL| < 150 mas) spread across scan into that ring, not only the LSF wings: reword Appendix app:dpac. Charge + steps: 1.70 -> 1.17 in the core (DPAC 1.08), 0.60 -> 0.45 at 150-400.
- **DPAC PSF from their residual images**: feasible (inverse-variance drizzle, checked on FLUX_ERROR_MAP), but gives only a mean over CCDs and gates; no use for our LSF.
- **Catalogue**: refit only what the new LSF changes (targets and control with BP-RP > 1.7, nulls included: 19 102 + 12 323 stars, 7 % of all, so ~100 worker-hours), then a new q map; the red suspects (rho < 60, f > 0.4) may become usable.
  A better LSF for normal stars means refitting everything (~1290 worker-hours), so settle the LSF first. Decided 2026-12-26: no full refit for a while, collect improvements first.

## Ideas for v2 (review of 2026-12-22)
No major error found. In order of value for effort; the first three need no refits.
- **Position errors at f < 0.1 are probably ~2x too small** (72 721 pairs). Against SOAR, with the speckle noise taken from its same-night repeats
  (1.9 mas per axis, not the quoted 0.5-0.7) and matched in dm: 44 % within 1 sigma, needed error 7.5 mas instead of 3.2, but only 31 pairs, mostly
  bright (`poor_fit` and > 20 mas left out). Brighter companions: 62-64 %, a floor of ~2.0 mas fits better than 1.3.
  Calibrate the errors in f and rho on SOAR; until then add a warning.
- **Flux ratios against SOAR dm** (in the tables, never compared): robust scatter ~0.15 mag for equal pairs, ~0.35 mag at dm = 2-3. Tests f at 40-150 mas.
- **Second null sample: low-RUWE stars.** The NSS nulls are truncated in A_h (< 0.5 for P < 1 yr, < 2 otherwise; 47 000 targets lie above 2) and none of the
  3900 OrbitalPoorlyConstrained targets is detected, so the NSS cuts seem to remove the shapes we look for. Control stars with RUWE < 1.2 and no NSS
  solution: 8 of 3040 detected at A_h > 1.2 x cut, all 8 with multi-peak > 2; none of 52 499 has a main-sample pair with f < 0.02. This supports the < 1 %.
- **Larger null sample** (new fits): take RUWE < 1.2, multi-peak <= 2, no NSS and A_h above the cut directly, instead of at random. The 1 % control has ~5400
  such stars before the multi-peak cut, so ~500 000 exist; 50 000 would do. Bin in A_h, G, latitude. Real pairs among them make the rate conservative;
  they do not represent stars whose high RUWE has another cause, so keep the NSS nulls as well.
- **Fit everything at G < 13** (7.3 M stars): no target selection left to correct for. Scaled from the control run ~15 000 worker-hours, about a week with
  100 workers. The download is the bottleneck: ~25 TB, two months at our 5 MB/s, so ask DZA first or run next to the data; ~8 TB to keep the
  windows. Needs the compiled fitter and all items of the next section first. A 10 % random sample (2.5 TB, 6 days, ~1500 worker-hours) may be enough
  for most statistics. The false-alarm rate then matters more: most stars are single.
- Injections down to f = 0.01: 11 072 detections are fainter than anything injected.
- OpenOrbit (El-Badry+2026, arXiv:2612.30798, Zotero APVDGEC3; photocentre orbits, same Gaia data): seeds for short periods and a second set of orbits with
  covariances for the orbit test and masses. No help with position errors or f, and its nulls are filtered too. Overlap with our targets not checked.
- Their scan-angle test (odd harmonics 3-9 in the centroids) on our detections: would check reality and direction of faint companions with data our fit ignores.
- The tangential acceleration of the quadratic fits scatters by 3x its error, so nominal 5 sigma is weaker than it sounds (partly real orbits).

## Method, if there is ever another full refit
- Benchmark the compiled fitter on boom before budgeting a full run. Build with `uv run scripts/fit_native.py`, use `GAIA_FIT_BACKEND=native`
  and check against `GAIA_FIT_BACKEND=numpy` in separate fit directories. Include sources with >200 transits. The local tests cover the laptop only.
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
- **Which component varies?** Flux ratio per transit folded on a known period (`scripts/variable_component.py`, done 2026-12-23 for 2241904934885637760 after
  a reader's question): f goes from 0.26 to 0.16 at minimum light, so the fainter star is the variable (probably a contact binary, by luminosity), and the implied blend depth (0.097 mag) matches
  Gaia's (0.101, 0.096). To do: run it on all pairs in `vari_eclipsing_binary` and other short-period `vari_*` tables; gives triples with a located inner binary
  and undiluted depths. Needs rho well above 60 mas.
  Trial on 679 similar pairs (`scripts/variable_scan.py`; sample, results and analysis in `data/variable_component/check/`): robust per-transit scatter of f
  is 0.011 (median), < 0.019 for all 84 that Gaia calls not or only possibly variable; 24 of 679 exceed 0.020, some of them very blue or red (LSF colour?).
  Of the 5 in `vari_eclipsing_binary` the fainter star eclipses in 1, the brighter in 4 (`scripts/variable_eclipses.py`; paper Sect. sec:variable). A blind period search in f alone finds half the Gaia period for 2 of the 5, and periods for 4 other
  stars (1883499569122163968, 523873005237523584, 3328542307996938496; 6758310604248736384 marginal). Use the MAD of f, not chi2 or rms (single bad transits).
  Prior work: none found for flux ratios per transit; closest are Sivkova+2026 and Decin+2026 (A&A 716, A143, A144), photocentre shifts of variable binaries.
- Same star: its DR4 SB1 orbit (P = 377 d, K = 12.6 km/s) may be a scan-angle artefact of the blend (untested). If so, SB1 orbits of our pairs need a check.
