# Handoff 2026-12-14 (laptop -> boom): paper restructure and Results figures

Continue on boom: everything that remains needs the full run (refits, images, finalize).

## Standing rules (from the 2026-12-09 full-run handoff, still valid; its run instructions are in git history)
- Always run Python via `uv`; commit finished work with short messages, never push or tag; give honest negative results.
- Freeze the method while fits run (the wide refit is running now): every fit subprocess re-reads scripts/joint_fit.py,
  scripts/lsf.py and the *_lsf.pkl caches, so editing them mid-run mixes two methods. Merge `laptop` only if it leaves
  those files untouched (it does) or after the refit.
- Odd fits: diagnose and report, no corrections or model terms on the fly; quantify the gain on validation sets first.
- Never commit data/.

## State
- Laptop main = boom main 48f633a (q-value rule) + 4 commits, pushed to boom `laptop`:
  citation check (24041e0, 8432d8a), results_figs/results_gallery (40aef65), paper restructure (e1694f3),
  finalize hook (c7e37b1). On boom: `git merge --ff-only laptop` once the wide refit no longer needs a frozen tree
  (joint_fit.py, lsf.py, full_run.py are unchanged; pair_residuals.py was refactored, output byte-identical).
- Paper structure now: Data gets "Targets, control sample and in-sample nulls" (A_h selection, fig/tab hamp, control,
  in-sample nulls, run logistics + tab:fullrun); Method gets "Detection and classification" (where false pairs fall,
  q-value rule Eq. qvalue, q < 0.03, near floor, suspect/warnings, classes tree); Validation keeps "False alarms"
  (out-of-fold FDR, tab:thr, tab:qinj, false alarms on targets, red/LPV) and gets "Completeness of the target
  selection" (control); Results: The catalogue / Physical consistency / Separations and flux ratios / Pairs with NSS
  solutions / Mass ratios and dynamical masses from photocentre orbits (moved from calib_nss) / Case studies: the
  pilot pairs (with photocentre and RV as subsubsections); Discussion "The full run" -> "Caveats and outlook".
- The new Results subsections are `\todo` skeletons with preliminary numbers from the 12:16 build (before the wide refit).

## Scripts
- `scripts/results_figs.py [--cat] [--ctl]` (local files, ~10 s; now in finalize after paper_figs): paper/figs/
  rho_f, sky, det_frac, consistency, separations, cmd, triples .pdf, tab_nss_types.tex, and
  data/catalogue/results_numbers.json (all quoted numbers). Needs data/wds/wdsnewerweb*.txt (copy from laptop if missing
  on boom; skipped otherwise) and data/xmatch/resolved_pair.parquet. Detection = `detected`/`cls` columns only.
- `scripts/results_gallery.py` (boom only: images + fits): residual maps single vs pair for 6 typical detections
  (rho ~55/95/160, faint/bright f), rebinned to 5 deg scan angle x 20 mas; writes paper/figs/gallery.pdf + .txt (ids).

## Next
1. After the wide refit (56k faint, fits_wide): merge laptop, ingest/finalize --control, check results_numbers.json.
2. Run results_gallery.py; look at all new figures.
3. Write the Results text from results_numbers.json, replacing the `\todo` skeletons; figures + captions in the tex.
4. Add a cross-match with `nss_acceleration_astro` to fetch_inputs.py (the natural partner for our separations).
5. Update fig:flow (todo in its caption).

## Findings to state plainly in the paper (12:16 build)
- Detections 191,245 (54 %); > 99 % new (1477 match a WDS pair < 0.3" within 5").
- Linear relative motion of faint companions is not physical: 12.5 % of pairs exceed the 3 Msun escape speed at the
  projected separation by > 2 sigma; 26 % at f < 0.1, 2 % at f > 0.6, 1.6 % at plx > 5 mas. Say so, or do not
  publish mu_rel for f < 0.1.
- Accelerations: for > 5 sigma, 60 % within 30 deg of -rho (17 % by chance), 20 % beyond 90 deg; median minimum mass
  2.4 Msun (24 Msun over all quad pairs).
- f validated photometrically: K dwarfs (plx/err > 20) rise above the MS from -0.19 (f < 0.05) to -0.66 mag (f > 0.8),
  difference -0.47 vs -0.66 predicted; undetected targets at -0.30 (zero point off). Fails over a broad colour range
  (evolved stars), so keep the K-dwarf box.
- PA anisotropy at |beta| < 45 deg (excess near ecliptic E-W, max/min 1.2-1.36), flat above: scanning-law imprint.
- Detected fraction: 7 % -> 91 % with A_h/cut; 39 % above 130 transits (stripes on the sky map).
- Twins among targets: 0.6 % at RUWE 1.4-2 vs 24 % in the control. Cause is the multi-peak cut, not A_h: only 7 % of
  control twins at RUWE 1.4-4, rho >= 60 have ipd_frac_multi_peak <= 2 (37 % of other pairs).
- NSS types: SB1 51 %, SB2 59 %, eclipsing 55 % detected (triples), OrbitalAlternative 17 %, Orbital 0.9 %
  (nulls), OrbitalPoorlyConstrained 0/3900 (dchi2 ~ 0, low A_h: real). 9362 detected pairs have a DR4 resolved
  companion (median separation ratio 31); targets with one are detected less often (35 %).
