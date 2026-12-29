# Frozen samples

The exact source lists behind the numbers in `paper/gaia_pairs.tex`. Copies of files in `data/` (which is not
versioned); the scripts read them from `data/`. Some of the early samples were selected interactively. For those,
this file records the criteria and every manual choice, so that the selection can be checked but not
regenerated blind.

| file | what | how |
|---|---|---|
| `soar.ecsv` | SOAR speckle positions for 535 fitted targets | `scripts/soar.py` matches VizieR J/AJ/155/235/table3 and J/AJ/158/48/table2 using I/311/hip2 where available. One companion per target at 40–250 mas, chosen without the fitted relative position. |
| `soar_close.ecsv` | SOAR speckle positions below 40 mas for 28 fitted targets | as `soar.ecsv`, with the companion closest to J2017.5 below 40 mas (near-floor test) |
| `a1223_templates.ecsv`, `a2700_templates.ecsv` | 29 + 25 bright LSF templates (`templates_all`) | TAP, `gaia_source`, within 1.5° of A 1223 (326.26, +12.17) and A 2700 (357.94, −6.60); 7.5 < G < 11; RUWE < 1.15; `ipd_frac_multi_peak` = 0; `phot_variable_flag` = NON_VARIABLE; colour similar to the pair in the field. Interactive query; the exact colour window was not recorded. |
| `inject_hosts.ecsv` | 6 bright injection hosts | chosen by hand from the bright templates to span G 7.7–10.9 and BP−RP 0.58–1.27 (`templates_loo6` = library without them) |
| `pilot_candidates.ecsv` | 60 pilot candidates | TAP, `gaia_source` + `all_source_flags`, `random_index` < 2×10⁸ (10 % of the sky): ϖ > 10 mas, 8 < G < 10.5, RUWE > 3, `non_single_star` = 0, `ipd_frac_multi_peak` ≤ 2; WDS cross-match (`data/wds/`) by position |
| `pilot_targets.ecsv` | 26 pilot targets | `new`: the 12 candidates without a WDS match with the lowest `random_index` (reproducible). `wds_close`: 8 of the 10 candidates matched to a WDS entry within 0.2″; BAG 49Aa,Ab and OCC 582 were left out by hand. `null`: 6 stars with RUWE ≈ 1 and similar G and ϖ, chosen by hand (not from the candidate list). |
| `nss_nulls.ecsv` | 24 bright NSS-orbit nulls | `nss_two_body_orbit` (Orbital, AstroSpectroSB1), single-star RUWE > 3 from `all_source_astrometry`, 8 < G < 10.5, 5 < ϖ < 25 mas, expected relative separation (M_tot = 1.5 M☉) below 12 mas; 24 drawn from the matches |
| `calib_targets.ecsv`, `calib_names.ecsv` | 14 ORB6 calibration pairs | ORB6 grade ≤ 3, ρ(2017.5) = 50–200 mas, V₁ < 11.5, Δm < 2.5, P > 10 yr, measurements after 2018: 133 candidates; 16 chosen by hand to spread over separation, preferring grade ≤ 2 and P > 25 yr; 15 have a DR4 counterpart, RST 4499BC dropped (counterpart is probably the bright A component) |
| `hamp_check.ecsv` | pilot targets and NSS nulls with RUWE, A_h, pseudocolour from `all_source_astrometry`, ecliptic latitude | TAP by source_id |
| `faint_templates.ecsv`, `faint_hosts.ecsv`, `faint_nulls.ecsv`, `faint_orb6*.ecsv` | G = 11–13 validation | `scripts/faint_sets.py` (random seed 7); HDS 940BC removed afterwards (matched the A component) |
| `sample_g13_1e-3*.ecsv` | 0.1 % random sample of G < 13 | `scripts/sample_counts.py` (+ `.astro` and `.pc` columns from `all_source_astrometry`) |
| `hamp_ref.ecsv` | single-star A_h percentiles per (abs(ecliptic latitude), G) | `scripts/hamp_ref.py` |
| `det_threshold.ecsv` | dchi2/window detection thresholds per G bin and f regime | `scripts/det_threshold.py` on an ingest.py catalogue with nss_type/nss_rmax: 0.995 quantile of full-run targets with an astrometric NSS orbit and a(1+e) < 10 mas (17k, partial v5 run of 2026-12-12; redo on the final run); f >= 0.1 floored at 1, f < 0.1 unfloored (validated by inject_nss_faint) |
| `inject_nss_hosts.ecsv` | 120 injection hosts, G 11-13, 24 per abs(ecliptic latitude) bin (0/10/20/35/55/90) | `scripts/nss_hosts.py CAT 11 13 24` (seed 12) on the 2026-12-12 test catalogue: in-sample NSS nulls (astrometric orbit, a(1+e) < 10 mas, classed null); images linked from data/fullrun/images |
| `inject_q_bright_hosts.ecsv` | 50 injection hosts, G 9-11, 10 per abs(ecliptic latitude) bin, for the q-value check (data/epoch_image/inject_q_bright) | `scripts/nss_hosts.py data/catalogue/fullrun.parquet 9 11 10` (seed 12) on the 2026-12-14 final catalogue; the faint check (inject_q_faint) reuses `inject_nss_hosts.ecsv` |
| `null_refit.ecsv` | 179 NSS nulls accepted by an out-of-fold q map, 179 matched detected pairs, 179 nearest low-RUWE stars, 31 low-RUWE stars at G < 6 | `scripts/null_refit.py select` on the v1 catalogue; fits in data/null_refit |
| `gained_refit.ecsv` | 200 pairs gained by a pooled null sample, 150 nearest low-RUWE stars, 238 low-RUWE hosts with injected companions | `scripts/gained_refit.py select` (seed 7) on the v1 catalogue and the fits of `null_refit.ecsv`; fits in data/gained_refit |
| `gate_test.ecsv` | 120 detections with 1-5 % saturated or mixed-gate windows | `scripts/saturation.py sample` (seed 5) on the 2026-12-16 catalogue: 40 / 35 / 45 random detections with 1-2 / 2-3 / 3-5 % affected windows; fits in data/gate_test |
| `flagged_v2.ecsv` | 300 nulls with > 5 % saturated or flagged windows and at least 100 good ones (150 NSS, 150 low RUWE), 57 SOAR pairs with any such window | `scripts/null_sample.py flagged` (seed 26) on the v1 catalogue, for `scripts/window_eval.py`; of the nulls first all with > 10 % or G < 11 |
| `candidate_companions.ecsv` | 69 planet candidates with a strong companion that the orbit test misses, 40 random flagged pairs with gain > 5 and P > 1000 d as control | `scripts/candidate_companions.py`; from the tables of `planet_candidates.py` and `candidate_orbits.py` on 2026-12-28 |
| `neon_inputs.sha256` | checksums of the input lists of the v2 full run | `scripts/neon.py manifest` |
| `resolved_calib.ecsv` | 71 DR4 resolved pairs (160-250 mas) for the calibration of Sect. calib_dr4 | `scripts/resolved_calib.py select` (seed 5): nss_resolved_pair in random_index < 2e8 (1099 pairs, brighter component G 7-13, BP-RP <= 3), up to 15 per bin of G (7/11/13) and dG (0/1/2/3/4.5); fits in data/epoch_image/resolved_calib |
| `nss_orbits.ecsv` | 449 targets with a DR4 astrometric orbit of 2-6 yr and an estimated relative semi-major axis of at least 40 mas (Sect. res_masses) | the list fitted for v1, unchanged; fits by `scripts/nss_orbit_run.py` |

The full-run target list (3.54×10⁵ sources) and the 1 % control are regenerated by `scripts/target_list.py`.
