# Extending the method to G > 13

27 December 2026. Counts from `scripts/faint_counts.py`: 0.1 % random sample of `all_source_astrometry` (2.8 million rows), written to `data/faint_counts/`.

## How many stars pass the paper's selection

With the same cuts (RUWE > 1.4, multi-peak <= 2 %, harmonic amplitude above the 90th percentile of low-RUWE stars at the same G and ecliptic latitude), about
**5.2 million stars at G = 13-18** qualify, or **9.7 million at G = 13-20**. The paper's list has 354 000. The amplitude reference is rebuilt from the sample in 1-mag bins.

| G | All stars [thousands] | RUWE > 1.4, multi-peak <= 2 % [thousands] | Selected [thousands] | Share |
|---|---|---|---|---|
| 10-11 | 739 | 122 | 31 ± 6 | 4.2 % |
| 11-12 | 1 857 | 267 | 92 ± 10 | 4.9 % |
| 12-13 | 4 219 | 624 | 218 ± 15 | 5.2 % |
| 13-14 | 9 326 | 975 | 416 ± 20 | 4.5 % |
| 14-15 | 19 754 | 1 277 | 629 ± 25 | 3.2 % |
| 15-16 | 40 155 | 1 400 | 980 ± 31 | 2.4 % |
| 16-17 | 78 282 | 1 638 | 1 421 ± 38 | 1.8 % |
| 17-18 | 145 570 | 1 875 | 1 730 ± 42 | 1.2 % |
| 18-19 | 268 106 | 2 170 | 1 965 ± 44 | 0.7 % |
| 19-20 | 491 508 | 3 364 | 2 597 ± 51 | 0.5 % |
| 20-21 | 776 776 | 12 017 | 7 918 ± 89 | 1.0 % |

Errors are the counting noise of the sample. Check against the real target list: 218 240 at G = 12-13, 84 579 at 11-12, 27 821 at 10-11.

## The cuts do not carry over

- **RUWE loses sensitivity.** Astrometric errors grow with magnitude, so a given pair raises RUWE less. The falling share is probably partly that.
- **The amplitude cut does little.** At G = 17-18 it keeps 92 % of the high-RUWE stars, against 35 % at 12-13. High RUWE there may often mean blends or crowding (not tested).
- **It misses a real pair.** One faint test star (G about 18), a clear pair of nearly equal brightness, has an amplitude well below the cut.
- The jump at G > 20 is probably mostly bad astrometry.

## Does the fit work there?

On that test star it does, with a separate fitter for the 1-D, 12-sample windows and an LSF from 172 neighbours in the same patch of sky.
The pair improves chi2 by 70 000; the worst of 14 field stars gains 45. But this is an easy case, and one star says nothing about completeness. Open:

- Unequal and close pairs: for small separations the signal falls roughly as f^2 and separation^4.
- False alarms: many more null stars, binned in G.
- Neighbours offset across scan are invisible in 1-D windows.
- LSF: local templates everywhere, or new libraries for G = 13-16 (18 samples) and G > 16 (12 samples).

## Cost

Download is the bottleneck. At 2.7 MB per star, G = 13-18 is about 14 TB (a month at 5 MB/s), G = 13-20 about 26 TB (two months).

## Plan: selected samples, not a survey

Decided 27 December 2026. A faint sample is best chosen by what a star is, not by RUWE or amplitude: near-equal pairs hardly move the photocentre. Nearby stars are the best targets,
because at 20-50 pc our range of 40-250 mas is a few au, with periods of years.

| Sample, G = 13-20 | Stars | Images |
|---|---|---|
| Exoplanet and low-mass companion candidates (`gaia_exoplanet_candidates`) | 3 638 | ~10 GB |
| White dwarfs within 100 pc (rough colour cut) | ~29 000 | ~80 GB |

1. LSF for 1-D windows (below).
2. Injections into real single stars at G = 14, 16, 18 and 19.5, over a grid of f and separation, and about 100 nulls per magnitude bin.
3. The exoplanet candidates: a luminous pair can pass for a planet or a brown dwarf. Then the white dwarfs.

Ultracool dwarfs are left out: others work on them.

**The state of 28 December 2026 is in the paper** (LSF, validation, planet candidates). What follows is the history: the numbers for red stars, the fitter and the injections below were superseded the same day, by colour terms for each CCD,
a final fit on the windows, and continuous injections.

## LSF for 1-D windows (27 December 2026)

`scripts/faint_fields.py` (12 template fields, 1.1 GB), `scripts/lsf_1d.py` (correction and reader `LSF1D`), output in `data/faint/`. Ungated windows at G = 13-19.5 only.

**v2 carries over; it needs a correction, not a replacement.** On 1-D windows its core is slightly too broad, by 0.05-0.1 % of the flux at every magnitude. We fit corrections to 1.5 million windows of
4886 single stars and test them on stars left out. Residual of a star's mean profile that repeats between two halves of its transits, median [1e-3 of the flux], and chi2/dof of single windows:

| | G 13-14 | 14-15 | 15-16 | 16-17 | 17-18 | 18-19.6 | BP-RP 1.7-2.5 | > 2.5 | chi2/dof, G 13-14 |
|---|---|---|---|---|---|---|---|---|---|
| v2 | 0.42 | 0.78 | 0.97 | 0.81 | 0.88 | 0.86 | 0.61 | 0.64 | 0.74 |
| + magnitude, per window size | 0.05 | 0.14 | 0.12 | 0.14 | 0.19 | 0.18 | 0.42 | 0.56 | 0.72 |
| + constant per CCD | 0.14 | 0.10 | 0.10 | 0.12 | 0.17 | 0.16 | 0.36 | 0.53 | 0.60 |
| **+ time steps per FoV (adopted)** | 0.13 | 0.09 | 0.09 | 0.10 | 0.15 | 0.14 | 0.33 | 0.52 | 0.59 |
| + charge-transfer term (time x faintness) | 0.16 | 0.11 | 0.10 | 0.10 | 0.15 | 0.14 | 0.34 | 0.51 | 0.59 |

What the lessons of v2 mean here:

- The charge term fades (Q < 0.5, all windows ungated). Charge-transfer losses do not replace it: no gain, not adopted.
- Red nodes last, with the rest fixed. Red stars remain 3-4 times worse than the others and need more templates beyond BP-RP = 2.5 (301 here).
- The background must be free in every window. Position, flux and background then hide in the corrections and must be constrained to zero *inside* the fit: left free, a hidden shift narrowed the
  profiles; removed afterwards, it spoiled them.
- Noise: A = 0.007, B = 0.0015 in the usual formula. The values of v2 (0.023, 0.0086) would swamp the photon noise.

**What is left differs between fields**: -6 to +7 mas^2 of extra variance, the width of an equal pair about 7 mas apart (13 mas at f = 0.1). Well below 40 mas, but it sets the floor for faint companions. All
template fields lie at |b| > 25 deg; nothing is tested in crowded fields.

**Independent test** on the test star and 72 neighbours, a field not used for the LSF. The pair fit is better than with the LSF made from its own neighbours (chi2 5398 against 5761, about 5100 dof), with the same orbit within
the errors. The single stars fit better too (median chi2/dof 1.25 against 1.27), but gain more from a false pair (median 0.07 per window against 0.04, 90 % below 0.27), because this field is among the broad ones. The thresholds must therefore come
from nulls in many fields.

The LSF is part of v2: `lsf/v2/gaia_dr4_empirical_lsf_v2_1d.fits`, for the same reader (`lsf_v2_release.py`, with `g` and `samples` as extra arguments). It equals the fit to 1e-8. Before the last refinement, v2 and
the corrections were normalised in a different order; the independent test above was made with that version (differences below 2e-4 for normal colours).

## Fitter, false alarms and completeness (27 December 2026)

`scripts/fit_1d.py` fits static, linear, quadratic and Keplerian motion to one star in 2 s (6 s with the orbit). On the test star it finds the known orbit without a starting value.

`scripts/faint_inject.py`: 865 single stars of the 12 fields that the LSF had not used, and 1920 companions injected into them (480 per magnitude, 24 per cell). Same criteria as in the paper: position within 30 % of rho,
f within a factor 1.65, threshold at 3 % of the nulls. Detected and right [%]:

| f = 0.1 | rho = 40 | 60 | 90 | 130 | 200 mas |
|---|---|---|---|---|---|
| G = 14 | 100 | 96 | 100 | 100 | 100 |
| G = 16 | 75 | 96 | 100 | 100 | 100 |
| G = 18 | 46 | 83 | 100 | 100 | 100 |
| G = 19-19.5 | 21 | 83 | 88 | 100 | 100 |

From f = 0.25 the recovery is at least 96 % everywhere, except at 40 mas for G = 19-19.5 (75 % at f = 0.25, 92-96 % above). G is that of the primary.

- **This is the best case**: uncrowded fields, normal colours (BP-RP < 1.7), motion below 10 mas/yr, and a companion of the same colour. It cannot be compared directly with the 78 % of the paper, whose grid goes to 25 mas and f = 0.03.
- **The thresholds are uncertain.** With 145-240 nulls per magnitude, 3 % are only 4-7 stars, and some of those are probably real pairs. Above a gain of 1 per window the nulls hold mostly faint companions (f < 0.1), the least certain class.
- **Errors**: median position error 0.5 mas at G = 14, about 1 mas at G = 19. That is 3 times the formal error at G = 14-16, 2 times at G = 18 and 1.5 times at G = 19 (checked on a quarter of the sample).

Next: the exoplanet candidates (step 3), with nulls of the same magnitude from the same fits.
