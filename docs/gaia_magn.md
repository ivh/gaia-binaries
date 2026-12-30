# DR4 magnitudes of pairs closer than 250 mas

Handover, 29 December 2026. Found while checking our flux ratios. The results are in the paper (App. app:dr4pairs). The first sections are the state before the answers below; for G > 13 it is the fainter star that is wrong.

## Finding

For pairs that DR4 resolves at 160-250 mas, `phot_g_mean_mag` of the **brighter** star often contains the light of **both** stars, at least in some of its transits. The companion then counts twice and the magnitude difference comes out too large.
20 of our 71 pairs are affected. The pairs themselves are not in doubt: our positions agree with DR4 to 0.5 mas.

Evidence:

1. **Total light from the images**, without a fit: median flux of the windows, zero point from 150 single stars (scatter 0.012 mag). In 10 pairs DR4's brighter star alone equals the light of the pair within 0.04 mag. In the others it lies between that and the brighter star.
2. **Epoch photometry**: the transits of the brighter star form two groups. 4322139737341949568: about half at 11.23 (the pair), half at 11.63 (the brighter star according to our fit), DR4 mean 11.46. 6795213208072307072 (9.74 / 10.35, mean 10.12) and
   5336361904528503808 (11.44 / 12.16, mean 11.47) look the same. In the last one the mean equals the total although a good third of the transits are clean, so the mean is not a plain average of all transits: how DR4 weights or rejects them is worth a look.
3. **After correction** (total light instead of the brighter star, DR4 for the fainter one) our magnitude differences agree to 0.022 mag rms, at most 0.07, in 66 pairs. With DR4 as published: 0.17 mag for the same pairs, 0.18 for the 67 in the paper's earlier comparison.

In 5 pairs the fainter star contains both as well (`dg_total` undefined or far too small). Four of them are the four pairs that our fits put in the opposite quadrant: DR4 cannot say which star is brighter.

## The affected pairs

G total is the light of both stars from the images. Last column: the DR4 magnitude of the brighter star against it ("= pair" within 0.04 mag). It says nothing about the single transits: 5336361904528503808 equals the pair, yet 31 of its 83 transits are clean.
For 363015519236803840 the companion is too faint for a decision (0.06 mag).

| DR4 source | sep. [mas] | G bright | G faint | G total | dG DR4 | dG corrected | dG our fit | G bright is |
|---|---|---|---|---|---|---|---|---|
| 363015519236803840 | 240 | 7.84 | 11.02 | 7.82 | 3.18 | 3.14 | 3.08 | = pair |
| 5618750850286719872 | 217 | 11.96 | 13.28 | 11.94 | 1.32 | 0.97 | 0.99 | = pair |
| 3518398798992587776 | 224 | 10.19 | 11.08 | 10.17 | 0.88 | 0.28 | 0.28 | = pair |
| 5336361904528503808 | 229 | 11.47 | 12.22 | 11.44 | 0.75 | 0.06 | 0.06 | = pair |
| 3018833663690288128 | 197 | 10.48 | 11.40 | 10.45 | 0.92 | 0.36 | 0.37 | = pair |
| 5406006482883134208 | 169 | 12.15 | 13.28 | 12.12 | 1.13 | 0.70 | 0.68 | = pair |
| 6365189709324804352 | 212 | 11.96 | 13.24 | 11.92 | 1.28 | 0.93 | 0.91 | = pair |
| 5796818854352648192 | 197 | 9.76 | 11.24 | 9.62 | 1.47 | 1.34 | 1.35 | in between |
| 1019500995554721408 | 224 | 10.49 | 11.80 | 10.31 | 1.30 | 1.17 | 1.18 | in between |
| 4295444316596296192 | 237 | 12.94 | 14.19 | 12.74 | 1.26 | 1.12 | 1.09 | in between |
| 5246276580421742976 | 203 | 10.01 | 11.09 | 9.80 | 1.08 | 0.90 | 0.92 | in between |
| 4322139737341949568 | 165 | 11.46 | 12.52 | 11.24 | 1.07 | 0.88 | 0.89 | in between |
| 2051186293640663680 | 234 | 11.55 | 12.83 | 11.33 | 1.28 | 1.19 | 1.18 | in between |
| 6795213208072307072 | 217 | 10.12 | 10.66 | 9.74 | 0.54 | 0.30 | 0.31 | in between |
| 5999242690249215360 | 169 | 12.24 | 12.70 | 11.84 | 0.46 | 0.21 | 0.20 | in between |
| 3059601287110797056 | 192 | 11.72 | 12.28 | 11.70 | 0.56 | – | 0.39 | = pair, faint star too |
| 1833506355976147840 | 219 | 10.78 | 10.78 | 10.76 | 0.00 | – | 0.44 | = pair, faint star too |
| 2479123945807158144 | 211 | 12.63 | 13.22 | 12.59 | 0.60 | – | 0.32 | = pair, faint star too |
| 2717782397839891712 | 224 | 11.39 | 11.73 | 11.35 | 0.34 | – | 1.02 | = pair, faint star too |
| 5370441198718167680 | 197 | 12.03 | 12.03 | 11.98 | 0.00 | – | 0.02 | = pair, faint star too |

## Files

- `scripts/blended_g.py` (raw G of the 71 pairs, sky tiles, shares, epoch photometry at G > 13) -> `data/blended_g` (1.2 GB of columns, can be fetched again). The paper compares with the raw G from there.
- `scripts/resolved_light.py` -> `data/lsf_v2/resolved_light.ecsv` (all 71 pairs), run time below a minute. The sample: `selections/resolved_calib.ecsv`, images in `data/epoch_image/resolved_calib/images`.
- Epoch photometry of the three pairs above: `data/epoch_photometry/ep_<source_id>.csv` (DataLink, columns `transit_id`, `g_obs_time`, `g_mag`, ...).
- Zero point: G = 18.12 - 2.5 log10(electrons per TDI line of the whole window), offset -7.528 with the units of `resolved_light.py`, and +0.017 for light outside the windows of the DR4 photometry.

## Answers (29 December 2026, second session)

**Known to DPAC.** Fabricius+2026 (arXiv:2612.02792, Sect. 6.2, Fig. 27) and Babusiaux+2026 (arXiv:2612.03650, Sect. 3.3): PhotPipe does not remove the blended transits. Neither gives the size of the effect over the catalogue. Not on the known-issues page.
The photometry paper (Evans+2026) is not out yet. The magnitudes of `gaia_source_environment` are no way out: Harrison+2026 (arXiv:2612.03779, Sect. 2.4) call them not reliable for close components.

**There is a clean magnitude in DR4**: `all_source_astrometry.raw_g_mean_mag` leaves out the transits flagged as blended (the column of the same name in `all_source_photometry` was empty for our 142 stars). Against our total light: 0.019 mag rms, offset +0.013, 66 pairs. Its magnitude differences
agree with our fits to 0.008 mag rms (max 0.03) in all 71 pairs, the five undecided ones included. In four of those five it reverses which star is brighter. For G > 13: in 36 pairs the raw fluxes add up to the blended level of the epoch photometry (median +0.04, rms 0.06 mag);
the raw magnitude of the fainter star itself may be 0.1-0.2 mag too bright there.

**Mechanism.** Transits below ~95 mas along scan are always blended, above ~170 mas never (three pairs). A blended transit is filed under one of the two stars.
G < 13: mostly under the brighter one. If blended transits are the majority, the 5-sigma clipping rejects the clean ones (5336361904528503808: 272 of the 279 CCD observations of its clean transits rejected, the rest mostly prefiltered).
G > 13: the *fainter* star is hit. DR4 leaves out 48 % of its clean CCD observations before averaging but 2 % of the blended ones (36 pairs; 61 and 3 % in a first draw of 36).

**Flags do not help**: `unreliable_g` false and `blended` = 0 for all 142 stars; `unreliable_g_photometry` true for 10 (fewer than 10 observations).

**Size**, from 24 random sky tiles of the DZA mirror (25.9 M rows of `gaia_source`). Pairs of `nss_resolved_pair` with a raw dG < 2, share with the brighter star > 0.1 mag or the fainter one > 0.3 mag too bright:

| sep. [mas] | G < 13 | 13-17 | 17-19 |
|---|---|---|---|
| 160-200 | 57 +- 11 % | 82 +- 3 % | 66 +- 3 % |
| 200-250 | 28 +- 4 % | 75 +- 2 % | 69 +- 2 % |
| 250-300 | 16 +- 5 % | 56 +- 1 % | 55 +- 2 % |
| 300-400 | 6 +- 2 % | 33 +- 1 % | 31 +- 1 % |
| 400-500 | 3 +- 1 % | 9 +- 1 % | 9 +- 1 % |
| 500-1000 | 1 +- 1 % | 2 +- 1 % | 2 +- 1 % |

All of `gaia_source`, published G brighter than raw G, minus the rate of stars without a neighbour within 5":

| | > 0.1 mag | > 0.3 mag |
|---|---|---|
| G < 13 | 0.45 +- 0.03 % | 0.23 +- 0.02 % |
| G < 17 | 0.58 +- 0.03 %, 1.0 M | 0.41 +- 0.03 %, 0.7 M |
| G < 19 | 0.59 +- 0.02 %, 3.7 M | 0.35 +- 0.02 %, 2.2 M |
| G < 20 | 0.95 +- 0.14 %, 11 M | 0.40 +- 0.02 %, 4.5 M |

Beyond G = 20 the raw magnitude is too noisy (9 % of isolated stars differ by > 0.1 mag at G = 20-21). Stars without a neighbour within 1.5" are not affected.

## Left

Nothing now. No report to the Gaia helpdesk (Tom, 29 December 2026). When Evans+2026 ("Photometric calibrations and catalogue") appears, compare its numbers with ours; ESA lists it as expected in 2027.

Our catalogue is not affected: none of its targets has a companion this close in DR4 (the nearest is at 645 mas), and the G of a target is that of the blend, as we assume.
