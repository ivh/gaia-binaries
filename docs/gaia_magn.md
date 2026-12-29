# DR4 magnitudes of pairs closer than 250 mas

Handover, 29 December 2026. Found while checking our flux ratios. The part about our 71 pairs is in the paper (App. app:dr4pairs); how far the effect goes is open.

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

- `scripts/resolved_light.py` -> `data/lsf_v2/resolved_light.ecsv` (all 71 pairs), run time below a minute. The sample: `selections/resolved_calib.ecsv`, images in `data/epoch_image/resolved_calib/images`.
- Epoch photometry of the three pairs above: `data/epoch_photometry/ep_<source_id>.csv` (DataLink, columns `transit_id`, `g_obs_time`, `g_mag`, ...).
- Zero point: G = 18.12 - 2.5 log10(electrons per TDI line of the whole window), offset -7.528 with the units of `resolved_light.py`, and +0.017 for light outside the windows of the DR4 photometry.

## Not known

- **Why.** Our guess, not tested: when the satellite detects only one star, the transit goes to the brighter source with the light of both. Then the scan angle should decide which group a transit belongs to: both stars together when the separation along scan is small. `transit_id` joins the epoch photometry to the scan angles of the epoch images.
- **How far out it goes.** The sample ends at 250 mas. A window is 1.06" along scan and 2.1" across, so the effect could reach well beyond 0.5". `nss_resolved_pair` has 22.8 million pairs.
- **Whether DR4 flags it**: `gaia_source.unreliable_g_photometry` and `g_photometry_origin`, `all_source_photometry.unreliable_g` for our 71 pairs. If the flag marks them, the finding is much less interesting.
- **BP and RP**: the colours of such pairs contain both stars anyway.
- **Whether it is published.** Not on ESA's known-issues page (29 December 2026). Dsilva+2026 (arXiv:2612.05719) treat blended transits in the astrometry only. Not searched: the DR4 photometry papers, the photometry chapter of the documentation, Fabricius+2026, Hernandez+2026.

## Next steps

1. The flags of the 71 pairs (one TAP query), and the literature above.
2. The guess: scan angle against magnitude group for the three pairs with epoch photometry.
3. How far out: a few hundred pairs from `nss_resolved_pair`, 0.15-2", G = 9-17, dG < 2.5, in bins of separation, magnitude and dG. No images are needed: look for two groups in the epoch photometry of the brighter star, separated by 2.5 log10(1 + f), with f from the clean transits. ESA DataLink takes about 20 s per star
   and stalls with more than two or three ids per request; three requests in parallel worked.
4. With a clear result: a report to the Gaia helpdesk (Tom decides), and one sentence in the paper on the range of separations.

Our catalogue is not affected: none of its targets has a companion this close in DR4 (the nearest is at 645 mas), and the G of a target is that of the blend, as we assume.
