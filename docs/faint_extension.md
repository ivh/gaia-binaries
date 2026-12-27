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

## Next step

1. Inject pairs into real single stars at G = 14, 16, 18 and 19.5, over a grid of f and separation, with about 100 nulls per bin.
2. Design a faint selection from the result instead of reusing this one.
3. Small lists first, without RUWE or amplitude cuts: exoplanet and low-mass companion candidates, nearby white dwarfs and late M dwarfs.
