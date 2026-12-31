# Close pairs in Gaia DR4 epoch images

Version 2, release for *It takes two to broaden: Close pairs and false planets in Gaia DR4 epoch images*,
[arXiv:2612.32202](https://arxiv.org/abs/2612.32202) (v2).
Catalogue and software DOI [10.5281/zenodo.25717994](https://doi.org/10.5281/zenodo.25717994). Version 1 is [10.5281/zenodo.25374000](https://doi.org/10.5281/zenodo.25374000); what changed is in the appendix of the paper.
The code archive includes the manuscript source and figures at revision `{REV}` for the paper reproduction test.
[Website, explorer and image mirror](https://www.astro.uu.se/gaia-dr4-binaries/)

Use `cls == "pair"` for the main sample (40–250 mas inclusive). `detected` also includes
`near_floor` below 40 mas. Otherwise qualifying fits above 250 mas have
`cls == "outside_range"` and `detected == False`. The warning `dr4_secondary` marks
a secondary in a DR4 resolved pair at any separation. Light from the primary may bias the fit.
`near_neighbour` marks a DR4-resolved companion within 1.6″, whose light can reach the window.
`poor_fit` marks accepted fits with reduced χ² > 1. Catalogue fits reject nonstandard windows, flagged gates and predicted saturation before estimating the charge.
`n_drop_shape`, `n_drop_gate` and `n_drop_sat` count those exclusions in order, before checking the peak.
`bad_frac` refers to the original window selection. Stars above 5 % are `suspect` with the flag `bad_windows` if fewer than 100 good windows remain or DR4 resolves another star within 2″ (`neighbour_sep`, mas). Empty errors mean that the Hessian of the fit is not positive definite.

`alt_*` gives the best distinct alternative found for the chosen motion model, at the same epoch. Its relative track differs by at least 5 mas rms across transits after allowing a global sign flip, or its flux ratio differs by a factor of at least 1.5. `alt_rms` is in mas and `alt_dchi2_win` is the χ² penalty per window. Missing values mean no such fit was found. The opposite-orientation diagnostic remains separate.

## Contents

| file | what |
|---|---|
| `catalogue/gaia_pairs.{parquet,csv.gz,fits}` | one row per target (3.5e5): class, flags, warnings, q-value, both fits (linear, with acceleration), chosen model, recipe errors; columns described on the website (Method & columns) and in scripts/ingest.py |
| `catalogue/gaia_pairs_control.*` | the same for the 1 % random control sample (7.3e4 stars, no selection) |
| `catalogue/qmap.npz` | the q-value map (scripts/qvalue.py: `qvalues(load(path), G, rho, f, dchi2_win)`) |
| `catalogue/q_validate.json`, `results_numbers.json`, `control_stats.md` | out-of-fold false-discovery rates, the numbers quoted in the Results section, control-sample statistics |
| `lsf/` | the two empirical LSF libraries (G < 11, G >= 11) as FITS, with a numpy/astropy reader |
| `planet_candidates/candidates.ecsv` | the 6108 DR4 planet candidates tested for a luminous companion (scripts/planet_candidates.py) |
| `planet_candidates/orbits.ecsv` | relative orbits of the pairs among them (scripts/candidate_orbits.py). `orbit`: `dr4` = DR4 elements improved by the images, `images` = from the images alone, for stars discrepant with DR4 or missed by the test, `none` = pair without a usable orbit, `faint` = light and mass fractions do not fit two main-sequence stars (unrelated or third star, false alarm, or an unusual pair). Use `good` for the well-determined ones. `ambiguous` marks image orbits with a second solution at another period (`other_*`, `other_dchi2` < 9). Star 2 moves around star 1; it is the one whose share of the mass exceeds its share of the light (`light_fraction`). `a` and `size` in mas, periods in yr, angles in deg, masses in solar masses; `free_*` from the images alone |
| `planet_candidates/companions.ecsv` | the 69 strong companions that the orbit test misses and 40 pairs as control: one shared orbit for images and epoch astrometry, or a second one (scripts/candidate_companions.py). Periods beyond the 5.5 yr of data are poorly determined |
| `inputs.tar.zst` | target, control and wide-refit rule lists; cross-matches with DR4 NSS tables, resolved pairs, LPVs; counts of saturated and mixed-gate windows; colours and astrometry used; epoch astrometry and radial velocities of the pilot pairs; calibration, null, injection-host and selection tables; DR4 planet candidates with their tests and orbits; index of the DZA image tiles, so that single stars can be fetched quickly; copies of ORB6 and the WDS |
| `validation.tar.zst` | epoch images of the stars from which the LSF was derived and of the calibration pairs, the experimental LSF models, and the fits of all null, calibration and injection samples (`data/lsf_v2/fits_clean`: with the window cuts of the catalogue, `fits`: before them), of the DR4 orbits and of the variable pairs. The images of the larger null samples (`selections/*_v2.ecsv`) are on our mirror |
| `fits_targets.tar.zst`, `fits_control.tar.zst` | every full-run fit result (`*_joint.ecsv`), log and failure marker, default and wide seeds, and the tile markers of the download. `scripts/unpack_fits.py` turns them into one table per model without unpacking a million files |
| `code.tar.zst` | the repository at version {REV}: scripts, frozen selections, paper sources, website sources, session logs |
| `SHA256SUMS` | checksums |

## Reproducing the results

After extracting the outer tar file, enter the directory containing this README and `SHA256SUMS`.
Keep the archives together. Unpack only the code first. Install [uv](https://docs.astral.sh/uv/).
The two modes that build the paper also need `latexmk` and a LaTeX installation with the paper's packages.

    tar --zstd -xf code.tar.zst
    cd gaia
    uv sync --locked

Run any of the following from `gaia/`. Add `--dry-run` to check the required release files against
`SHA256SUMS` without extracting them or running the fits. Use `--archive DIR` if the archives are elsewhere.

    uv run --locked scripts/reproduce.py --paper
    uv run --locked scripts/reproduce.py --sample 100 --seed 20261218 --fetch
    uv run --locked scripts/reproduce.py --all --images /path/to/images -j 1

* **Paper.** Rebuild both catalogues from saved fits, derive the q map, repeat the five-fold null test,
  regenerate the catalogue and validation figures and compile the paper. The galleries, diagrams, other
  fixed illustrations and validation fits come from the release. No epoch-image download or refitting is needed.
  It takes a few minutes and about 5 GB.
* **Sample.** The seed above selects the paper's 100 test targets, drawn without replacement from the full list including non-detections. Refit the
  images and classify them with the published q map. Open `index.html` in the output directory to inspect
  the residuals and `fullrun.csv` to compare each source with the release.
* **All.** Refit the targets and controls before rebuilding the catalogues and paper. This is a large
  computing job. Both refit modes use the released FITS LSFs, cross-matches and frozen lists for the
  default and extended searches. They do not repeat the TAP selection or fit the validation samples.

The image directory contains `<tile>/<source_id>.parquet` for targets and controls, as on our mirror. To download
the images instead (about 1 MB per star), replace `--images /path/to/images` with `--fetch`. It takes them from
https://www.astro.uu.se/gaia-dr4-binaries/images/ and, for files that are missing there, from the DZA mirror.
The mirror holds 423,161 distinct images (453 GB). A missing image stops the run. The scripts use cached colours only.

Each command creates a new directory below `data/reproduced/`. Use `--out DIR` for another destination.
`run.json` records the inputs, code fingerprint and arguments. `comparison.json` counts discrepancies
by column. The CSV files show both versions of changed values. The code compares identifiers, classes,
flags and counts exactly. Floating-point columns use relative tolerance 1e-6 and absolute tolerance 1e-7,
with position angles compared modulo 360 degrees. Rebuilding from the saved fits must give identical columns. Refits on another
processor differ in the last digits, and stars without a detection have no defined pair parameters. A refit therefore counts as
reproduced if all classes are the same and no detected companion moves by more than 0.1 mas (the smallest catalogue error is
1.3 mas per axis). The two paper modes also compare the contents of
`results_numbers.json` and `q_validate.json` exactly. Differences give a non-zero exit status.

## Licence and credit

The code is under the MIT licence (`LICENSE` in the code archive).
The Gaia data, and the parts of this archive derived directly from them (the tables, epoch images and cross-matches), are distributed
under the CC BY-NC 3.0 IGO licence of ESA; credit "ESA/Gaia/DPAC". The epoch images were obtained through the Gaia DR4
mirror of the Deutsches Zentrum fuer Astrophysik (https://gaia.dzastro.de/). The WDS and ORB6 copies are those of the
U.S. Naval Observatory. Please cite the paper when using the catalogue, the LSF libraries or the code:

    @ARTICLE{Marquart2026,
      author = {{Marquart}, Thomas},
      title = "{It takes two to broaden: Close pairs and false planets in Gaia DR4 epoch images}",
      journal = {arXiv e-prints},
      year = 2026,
      month = dec,
      eid = {arXiv:2612.32202},
      eprint = {2612.32202},
      archivePrefix = {arXiv},
      primaryClass = {astro-ph.SR}
    }
