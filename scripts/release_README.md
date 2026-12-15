# Pairs at 40-200 mas from the Gaia DR4 epoch images: catalogue, inputs and fit results

Release archive for the paper "Resolving 40-200 mas binaries below the Gaia DR4 resolution limit with public epoch images" (paper/gaia_pairs.tex in
code.tar.zst; code version {REV}). Website, explorer and the epoch-image mirror: https://www.astro.uu.se/gaia-dr4-binaries/

## Contents

| file | what |
|---|---|
| `catalogue/gaia_pairs.{parquet,csv.gz,fits}` | one row per target (3.5e5): class, flags, warnings, q-value, both fits (linear, with acceleration), chosen model, recipe errors; columns described on the website (Method & columns) and in scripts/ingest.py |
| `catalogue/gaia_pairs_control.*` | the same for the 1 % random control sample (7.3e4 stars, no selection) |
| `catalogue/qmap.npz` | the q-value map (scripts/qvalue.py: `qvalues(load(path), G, rho, f, dchi2_win)`) |
| `catalogue/q_validate.json`, `results_numbers.json`, `control_stats.md` | out-of-fold false-discovery rates, the numbers quoted in the Results section, control-sample statistics |
| `lsf/` | the two empirical LSF libraries (G < 11, G >= 11) as FITS, with a numpy/astropy reader |
| `inputs.tar.zst` | target, control and wide-refit rule lists; cross-matches with DR4 NSS tables, resolved pairs, LPVs; colours and astrometry used; calibration, null, injection-host and selection tables; tile markers; copies of ORB6 and the WDS |
| `validation.tar.zst` | template-star epoch images, LSF caches, and the fits of all null, calibration and injection samples |
| `fits_targets.tar.zst`, `fits_control.tar.zst` | every full-run fit result (`*_joint.ecsv`), log and failure marker, default and wide seeds |
| `code.tar.zst` | the repository at version {REV}: scripts, frozen selections, paper sources, website sources, session logs |
| `SHA256SUMS` | checksums |

## Rebuilding the catalogue, figures and paper (no network, no refitting)

    tar --zstd -xf code.tar.zst                 # -> gaia/
    cd gaia
    for f in inputs validation fits_targets fits_control; do tar --zstd -xf ../$f.tar.zst; done
    cp ../catalogue/qmap.npz data/catalogue/    # or let finalize rebuild it
    uv run scripts/finalize.py --control       # ingest -> q map -> ingest -> control -> figures -> paper

Without a zstd-enabled `tar`, Python 3.14+ unpacks the archives: `python3 -c "import tarfile; tarfile.open('code.tar.zst').extractall(filter='data')"`.
`uv` (https://docs.astral.sh/uv/) installs the Python dependencies from pyproject.toml. Refitting needs the epoch
images (website mirror, or the DZA mirror / ESA archive with scripts/fetch_inputs.py --images) and scripts/full_run.py.

## Licence and credit

The Gaia data, and the parts of this archive derived directly from them (epoch images, cross-matches), are distributed
under the CC BY-NC 3.0 IGO licence of ESA; credit "ESA/Gaia/DPAC". The epoch images were obtained through the Gaia DR4
mirror of the Deutsches Zentrum fuer Astrophysik (https://gaia.dzastro.de/). The WDS and ORB6 copies are those of the
U.S. Naval Observatory. Please cite the paper when using the catalogue, the LSF libraries or the code.
