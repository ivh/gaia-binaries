# Close pairs in Gaia DR4 epoch images

*Work in progress towards the second version. The code of the published catalogue and paper (v1) is on the branch [`main`](https://github.com/ivh/gaia-binaries/tree/main).*

Many stars that *Gaia* lists as single are pairs, too close for its catalogue to separate. But a pair leaves a trace: its image is broader when
*Gaia* scans along the line joining the two stars than when it scans across it. This project uses the epoch images published with *Gaia* DR4 to
measure such pairs at 40–250 mas: separation, position angle, flux ratio and relative motion.

![B 1870, an 88-mas binary that DR4 lists as a single star](docs/images/concept.png)

*B 1870, a known 88-mas binary that DR4 lists as one star. Scans along the pair (orange) are broader than scans across it (blue), as its published
orbit predicts.*

- **Browse the catalogue:** https://www.astro.uu.se/gaia-dr4-binaries/ shows the data and both fits for every star we fitted, detected or not.
- **Get the images:** https://www.astro.uu.se/gaia-dr4-binaries/images/ mirrors the epoch images of all 423,161 stars we fitted (453 GB).
- **Read the paper:** https://arxiv.org/abs/2612.32202 (source: [`paper/gaia_pairs.tex`](paper/gaia_pairs.tex)).
- **Check it yourself:** see below. We made that easy on purpose.

## How it was made

An AI agent (Claude Opus 5.5, in Claude Code) developed most of the method and did the analysis under the direction of Thomas Marquart; a second one
(OpenAI Codex) reviewed it. The paper says who did what, which serious errors were found and how. All sessions are in
[`docs/sessions/`](docs/sessions/sessions.md), prompts and replies unedited.

![Residuals of nine typical detections](docs/images/gallery.png)

*Nine typical detections. Left of each pair of maps: what a single star leaves unexplained. Right: the same data after adding a second star.*

## Try it on one star

You only need [uv](https://docs.astral.sh/uv/) and this repository. This downloads the images of B 1870 from our
mirror (0.7 MB), fits them and draws the residual maps, in under a minute:

    uv sync --locked
    mkdir -p data
    curl --create-dirs -o try/5947703426287548288.parquet https://www.astro.uu.se/gaia-dr4-binaries/images/A11011/5947703426287548288.parquet
    uv run scripts/joint_fit.py try/5947703426287548288.parquet data/epoch_image/templates_all --noplot
    uv run scripts/pair_residuals.py try/5947703426287548288.parquet data/epoch_image/templates_all

Expect ρ = 88.9 mas and PA = 207.0° at 2017.44; the published orbit gives 88.3 mas. The maps are in `try/5947703426287548288_pairresid.png`.

The mirror (https://www.astro.uu.se/gaia-dr4-binaries/images/) holds every star in the catalogue, under the `tile` given in the catalogue
tables. For any other star with G < 13, fetch it from the DZA mirror instead (`uv run scripts/dza.py EpochImage try <source_id>`, under 5 MB,
plus a few minutes to index its tile the first time). For G ≥ 11 replace `templates_all` by `templates_faint_all` (the name only selects the LSF
file). `--quad` adds an acceleration, `--wide` searches out to the edge of the window. The fitter always returns a best pair, also for a single star:
whether it is a detection is decided by `scripts/qvalue.py`.

## Reproduce the results

The published catalogue and arXiv v1 are the first version (git tag `v1`). The present code is on its way to the second, with another LSF and
other detection rules, and does not reproduce the first: use the code that comes with the release.

Extract the [Zenodo release](https://doi.org/10.5281/zenodo.25374000) and follow its README to unpack the code.
From the resulting `gaia/` directory, choose a reproduction mode.

    uv run --locked scripts/reproduce.py --sample 100 --seed 20261218 --fetch   # refit the paper's random sample
    uv run --locked scripts/reproduce.py --paper                         # rebuild catalogues, figures and paper from the saved fits
    uv run --locked scripts/reproduce.py --all --images DIR -j 1         # repeat the catalogue fits, one worker

Choose your own number, seed and worker count. With the compiled profiler (`uv run scripts/fit_native.py`),
the catalogue fits took about 1,290 worker-hours. Each run lists differences from the published catalogue. Details:
[`scripts/release_README.md`](scripts/release_README.md).

## Use the data

- **Catalogue:** use `cls == "pair"` for the main sample. Look at `warn` (`poor_fit`, `near_neighbour`, `faint_close` …) and at the residual maps before
  relying on a single star. A missing error means that the fit is not well determined. Do not trust the relative motions of faint companions.
- **Statistics:** the target list misses many near-equal pairs. Use the random control sample, and read the sections on completeness first.
- **LSF libraries:** `scripts/lsf_release.py` reads them with numpy and astropy alone. They work for any star with G < 13 until the calibrated LSF is
  published with DR5. `lsf/v2/` also has one for the 1-D windows of fainter stars (G = 13–19.5), read by `scripts/lsf_v2_release.py`; `scripts/fit_1d.py` fits pairs with it.

## What is where

| | |
|---|---|
| `scripts/` | all code; every script explains its use at the top |
| `scripts/dza.py`, `lsf.py`, `joint_fit.py`, `qvalue.py`, `ingest.py` | the core: image access, LSF, pair fit, detection rule, catalogue |
| `lsf/` | the two empirical LSF libraries (G < 11 and G ≥ 11), as in the release |
| `selections/` | the exact star lists behind every test, and how they were chosen |
| `paper/` | text and figures |
| `html/` | the website |
| `docs/sessions/` | logs of the sessions with the AI agents |
| `tests/` | `uv run python -m unittest discover -s tests` |
| `CLAUDE.md` | working notes for the agent: the method in brief, the pipeline, and a reference on *Gaia* DR4 data access with its pitfalls |
| `LATER.md` | open points |

Data and fits are not in the repository (`data/` is ignored) but in the release.

## Credit and licence

The code is under the [MIT licence](LICENSE). The *Gaia* data, and everything here derived directly from them, including the tables, are © ESA/*Gaia*/DPAC, CC BY-NC 3.0 IGO. We obtained the images through the DR4 mirror of the
[Deutsches Zentrum für Astrophysik](https://gaia.dzastro.de/). Please cite the paper ([arXiv:2612.32202](https://arxiv.org/abs/2612.32202)) if you use the catalogue, the LSF libraries or the code:

    @ARTICLE{Marquart2026,
      author = {{Marquart}, Thomas},
      title = "{It takes two to broaden: Close pairs in Gaia DR4 epoch images. Relative astrometry and flux ratios below 250 mas}",
      journal = {arXiv e-prints},
      year = 2026,
      month = dec,
      eid = {arXiv:2612.32202},
      eprint = {2612.32202},
      archivePrefix = {arXiv},
      primaryClass = {astro-ph.SR}
    }

Questions, and especially errors: thomas.marquart@astro.uu.se
