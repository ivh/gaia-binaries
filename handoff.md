# Handoff: full run on the server (2026-12-09)

Context: project CLAUDE.md and plan.md (item 2, "full run READY"). This session has no access to the laptop's
memory or global CLAUDE.md. Rules carried over: always run Python via `uv` (`uv run --with` for extra packages);
commit finished work with short messages, never push or tag; give honest negative results.

## What to run
Targets data/targets/targets.ecsv: 353 837 sources, 1788 DZA tiles, 1.24 TB. Control data/targets/control_1pc.ecsv:
72 922 sources, 0.26 TB. Images are kept (3.5 MB/source), fit results ~2 KB per model.

    # 1. fetch (resumable per tile, circuit breaker after 3 failed tiles)
    DZA_MAX_MBPS=5 uv run scripts/full_run.py fetch data/targets/targets.ecsv data/fullrun
    # 2. fit in parallel; --follow polls for new tiles and exits when everything is fetched and fitted
    uv run scripts/full_run.py fit data/targets/targets.ecsv data/fullrun -j N --follow
    # progress
    uv run scripts/full_run.py status data/targets/targets.ecsv data/fullrun

Run both in tmux. The fitter sets the BLAS thread count to 1 for each fit. Failed fits leave
`fits/<model>/<sid>.failed` and are not retried; delete the markers to retry.
Control afterwards (or in parallel): same commands with control_1pc.ecsv and a separate root, e.g. data/fullrun_control.
Only start a large fetch once DZA has agreed (Tom's email of 2026-12-06).

## Rules during the run
- Freeze the method: every fit subprocess re-reads scripts/joint_fit.py, scripts/lsf.py and the *_lsf.pkl caches,
  so editing them mid-run silently mixes two methods in the catalogue. Record the commit hash at the start
  (`git rev-parse HEAD > data/fullrun/CODE_VERSION`); develop in a separate checkout if needed.
- If fits fail or look odd, diagnose and report; don't add corrections or model terms on the fly. Tom weighs every
  extra term against the credibility of the method: quantify the gain on the validation sets first.
- Never commit data/ (not versioned).

## First steps on the server
1. `uv sync`; check that the rsync kept the symlinks: `find data/epoch_image/templates_all data/epoch_image/templates_faint_all -xtype l`
   must print nothing (both libraries are relative symlinks into templates_a1223/... and faint_templates/).
2. LSF caches (data/epoch_image/templates_{all,faint_all}_lsf.pkl) are keyed on the template files' mtimes. If
   they don't match after the copy, the first fit rebuilds the cache (minutes). So run one fit with -j 1 first,
   never let 16 workers start on a missing cache.
3. Timing test: `fetch ... --max-tiles 2`, then `fit ... -j 1` on those tiles; seconds per source t (lin + quad,
   ~10 s on the laptop). Keeping pace with 5 MB/s needs -j = 1.43 x t (15 at 10 s). Leave cores to spare.
4. data/colours.ecsv must cover all targets (pre-filled 2026-12-09 by scripts/fill_colours.py); otherwise every
   fit makes a TAP query. Check: `uv run scripts/fill_colours.py data/targets/targets.ecsv data/targets/control_1pc.ecsv`
   should report 0 without colour (it fills the rest otherwise).

## Expected numbers
- Fetch: 1.24 TB / 5 MB/s = 2.9 days, plus ~1 min to index each new tile (75 of 1788 cached in data/dza/index):
  about +1.2 days.
- Fit: about 41 core-days for the targets at 10 s/source; keeps pace with the fetch at -j 15.
- Disk: about 1.5 TB of images (targets + control), about 2 GB of results.

## Known gaps
- ~1000 other absolute symlinks under data/epoch_image (validation runs) are broken on the server; the full run
  doesn't need them.
- What comes after the run (ingestion, plots, Datasette site): LATER.md.
