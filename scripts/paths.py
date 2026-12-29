"""Where the present version (v2) keeps its files, in one place, so that no script takes those of another generation of fits by default.
The files of v1 lie in data/{fullrun,catalogue,targets,release/archive} and belong to the code of git tag v1. The frozen validation samples were drawn from its catalogue.
"""
FITS = "data/fullrun_v2"  # and FITS_control
CATALOGUE = "data/catalogue_v2"  # fullrun.parquet, control.parquet, qmap.npz
RELEASE = "data/release/archive_v2"
TARGETS, CONTROL = "data/targets/targets.ecsv", "data/targets/control_list.ecsv"  # independent of the fits
LISTS = "data/targets/v2"  # made from the default fits (wide_list.py, null_companions.py), frozen with them
WIDE, WIDE_CONTROL, COMPANIONS = (f"{LISTS}/{x}.ecsv" for x in ("refit_wide_q", "control_wide_q", "null_companions"))
MAPS, MAPS_CONTROL = (f"{LISTS}/{x}.parquet" for x in ("maps", "maps_control"))  # what site_plots.py needs of the final catalogue, for the server
NSS_ORBITS = "data/nss_orbits_v2"  # images against DR4 photocentre orbits (nss_orbit_run.py, nss_beta_eff.py, nss_orbit_summary.py); v1: data/epoch_image/nss_orbit_test
PLOTS = "html/plots_v2"  # residual maps of the site. The v1 site reads html/plots
