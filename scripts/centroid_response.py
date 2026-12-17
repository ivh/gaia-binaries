"""Linear responses of fitted astrometric parameters to simulated AL centroids."""
import numpy as np
from scipy.optimize import least_squares


def centroid(lsf, x, separation, f):
    blend = (lsf(x) + f * lsf(x - separation)) / (1 + f)
    fit = least_squares(lambda p: p[1] * lsf(x - p[0]) - blend, [f * separation / (1 + f), 1.0])
    if not fit.success:
        raise ValueError(f"blend centroid failed: {fit.message}")
    return fit.x[0]


def operator(cols, sigma):
    """Map unwhitened AL observations to parameters of the weighted fit."""
    design = np.column_stack(cols) / sigma[:, None]
    if len(sigma) <= len(cols) or np.linalg.matrix_rank(design) < len(cols):
        raise ValueError("insufficient independent astrometric observations")
    return np.linalg.pinv(design) / sigma


def orbit_response(theta, tau, pf, separation, shifts):
    """Fixed orbit shape, equal CCD weights, five astrometric nuisance terms."""
    s, c = np.sin(theta), np.cos(theta)
    cols = [s, c, pf, s * tau, c * tau, separation]
    return operator(cols, np.ones(len(theta)))[-1] @ shifts
