"""Formal errors shared by joint_fit and the in-place Hessian refresh."""
import numpy as np


def formal_errors(chi2, q, best, dof):
    h = np.array([1., 1., .5, .5, .01] + ([.5, .5] if len(q) == 7 else []))
    steps = np.diag(h)
    H = np.empty((len(q), len(q)))
    for i, ei in enumerate(steps):
        for j in range(i, len(q)):
            ej = steps[j]
            H[i, j] = H[j, i] = (chi2(q + ei + ej) - chi2(q + ei - ej)
                                  - chi2(q - ei + ej) + chi2(q - ei - ej)) / (4 * h[i] * h[j])
    invalid = np.full(len(q), np.nan), np.nan, np.nan
    if not np.isfinite(H).all() or not (0 < best < np.inf and 0 < dof < np.inf):
        return invalid
    try:
        # Even an indefinite matrix can have a positive diagonal in its inverse.
        np.linalg.cholesky(H)
        cov = 2 * np.linalg.inv(H) * best / dof
    except np.linalg.LinAlgError:
        return invalid
    if not np.isfinite(cov).all() or np.any(np.diag(cov) <= 0):
        return invalid
    e = np.sqrt(np.diag(cov))
    x, y = q[:2]
    rho = np.hypot(x, y)
    if rho == 0:
        return e, np.nan, np.nan
    J = np.array([[x / rho, y / rho], [np.degrees(y / rho**2), np.degrees(-x / rho**2)]])
    variances = np.diag(J @ cov[:2, :2] @ J.T)
    return e, *np.sqrt(np.where(np.isfinite(variances) & (variances > 0), variances, np.nan))
