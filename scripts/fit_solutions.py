"""Compare converged solutions of the same motion model at the same reference epoch."""
import numpy as np


def track(q, tau):
    p = q[:2] + tau[:, None] * q[2:4]
    if len(q) == 7:
        p += 0.5 * tau[:, None]**2 * q[5:7]
    return p


def alternative(best, solutions, tau):
    """Best distinct minimum found, modulo a global component swap. Weight each transit once."""
    primary = track(best, tau)
    for cost, q, _, converged in sorted(solutions, key=lambda z: z[0]):
        if q is best or not converged or not np.isfinite(cost) or not np.isfinite(q).all() or q[4] <= 0:
            continue
        other = track(q, tau)
        rms = min(np.sqrt(np.mean(np.sum((primary - sign * other)**2, axis=1))) for sign in (1, -1))
        if rms >= 5 or max(best[4], q[4]) >= 1.5 * min(best[4], q[4]):
            return cost, q, rms
    return np.nan, np.full_like(best, np.nan, dtype=float), np.nan
