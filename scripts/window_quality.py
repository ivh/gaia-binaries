"""Gate and saturation cuts shared by the bright catalogue and the gate audit."""
import numpy as np

from lsf_v2_release import LINES

E_SAT = 3e6
ZP = 18.12
LUT = np.full(16, np.nan)
LUT[list(LINES)] = list(LINES.values())
LUT[0] = 4494  # convention used to calibrate the saturation threshold in saturation.py


def expected(g, gate):
    """Expected electrons from catalogue G and the gate at the central sample."""
    return 10 ** (0.4 * (ZP - g)) * LUT[np.asarray(gate, int) & 15]


def flagged(gate):
    """The upper nibble includes the sign bit of the signed gate byte."""
    return (np.asarray(gate, int) & 0xF0) != 0
