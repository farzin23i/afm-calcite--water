"""
Fingerprint of a registered descriptor (128 x 128 Fourier magnitude).

Nine amplitudes, one per site of registration.FP_HK, in that order.

1. Peaks: roundness.detect, the detector of the gate and the registration.
   All peaks above the threshold are used, not only the twelve brightest.
2. A site is detected if a peak lies within SITE_TOL (a*/2) of it. If there
   are several, the brightest is taken. A site without a peak gets 0.
3. Amplitude: sum of the background-subtracted descriptor over a box centred
   on the peak. BOX_HALF = 3 px is half the width at half maximum of a
   lattice peak, which the 4 nm Blackman window sets to
   2.35 bins x 2.5 px per bin = 5.9 px.
4. Scale to unit length.

The band mask enters only through the median and the threshold inside
roundness.detect. The sum runs over the descriptor itself.
"""
import numpy as np
import roundness
from registration import FP_HK, B_REF, BAND_MASK, SITE_TOL, SIZE

BOX_HALF = 3
SITES = FP_HK @ B_REF.T + SIZE // 2          # (row, col) of the nine sites


def fingerprint(desc_reg):
    """Nine site amplitudes of a registered descriptor, strongest = 1."""
    peaks, resid = roundness.detect(desc_reg, BAND_MASK)      # brightest first
    fp = np.zeros(len(SITES))
    for i, site in enumerate(SITES):
        near = peaks[np.hypot(*(peaks - site).T) <= SITE_TOL]
        if len(near):
            y, x = near[0]
            fp[i] = resid[y - BOX_HALF:y + BOX_HALF + 1,
                          x - BOX_HALF:x + BOX_HALF + 1].sum()
    return fp / np.linalg.norm(fp) 