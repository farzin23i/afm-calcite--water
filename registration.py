"""
Lattice registration of a descriptor (128 x 128 Fourier magnitude).

Reference lattice: from the calcite surface cell alone,
    a* = 1/a along x (horizontal),  b* = 1/b along y (vertical).

Steps
1. Peaks: roundness.measure, the same detector as the quality gate.
   Each peak is weighted by its squared amplitude.
2. Orientation: rotate the reference lattice in steps of ROT_STEP and keep the
   angle where the peaks lie closest to lattice sites.
3. Refinement: index each peak by its nearest site and fit the two lattice
   vectors by weighted least squares. This adds shear and scale.
4. Test 1 (own cell): split the map into rotation and distortion (shear +
   scale). Reject if the distortion moves any of the nine fingerprint sites
   out of its own cell, that is by more than a*/2 horizontally or b*/2
   vertically. Beyond that the site lies closer to a neighbouring position.
5. Test 2 (on-site power): in the registered descriptor, at least ON_SITE_MIN
   of the squared-amplitude power of the brightest peaks lies within a*/2 of
   a lattice site. A bright peak between sites is not part of the lattice.
   ON_SITE_MIN = 0.95 is a convention, supported by visual inspection.

Vectors are (dy, dx) from the descriptor centre, in px.
"""
import itertools
import numpy as np
from scipy.ndimage import affine_transform
import roundness

A_NM, B_NM = 0.81, 0.50          # calcite (10-14) surface cell, nm
GRID = 0.1                       # descriptor grid, nm^-1 per px
BAND = (10, 56)                  # pass band, px
SIZE = 128
A_STAR, B_STAR = 1 / A_NM / GRID, 1 / B_NM / GRID      # 12.35 px, 20.0 px
B_REF = np.array([[0.0, B_STAR],                       # columns: a*, b*
                  [A_STAR, 0.0]])
ROT_STEP = 0.25                  # deg; moves the outermost site by 0.25 px
SITE_TOL = A_STAR / 2            # half the smallest site spacing
ON_SITE_MIN = 0.95               # test 2: least on-site share of peak power
# the nine fingerprint sites (h, k), one of each +/- pair
FP_HK = np.array([(1, 0), (0, 1), (-1, 1), (1, 1), (2, 0), (2, 1), (-2, 1), (3, 0), (0, 2)], float)

_c = SIZE // 2
_r = np.hypot(*(np.indices((SIZE, SIZE)) - _c))
BAND_MASK = (_r >= BAND[0]) & (_r <= BAND[1])


def find_peaks(desc):
    """Centroids (dy, dx) and amplitudes of the brightest peaks, as the gate."""
    coords, moments = roundness.measure(desc, BAND_MASK)
    sel = coords[:len(moments)]
    pos = np.array([(m["yc"], m["xc"]) if m else p for p, m in zip(sel, moments)], float)
    return pos.reshape(-1, 2) - _c, desc[sel[:, 0], sel[:, 1]]


def index_peaks(B, V):
    """Nearest lattice site (h, k) of each peak for the lattice B."""
    return np.rint(np.linalg.solve(B, V.T)).T


def fit_lattice(V, w, n_iter=3):
    """Lattice vectors (columns a*, b*) of the peaks V with weights w."""
    best_cost, B = np.inf, None
    for th in np.radians(np.arange(-90, 90, ROT_STEP)):
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        d2 = ((V - index_peaks(R @ B_REF, V) @ (R @ B_REF).T) ** 2).sum(1)
        cost = (w * d2).sum()
        if cost < best_cost:
            best_cost, B = cost, R @ B_REF
    sw = np.sqrt(w)[:, None]
    for _ in range(n_iter):
        HK = index_peaks(B, V)
        if np.linalg.matrix_rank(HK) < 2:        # peaks on one line: rotation only
            break
        B = np.linalg.lstsq(sw * HK, sw * V, rcond=None)[0].T
    return B


def site_shift(cell, hk=FP_HK):
    """Largest shift of a site under the distortion (rotation removed), in units
    of half the site spacing: a*/2 horizontally, b*/2 vertically.
    Below 1, every site stays in its own cell."""
    W, _, Vt = np.linalg.svd(B_REF @ np.linalg.inv(cell))
    shift = hk @ B_REF.T - hk @ (W @ Vt @ cell).T          # (dy, dx) per site
    return float(np.maximum(np.abs(shift[:, 1]) / (A_STAR / 2),
                            np.abs(shift[:, 0]) / (B_STAR / 2)).max())


def register(desc):
    """Fit the registration of one descriptor. Returns a dict:
    ok (test 1), T (reference <- sample), peaks V, amplitudes amp,
    cell (columns a*, b* as found), rot (deg), sa and sb (found / reference
    length), shear (deg), strain, site_shift (test 1 statistic, ok if < 1)."""
    V, amp = find_peaks(desc)
    if len(V) < 2:
        return dict(ok=False, T=None, V=V, amp=amp, cell=None)
    C = fit_lattice(V, amp ** 2)
    T = B_REF @ np.linalg.inv(C)
    W, s, Vt = np.linalg.svd(T)                  # T = R U: rotation, distortion
    R = W @ Vt
    la, lb = np.hypot(*C[:, 0]), np.hypot(*C[:, 1])
    shift = site_shift(C)
    return dict(ok=shift < 1, T=T, V=V, amp=amp, cell=C,
                rot=np.degrees(np.arctan2(R[1, 0], R[0, 0])),
                sa=la / A_STAR, sb=lb / B_STAR,
                shear=np.degrees(np.arcsin(C[:, 0] @ C[:, 1] / (la * lb))),
                strain=float(np.abs(s - 1).max()), site_shift=shift)


def warp(desc, T, order=1):
    """Registered descriptor (reciprocal-space warp, for inspection)."""
    Ti = np.linalg.inv(T)
    cc = np.array([_c, _c], float)
    return affine_transform(desc, Ti, offset=cc - Ti @ cc, order=order)


def warp_realspace(img, T, order=1):
    """Apply the registration T to the real-space crop of the descriptor.
    Real-space lattice vectors transform with the inverse transpose of T,
    so the matrix handed to affine_transform (output -> input) is T.T."""
    M = T.T
    c = (np.array(img.shape) - 1) / 2.0
    return affine_transform(img, M, offset=c - M @ c, order=order)


def site_distance(V):
    """Distance of each vector to its nearest reference lattice site."""
    return np.hypot(*(V - index_peaks(B_REF, V) @ B_REF.T).T)


def on_site_power(desc_reg):
    """Test 2 statistic on a registered (recomputed) descriptor: share of the
    squared-amplitude power of the gate peaks within SITE_TOL of a lattice
    site. The crop passes if it is at least ON_SITE_MIN."""
    V, amp = find_peaks(desc_reg)
    if len(V) == 0:
        return 0.0
    on = site_distance(V) <= SITE_TOL
    return float((amp[on] ** 2).sum() / (amp ** 2).sum())


def reference_sites():
    """All reference lattice sites inside the pass band."""
    n = int(BAND[1] // A_STAR) + 1
    S = np.array(list(itertools.product(range(-n, n + 1), repeat=2)), float) @ B_REF.T
    r = np.hypot(*S.T)
    return S[(r >= BAND[0]) & (r <= BAND[1])]
