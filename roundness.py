"""
Peak roundness for the level-1 gate.

For each of the N_PEAKS brightest peaks: elongation A/B from Gaussian-windowed
second moments (SExtractor windowed parameters). Crop statistic: the
amplitude-weighted mean of those elongations.

Three rules, each with a measured reason (299 gini-passing crops unless noted)

1. WINDOWED, not isophotal, moments. An isophotal region is defined by an
   intensity cut, so the cut becomes part of the shape: the same peak changed
   its isophotal aspect by a median of 0.30 when the detection threshold moved
   from 2 to 4 sigma. The windowed value does not move.

2. ONE OBJECT PER HALF LATTICE SPACING (MIN_DISTANCE = 6). Bright sites are
   never closer than ~11 px (median 13), so two maxima within 6 px are one
   smeared or split peak, not two sites, and are measured as one object.
   With MIN_DISTANCE = 3 the sub-maxima of a streak count as separate peaks,
   each gets a tiny window, each looks round, and a visibly split-streak crop
   ranked 4th ROUNDEST of 299. At 6 it ranks 295th.

3. THE WINDOW STOPS HALF-WAY TO THE NEAREST DETECTED PEAK (sigma <= d/4, so
   the 2-sigma radius is d/2), measured against ALL detections, not only the
   N_PEAKS that are scored. Without the cap a round peak next to a bright
   neighbour reads as elongated along the line joining them (a clean lattice
   scored 1.46; synthetic round lattices read 1.10 uncapped, 1.04 capped).

Known property: windowed moments compress the ratio. Synthetic peaks with
true axis ratio 1.3 / 2.0 / 3.0 read 1.16 / 1.38 / 1.57. The statistic is
monotonic in the true elongation, but it is not the true axis ratio.

Detection threshold: K_SIGMA only has to find the peaks. The statistic is
insensitive to it (rank correlation >= 0.996 across k = 1.5, 2, 3) because
the shape never uses the threshold and faint peaks carry little weight.

Not handled here: a peak split by MORE than 6 px is indistinguishable, by
shape alone, from two legitimate sites. That case belongs to a lattice
(stencil) test after registration.
"""

import numpy as np
from skimage.feature import peak_local_max

K_SIGMA      = 2.0    # detection only; the statistic is insensitive to it
MIN_DISTANCE = 6      # half the lattice spacing: closer maxima are one object
N_PEAKS      = 12     # six strongest sites and their inversion partners
WIN          = 9      # half-size of the patch cut around a peak, px


def detect(img, band, k=K_SIGMA):
    """All peaks above k sigma of the passband noise, brightest first.

    Returns (coords, resid); resid is the background-subtracted image.
    """
    v = img[band]
    med = np.median(v)
    thr = med + k * 1.4826 * np.median(np.abs(v - med))
    co = peak_local_max(img, min_distance=MIN_DISTANCE,
                        threshold_abs=thr, exclude_border=False)
    if len(co):
        co = co[np.argsort(-img[co[:, 0], co[:, 1]])]
    return co, np.clip(img - med, 0.0, None)


def peak_moments(resid, y, x, max_sigma=None, win=WIN, iters=8):
    """Windowed second moments of one peak, or None if unmeasurable.

    Returns dict(yc, xc, A, B, angle, sigma, aspect) in image coordinates.
    The window sigma is the peak's own half-flux width, limited to max_sigma.
    The +1/12 terms are the variance of a uniform distribution over one pixel.
    """
    h, w = resid.shape
    y0, y1 = max(0, y - win), min(h, y + win + 1)
    x0, x1 = max(0, x - win), min(w, x + win + 1)
    p = resid[y0:y1, x0:x1]
    if p.sum() <= 0:
        return None
    yy, xx = np.indices(p.shape)
    cy, cx = float(y - y0), float(x - x0)

    r = np.hypot(yy - cy, xx - cx)                     # half-flux radius
    o = np.argsort(r.ravel())
    f = np.cumsum(p.ravel()[o])
    r50 = r.ravel()[o][np.searchsorted(f, 0.5 * f[-1])]
    s = max(2 * r50 / np.sqrt(8 * np.log(2)), 1.0)
    if max_sigma is not None:
        s = min(s, max(max_sigma, 1.0))

    for _ in range(iters):                             # iterate the centroid
        g = p * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))
        sw = g.sum()
        if sw <= 0:
            return None
        my, mx = (g * (yy - cy)).sum() / sw, (g * (xx - cx)).sum() / sw
        cy, cx = cy + 2 * my, cx + 2 * mx
        if abs(my) < 2e-4 and abs(mx) < 2e-4:
            break
        if not (0 <= cy < p.shape[0] and 0 <= cx < p.shape[1]):
            return None

    dy, dx = yy - cy, xx - cx
    g = p * np.exp(-(dy * dy + dx * dx) / (2 * s * s))
    sw = g.sum()
    y2 = (g * dy * dy).sum() / sw + 1 / 12
    x2 = (g * dx * dx).sum() / sw + 1 / 12
    xy = (g * dy * dx).sum() / sw
    c = np.hypot((x2 - y2) / 2, xy)
    A2, B2 = (x2 + y2) / 2 + c, (x2 + y2) / 2 - c
    return dict(yc=cy + y0, xc=cx + x0, A=np.sqrt(A2), B=np.sqrt(B2),
                angle=np.degrees(0.5 * np.arctan2(2 * xy, x2 - y2)),
                sigma=s, aspect=float(np.sqrt(A2 / B2)))


def measure(img, band, k=K_SIGMA, n_peaks=N_PEAKS):
    """The single measurement path. Everything else (the statistic, any
    figure) reads from this, so a drawing cannot differ from the number.

    Returns (coords_all, moments): coords_all are all detections, brightest
    first; moments[i] belongs to coords_all[i] for the n_peaks brightest and
    is None where a peak could not be measured.
    """
    co, resid = detect(img, band, k)
    sel = co[:n_peaks]
    if len(co) < 2:
        return co, [None] * len(sel)
    D = np.hypot(sel[:, None, 0] - co[None, :, 0], sel[:, None, 1] - co[None, :, 1])
    D[D == 0] = np.inf
    nn = D.min(1)                         # nearest detected peak, any brightness
    return co, [peak_moments(resid, y, x, max_sigma=d / 4)
                for (y, x), d in zip(sel, nn)]


def elongation(img, band, k=K_SIGMA, n_peaks=N_PEAKS):
    """(n_detected, amplitude-weighted mean aspect, max aspect).

    The weighted mean is the gate's second criterion. n_detected < n_peaks
    marks a sparse crop: the mean is then over fewer peaks.
    """
    co, ms = measure(img, band, k, n_peaks)
    a = np.array([m["aspect"] if m else np.nan for m in ms])
    ok = np.isfinite(a)
    if not ok.any():
        return len(co), np.nan, np.nan
    sel = co[:len(ms)]
    w = img[sel[:, 0], sel[:, 1]][ok]
    a = a[ok]
    return len(co), float((w * a).sum() / w.sum()), float(a.max())

