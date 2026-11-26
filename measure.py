"""Diameter estimators: baselines and the proposed uncertainty-aware pipeline."""
import numpy as np
import cv2
from scipy.ndimage import map_coordinates, gaussian_filter1d
from sim import KAPPA, WIN

SIG0 = 0.03  # mm, residual per-frame floor


# ---------------------------------------------------------------- segmentation
def otsu_mask(img):
    _, m = cv2.threshold(cv2.GaussianBlur(img, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _largest(m > 0)


def _largest(m, prefer_center=True):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 1:
        return m.astype(bool)
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == idx


def bg_mask(img, bg, open_r=2):
    """Background-difference hysteresis mask with floss suppression and touch splitting."""
    d = img.astype(np.float32) - bg
    d = cv2.GaussianBlur(d, (0, 0), 1.0)
    pos = d[d > 0]
    hi_lvl = np.percentile(d, 99.0)
    hi = 0.55 * hi_lvl
    lo = 0.30 * hi_lvl
    strong = d > hi
    weak = d > lo
    n, lab = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    keep = np.unique(lab[strong])
    keep = keep[keep > 0]
    m = np.isin(lab, keep)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1, 2 * open_r + 1))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k)
    m = _fill(m)
    # split touching bodies: erode by distance transform, keep the core nearest the centre
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    if dt.max() > 0:
        core = dt > 0.55 * dt.max()
        n, lab = cv2.connectedComponents(core.astype(np.uint8), connectivity=8)
        if n > 2:
            cy, cx = WIN / 2, WIN / 2
            best, bd = 1, 1e9
            for i in range(1, n):
                ys, xs = np.nonzero(lab == i)
                dd = (ys.mean() - cy) ** 2 + (xs.mean() - cx) ** 2
                if dd < bd:
                    best, bd = i, dd
            # grow the selected core back inside the mask (geodesic dilation)
            sel = (lab == best).astype(np.uint8)
            others = ((lab > 0) & (lab != best)).astype(np.uint8)
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            grown_o = others.copy()
            for _ in range(int(dt.max())):
                sel_n = cv2.dilate(sel, ker) & m & (1 - grown_o)
                grown_o = cv2.dilate(grown_o, ker) & m & (1 - sel_n)
                if (sel_n == sel).all():
                    break
                sel = sel_n
            m = sel
    return _largest(m > 0), d


def _fill(m):
    m = m.astype(np.uint8)
    h, w = m.shape
    ff = m.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 1)
    return m | (1 - ff)


def orientation(mask):
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean(), ys.mean()
    cov = np.cov(np.vstack([xs - cx, ys - cy]))
    w, V = np.linalg.eigh(cov)
    ax = V[:, 1]  # long axis
    return cx, cy, np.arctan2(ax[1], ax[0]), np.sqrt(w[1]) * 4, np.sqrt(w[0]) * 4


# ---------------------------------------------------------------- baselines
def bbox_width(img):
    m = otsu_mask(img)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    return KAPPA * min(w, h)


def ellipse_width(img, mask=None):
    m = otsu_mask(img) if mask is None else mask
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 6:
        return np.nan
    (_, _), (a, b), _ = cv2.fitEllipse(c)
    return KAPPA * min(a, b)


# ---------------------------------------------------------------- proposed per-frame
def subpixel_width_profile(dimg, mask, step=1.0):
    from fastprof import subpixel_width_profile_fast
    return subpixel_width_profile_fast(dimg, mask, step)


def subpixel_width_profile_loop(dimg, mask, step=1.0):
    """Sub-pixel transverse widths (px) at stations along the long axis.

    Edges are located at the gradient maximum of the 1-D intensity profile sampled
    along each normal; parabolic interpolation gives sub-pixel position.
    """
    cx, cy, phi, Lpx, Wpx = orientation(mask)
    ax = np.array([np.cos(phi), np.sin(phi)])
    nm = np.array([-ax[1], ax[0]])
    half_L = 0.5 * Lpx
    stations = np.arange(-0.80 * half_L, 0.80 * half_L + 1e-6, step)
    R = 0.5 * Wpx + 14.0
    rr = np.arange(-R, R + 1e-6, 0.25)
    widths, used = [], []
    for s in stations:
        px = cx + s * ax[0] + rr * nm[0]
        py = cy + s * ax[1] + rr * nm[1]
        prof = map_coordinates(dimg, [py, px], order=1, mode="nearest")
        mprof = map_coordinates(mask.astype(np.float32), [py, px], order=1, mode="constant")
        if mprof.max() < 0.5:
            continue
        g = gaussian_filter1d(prof, 3.0, order=1)
        inside = np.nonzero(mprof > 0.5)[0]
        i0, i1 = inside[0], inside[-1]
        win = 24  # +/- 6 px search window around the mask edge
        a0, a1 = max(i0 - win, 1), min(i0 + win, len(g) - 2)
        b0, b1 = max(i1 - win, 1), min(i1 + win, len(g) - 2)
        if a1 <= a0 or b1 <= b0:
            continue
        ia = a0 + int(np.argmax(g[a0:a1]))
        ib = b0 + int(np.argmin(g[b0:b1]))
        ea = ia + _parab(g[ia - 1], g[ia], g[ia + 1])
        eb = ib + _parab(g[ib - 1], g[ib], g[ib + 1])
        widths.append((eb - ea) * 0.25)
        used.append(s)
    return np.asarray(used), np.asarray(widths), phi


def _parab(a, b, c):
    den = a - 2 * b + c
    return 0.0 if abs(den) < 1e-9 else 0.5 * (a - c) / den


def frame_estimate(img, bg, blur_px, q=0.90, use_subpix=True, use_bg=True):
    """Return per-frame diameter (mm) and its standard uncertainty (mm)."""
    if use_bg:
        mask, dimg = bg_mask(img, bg)
    else:
        mask = otsu_mask(img)
        dimg = img.astype(np.float32)
    if use_subpix:
        s, w, phi = subpixel_width_profile(dimg, mask)
    else:
        s, w, phi = mask_width_profile(mask)
    if len(w) < 8:
        return np.nan, np.nan
    d = KAPPA * np.quantile(w, q)
    top = w[w >= np.quantile(w, 0.75)]
    mad = 1.4826 * np.median(np.abs(top - np.median(top)))
    var = (KAPPA * mad) ** 2 / max(len(top), 1) * 4.0 \
        + (KAPPA * blur_px * abs(np.sin(phi))) ** 2 / 12.0 + SIG0 ** 2
    return d, np.sqrt(var)


def mask_width_profile(mask):
    cx, cy, phi, Lpx, Wpx = orientation(mask)
    ax = np.array([np.cos(phi), np.sin(phi)]); nm = np.array([-ax[1], ax[0]])
    half_L = 0.5 * Lpx
    rr = np.arange(-(0.5 * Wpx + 14), 0.5 * Wpx + 14, 0.25)
    S = np.arange(-0.80 * half_L, 0.80 * half_L + 1e-6, 1.0)
    px = cx + S[:, None] * ax[0] + rr[None, :] * nm[0]
    py = cy + S[:, None] * ax[1] + rr[None, :] * nm[1]
    mp = map_coordinates(mask.astype(np.float32), [py.ravel(), px.ravel()], order=1, mode="constant").reshape(px.shape)
    cnt = (mp > 0.5).sum(1)
    ok = cnt >= 2
    return S[ok], cnt[ok] * 0.25, phi


def mask_width_profile_loop(mask):
    cx, cy, phi, Lpx, Wpx = orientation(mask)
    ax = np.array([np.cos(phi), np.sin(phi)])
    nm = np.array([-ax[1], ax[0]])
    half_L = 0.5 * Lpx
    rr = np.arange(-(0.5 * Wpx + 14), 0.5 * Wpx + 14, 0.25)
    out_s, out_w = [], []
    for s in np.arange(-0.80 * half_L, 0.80 * half_L + 1e-6, 1.0):
        px = cx + s * ax[0] + rr * nm[0]
        py = cy + s * ax[1] + rr * nm[1]
        mp = map_coordinates(mask.astype(np.float32), [py, px], order=1, mode="constant")
        if (mp > 0.5).sum() < 2:
            continue
        out_s.append(s)
        out_w.append((mp > 0.5).sum() * 0.25)
    return np.asarray(out_s), np.asarray(out_w), phi


def fuse(d, s, uniform=False):
    d, s = np.asarray(d, float), np.asarray(s, float)
    ok = np.isfinite(d) & np.isfinite(s)
    d, s = d[ok], s[ok]
    if len(d) == 0:
        return np.nan, np.nan
    w = np.ones_like(s) if uniform else 1.0 / s ** 2
    db = np.sum(w * d) / np.sum(w)
    var_in = 1.0 / np.sum(1.0 / s ** 2)
    if len(d) > 1:
        var_bt = np.sum(w * (d - db) ** 2) / np.sum(w) / (len(d) - 1)
    else:
        var_bt = 0.0
    return db, np.sqrt(var_in + var_bt)


def grade_probs(dbar, sbar, thr, gamma=1.0):
    from scipy.stats import norm
    edges = np.concatenate([[-np.inf], thr, [np.inf]])
    cdf = norm.cdf((edges - dbar) / (gamma * sbar))
    return np.diff(cdf)
