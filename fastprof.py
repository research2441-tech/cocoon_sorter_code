import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter1d
from measure import orientation, _parab

def subpixel_width_profile_fast(dimg, mask, step=1.0):
    cx, cy, phi, Lpx, Wpx = orientation(mask)
    ax = np.array([np.cos(phi), np.sin(phi)]); nm = np.array([-ax[1], ax[0]])
    half_L = 0.5 * Lpx
    S = np.arange(-0.80 * half_L, 0.80 * half_L + 1e-6, step)
    R = 0.5 * Wpx + 14.0
    rr = np.arange(-R, R + 1e-6, 0.25)
    px = cx + S[:, None] * ax[0] + rr[None, :] * nm[0]
    py = cy + S[:, None] * ax[1] + rr[None, :] * nm[1]
    prof = map_coordinates(dimg, [py.ravel(), px.ravel()], order=1, mode="nearest").reshape(px.shape)
    mprof = map_coordinates(mask.astype(np.float32), [py.ravel(), px.ravel()], order=1, mode="constant").reshape(px.shape)
    ins = mprof > 0.5
    has = ins.any(1)
    g = gaussian_filter1d(prof, 3.0, order=1, axis=1)
    n = len(rr); idx = np.arange(n)[None, :]
    i0 = np.argmax(ins, 1); i1 = n - 1 - np.argmax(ins[:, ::-1], 1)
    win = 24
    a0 = np.maximum(i0 - win, 1); a1 = np.minimum(i0 + win, n - 2)
    b0 = np.maximum(i1 - win, 1); b1 = np.minimum(i1 + win, n - 2)
    ok = has & (a1 > a0) & (b1 > b0)
    ga = np.where((idx >= a0[:, None]) & (idx < a1[:, None]), g, -np.inf)
    gb = np.where((idx >= b0[:, None]) & (idx < b1[:, None]), g, np.inf)
    ia = np.argmax(ga, 1); ib = np.argmin(gb, 1)
    rows = np.arange(len(S))
    def par(i):
        a, b, c = g[rows, i - 1], g[rows, i], g[rows, i + 1]
        den = a - 2 * b + c
        return np.where(np.abs(den) < 1e-9, 0.0, 0.5 * (a - c) / np.where(np.abs(den) < 1e-9, 1, den))
    ea = ia + par(np.clip(ia, 1, n - 2)); eb = ib + par(np.clip(ib, 1, n - 2))
    w = (eb - ea) * 0.25
    return S[ok], w[ok], phi
