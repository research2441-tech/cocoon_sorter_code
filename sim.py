"""Physically parameterised renderer for cocoons on a roller conveyor.

Each cocoon is a body of revolution with a slightly elliptical cross-section.
Rollers turn the cocoon about its long axis between frames, so the top-view
width changes from frame to frame. The graded ("caliper") diameter is the mean
of the two cross-section axes at the widest station.
"""
import numpy as np
import cv2

KAPPA = 0.25          # mm per pixel at the belt plane
WIN = 192             # crop window (px)
SS = 3                # supersampling factor
T_FRAMES = 5

SETTINGS = {
    # bivoltine, peanut-shaped, white
    "A": dict(mu=20.0, sd=1.3, lo=16.0, hi=24.0, ratio=(1.55, 1.85), waist=(0.04, 0.14),
              ecc=(0.90, 1.0), Ic=205.0, Ib=62.0, noise=3.0, blur=(2.4, 3.6), floss=(10, 30),
              stain_p=0.10, touch_p=0.06, illum=0.18, thr=(18.5, 20.0, 21.5)),
    # multivoltine, spindle-shaped, yellow-green (lower contrast), heavier floss
    "B": dict(mu=15.3, sd=1.1, lo=12.5, hi=18.5, ratio=(1.45, 1.80), waist=(0.0, 0.03),
              ecc=(0.90, 1.0), Ic=150.0, Ib=66.0, noise=3.5, blur=(2.4, 3.6), floss=(30, 60),
              stain_p=0.12, touch_p=0.06, illum=0.18, thr=(14.0, 15.3, 16.6)),
    # bivoltine at high belt speed and dim light
    "C": dict(mu=20.0, sd=1.3, lo=16.0, hi=24.0, ratio=(1.55, 1.85), waist=(0.04, 0.14),
              ecc=(0.90, 1.0), Ic=150.0, Ib=55.0, noise=7.0, blur=(7.0, 10.0), floss=(10, 30),
              stain_p=0.10, touch_p=0.06, illum=0.25, thr=(18.5, 20.0, 21.5)),
}


def half_width_profile(u, L, Dmax, waist):
    """Half-width (mm) along the long axis u in [-L/2, L/2]."""
    x = np.clip(2.0 * u / L, -1.0, 1.0)
    base = 0.5 * Dmax * np.power(np.clip(1.0 - x ** 2, 0, 1), 0.5)
    pinch = 1.0 - waist * np.exp(-(x / 0.28) ** 2)
    lobe = 1.0 + waist * 0.55 * np.exp(-((np.abs(x) - 0.48) / 0.22) ** 2)
    return base * pinch * lobe


def sample_cocoon(rng, cfg):
    D = float(np.clip(rng.normal(cfg["mu"], cfg["sd"]), cfg["lo"], cfg["hi"]))
    e = rng.uniform(*cfg["ecc"])
    L = D * rng.uniform(*cfg["ratio"])
    waist = rng.uniform(*cfg["waist"])
    # Dmax chosen so that the mean of the two section axes at the widest station equals D
    u = np.linspace(-L / 2, L / 2, 2001)
    prof_unit = half_width_profile(u, L, 1.0, waist)
    peak = 2.0 * prof_unit.max()
    Dmax = D / (peak * (1.0 + e) / 2.0)
    return dict(D=D, e=e, L=L, waist=waist, Dmax=Dmax,
                yaw=rng.uniform(0, np.pi), roll0=rng.uniform(0, np.pi),
                droll=np.deg2rad(rng.normal(36, 8)),
                stained=rng.random() < cfg["stain_p"], touch=rng.random() < cfg["touch_p"],
                floss_n=int(rng.integers(*cfg["floss"])),
                blur=rng.uniform(*cfg["blur"]), seed=int(rng.integers(1 << 30)))


def _grid():
    n = WIN * SS
    c = (np.arange(n) + 0.5) / SS - WIN / 2.0
    X, Y = np.meshgrid(c * KAPPA, c * KAPPA)   # mm, centred
    return X, Y


_X, _Y = _grid()


def _body(X, Y, cx, cy, yaw, L, Dmax, waist, factor):
    ca, sa = np.cos(yaw), np.sin(yaw)
    u = (X - cx) * ca + (Y - cy) * sa
    v = -(X - cx) * sa + (Y - cy) * ca
    hw = half_width_profile(u, L, Dmax, waist) * factor
    inside = (np.abs(u) < L / 2) & (np.abs(v) < hw)
    rel = np.where(hw > 1e-6, np.abs(v) / np.maximum(hw, 1e-6), 1.0)
    shade = 0.80 + 0.20 * np.sqrt(np.clip(1 - rel ** 2, 0, 1))   # limb darkening
    return inside, shade, u, v


def belt_pool(rng_bg, cfg, k=12):
    """Pool of belt textures; the belt moves, so texture differs per frame."""
    n = WIN * SS
    pool = []
    for _ in range(k):
        tex = cv2.GaussianBlur(rng_bg.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 4.0)
        pool.append(cfg["Ib"] + tex / (tex.std() + 1e-6) * 4.0)
    gx = np.linspace(-1, 1, n)[None, :]
    gy = np.linspace(-1, 1, n)[:, None]
    illum = 1.0 + cfg["illum"] * (0.6 * gx + 0.4 * gy) - 0.10 * (gx ** 2 + gy ** 2)
    return pool, illum.astype(np.float32)


def pick_belt(pool, rng):
    b = pool[int(rng.integers(len(pool)))]
    return np.roll(b, int(rng.integers(b.shape[1])), axis=1)


def render_frame(c, t, cfg, pool, illum, rng):
    """Render frame t of cocoon c. Returns uint8 WIN x WIN image."""
    X, Y = _X, _Y
    roll = c["roll0"] + t * c["droll"]
    factor = np.sqrt(np.cos(roll) ** 2 + (c["e"] * np.sin(roll)) ** 2)
    yaw = c["yaw"] + np.deg2rad(rng.normal(0, 2.5))
    jx, jy = rng.normal(0, 0.4, 2)
    img = pick_belt(pool, rng).copy()
    # shadow (light from upper-left)
    sh_in, _, _, _ = _body(X, Y, jx + 1.2, jy + 1.0, yaw, c["L"], c["Dmax"], c["waist"], factor)
    img = np.where(sh_in, img * 0.72, img)
    inside, shade, u, v = _body(X, Y, jx, jy, yaw, c["L"], c["Dmax"], c["waist"], factor)
    lr = np.random.default_rng(c["seed"])
    grain = cv2.GaussianBlur(lr.normal(0, 1, X.shape).astype(np.float32), (0, 0), 1.5) * 9.0
    coc = cfg["Ic"] * shade + grain
    if c["stained"]:
        sm = np.zeros(X.shape, np.float32)
        for _ in range(lr.integers(1, 4)):
            a = lr.uniform(-0.3, 0.3) * c["L"]
            b = lr.uniform(-0.25, 0.25) * c["Dmax"]
            r = lr.uniform(1.5, 4.0)
            sm += np.exp(-(((u - a) ** 2 + (v - b) ** 2) / (2 * r ** 2)))
        coc = coc * (1 - 0.45 * np.clip(sm, 0, 1))
    img = np.where(inside, coc, img)
    # neighbouring cocoon touching the crop edge
    if c["touch"]:
        ang = lr.uniform(0, 2 * np.pi)
        dist = 0.5 * c["Dmax"] + 0.5 * 0.9 * c["Dmax"] + lr.uniform(-1.0, 0.6)
        nx, ny = dist * np.cos(ang + c["yaw"] + np.pi / 2), dist * np.sin(ang + c["yaw"] + np.pi / 2)
        n_in, n_sh, _, _ = _body(X, Y, jx + nx, jy + ny, c["yaw"] + lr.uniform(-0.5, 0.5),
                                 c["L"] * 0.95, c["Dmax"] * 0.9, c["waist"], 1.0)
        img = np.where(n_in & ~inside, cfg["Ic"] * n_sh * 0.98, img)
    # floss: faint thin fibres crossing the silhouette boundary
    fl = np.zeros(X.shape, np.float32)
    n = WIN * SS
    for _ in range(c["floss_n"]):
        a = lr.uniform(-0.5, 0.5) * c["L"]
        side = lr.choice([-1, 1])
        hw = half_width_profile(np.array([a]), c["L"], c["Dmax"], c["waist"])[0] * factor
        p0 = np.array([a, side * hw * lr.uniform(0.85, 1.0)])
        direction = lr.uniform(-1, 1)
        ln = lr.uniform(1.0, 3.5)
        p1 = p0 + np.array([direction * ln, side * ln * lr.uniform(0.3, 1.0)])
        pts = []
        for p in (p0, p1):
            ca, sa = np.cos(yaw), np.sin(yaw)
            xm = p[0] * ca - p[1] * sa + jx
            ym = p[0] * sa + p[1] * ca + jy
            pts.append((int((xm / KAPPA + WIN / 2) * SS), int((ym / KAPPA + WIN / 2) * SS)))
        cv2.line(fl, pts[0], pts[1], float(lr.uniform(0.25, 0.55)), 1, cv2.LINE_AA)
    img = img * (1 - fl) + cfg["Ic"] * 0.9 * fl
    img = img * illum
    # downsample (area integration over the pixel)
    small = cv2.resize(img.astype(np.float32), (WIN, WIN), interpolation=cv2.INTER_AREA)
    # motion blur along the belt (x) direction
    Lb = c["blur"]
    k = int(np.ceil(Lb)) | 1
    k = max(k, 3)
    ker = np.zeros((1, k + 2), np.float32)
    xs = np.arange(k + 2) - (k + 1) / 2.0
    ker[0] = np.clip(Lb / 2.0 + 0.5 - np.abs(xs), 0, 1)
    ker /= ker.sum()
    small = cv2.filter2D(small, -1, ker, borderType=cv2.BORDER_REFLECT)
    small = small + rng.normal(0, cfg["noise"], small.shape)
    return np.clip(small, 0, 255).astype(np.uint8)


def render_background(cfg, pool, illum, rng, n=15):
    """Empty-belt frames captured at start-up; their median models the static illumination."""
    frames = []
    for _ in range(n):
        b = pick_belt(pool, rng)
        small = cv2.resize((b * illum).astype(np.float32), (WIN, WIN), interpolation=cv2.INTER_AREA)
        frames.append(small + rng.normal(0, cfg["noise"], small.shape))
    return np.median(np.stack(frames), 0).astype(np.float32)


def grade(d, thr):
    return int(np.searchsorted(np.asarray(thr), d))
