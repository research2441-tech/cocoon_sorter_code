"""Generate data and run all classical/proposed estimators. Saves one npz per job."""
import sys, os, time
import numpy as np, cv2
from multiprocessing import Pool
from sim import *
from measure import *

OUT = "res"
os.makedirs(OUT, exist_ok=True); os.makedirs("figs", exist_ok=True)


def singulation_fault(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cc = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cc)
    sol = cv2.contourArea(cc) / max(cv2.contourArea(hull), 1)
    hi = cv2.convexHull(cc, returnPoints=False)
    try:
        dfc = cv2.convexityDefects(cc, hi)
        d1 = dfc.reshape(-1, 4)[:, 3].max() / 256.0 if dfc is not None else 0.0
    except cv2.error:
        d1 = 0.0
    _, _, _, Lp, Wp = orientation(mask)
    r = Lp / max(Wp, 1)
    return (sol < 0.955) or (r < 1.35) or (r > 2.0) or (d1 > 6.5)


def measure_all(frames, bg, blur):
    out = {}
    out["bbox"] = bbox_width(frames[2])
    out["ell"] = ellipse_width(frames[2])
    out["ell_mf"] = float(np.nanmedian([ellipse_width(f) for f in frames]))
    full, nobg, nosub, flags = [], [], [], []
    for f in frames:
        m, dimg = bg_mask(f, bg)
        flags.append(singulation_fault(m))
        full.append(frame_estimate(f, bg, blur))
        nobg.append(frame_estimate(f, bg, blur, use_bg=False))
        nosub.append(frame_estimate(f, bg, blur, use_subpix=False))
    out["full_d"] = np.array([x[0] for x in full]); out["full_s"] = np.array([x[1] for x in full])
    out["nobg_d"] = np.array([x[0] for x in nobg]); out["nobg_s"] = np.array([x[1] for x in nobg])
    out["nosub_d"] = np.array([x[0] for x in nosub]); out["nosub_s"] = np.array([x[1] for x in nosub])
    out["flag"] = int(np.sum(flags) >= 3)
    return out


def job(args):
    S, seed, split, n, blur_fix, second = args
    fn = f"{OUT}/{S}_{seed}_{split}.npz"
    if os.path.exists(fn):
        return fn
    cfg = dict(SETTINGS[S])
    rng = np.random.default_rng(1000 * seed + {"A": 1, "B": 2, "C": 3}[S] * 17 + sum(map(ord, split)) % 97)
    pool, illum = belt_pool(rng, cfg)
    bg = render_background(cfg, pool, illum, rng)
    rec = {}
    crops, crops2 = [], []
    t0 = time.time()
    for i in range(n):
        c = sample_cocoon(rng, cfg)
        if blur_fix is not None:
            c["blur"] = blur_fix
        frames = [render_frame(c, t, cfg, pool, illum, rng) for t in range(T_FRAMES)]
        r = measure_all(frames, bg, c["blur"])
        r.update(D=c["D"], touch=int(c["touch"]), stained=int(c["stained"]), blur=c["blur"])
        crops.append(np.stack([cv2.resize(f, (96, 96), interpolation=cv2.INTER_AREA) for f in frames]))
        if second:  # recirculation pass: re-singulated, new roll phase
            c2 = dict(c); c2["touch"] = False; c2["roll0"] = rng.uniform(0, np.pi)
            c2["yaw"] = rng.uniform(0, np.pi)
            fr2 = [render_frame(c2, t, cfg, pool, illum, rng) for t in range(T_FRAMES)]
            est = [frame_estimate(f, bg, c2["blur"]) for f in fr2]
            r["p2_d"] = np.array([x[0] for x in est]); r["p2_s"] = np.array([x[1] for x in est])
        for k, v in r.items():
            rec.setdefault(k, []).append(v)
    rec = {k: np.array(v) for k, v in rec.items()}
    rec["crops"] = np.array(crops, dtype=np.uint8)
    np.savez_compressed(fn, **rec)
    print(fn, "%.1fs" % (time.time() - t0), flush=True)
    return fn


def timing_probe(n=100):
    """Per-cocoon processing latency of each estimator on one core (render excluded)."""
    cfg = SETTINGS["A"]; rng = np.random.default_rng(7)
    pool, illum = belt_pool(rng, cfg); bg = render_background(cfg, pool, illum, rng)
    data = []
    for i in range(n):
        c = sample_cocoon(rng, cfg)
        data.append(([render_frame(c, t, cfg, pool, illum, rng) for t in range(T_FRAMES)], c["blur"]))
    T = {}
    t0 = time.perf_counter(); [bbox_width(f[2]) for f, _ in data]; T["bbox"] = (time.perf_counter() - t0) / n
    t0 = time.perf_counter(); [ellipse_width(f[2]) for f, _ in data]; T["ell"] = (time.perf_counter() - t0) / n
    t0 = time.perf_counter(); [[ellipse_width(x) for x in f] for f, _ in data]; T["ell_mf"] = (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    for f, b in data:
        est = [frame_estimate(x, bg, b) for x in f]
        for x in f:
            singulation_fault(bg_mask(x, bg)[0])
        fuse([e[0] for e in est], [e[1] for e in est])
    T["prop"] = (time.perf_counter() - t0) / n
    np.save(f"{OUT}/timing.npy", T)
    print(T)


if __name__ == "__main__":
    mode = sys.argv[1]
    jobs = []
    if mode == "main":
        for seed in range(5):
            for S in "ABC":
                jobs.append((S, seed, "cal", 200, None, False))
                jobs.append((S, seed, "test", 600, None, True))
    elif mode == "train":
        for k in range(8):
            jobs.append(("A", 100 + k, "train", 400, None, False))
    elif mode == "sweep":
        for seed in range(3):
            for bl in [0.5, 2, 4, 6, 8, 10, 12]:
                jobs.append(("A", 200 + seed, f"sweep{bl}", 150, bl, False))
            jobs.append(("A", 200 + seed, "sweepcal", 200, None, False))
    elif mode == "timing":
        timing_probe(); sys.exit()
    with Pool(2) as p:
        for fn in p.imap_unordered(job, jobs):
            pass
