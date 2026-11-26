import numpy as np, glob, json, os
from scipy.stats import norm, wilcoxon

from measure import fuse
from sim import SETTINGS

RES = "res"
Z90 = norm.ppf(0.95)
TAU = 0.80  # 1 - c_r/c_e with c_r/c_e = 0.20


def gradeof(d, thr):
    return np.searchsorted(np.asarray(thr), d)


def fit_cal(est, gt):
    from scipy.stats import siegelslopes
    ok = np.isfinite(est)
    a, b = siegelslopes(gt[ok], est[ok])
    res = gt - (a * est + b)
    mad = np.nanmedian(np.abs(res - np.nanmedian(res))) * 1.4826
    keep = ok & (np.abs(res) < 3 * mad + 1e-9)
    a, b = np.polyfit(est[keep], gt[keep], 1)
    return a, b


def fused(d, s, uniform=False, between=True, T=None):
    out_d, out_s = [], []
    for i in range(len(d)):
        di, si = d[i], s[i]
        if T is not None:
            di, si = di[2:3] if T == 1 else di[:T], si[2:3] if T == 1 else si[:T]
        if not between:
            ok = np.isfinite(di) & np.isfinite(si)
            w = 1 / si[ok] ** 2
            out_d.append(np.sum(w * di[ok]) / np.sum(w)); out_s.append(np.sqrt(1 / np.sum(w)))
        else:
            a, b = fuse(di, si, uniform=uniform); out_d.append(a); out_s.append(b)
    return np.array(out_d), np.array(out_s)


def decide(dt, st, gamma, thr, flag=None, tau=TAU):
    edges = np.concatenate([[-np.inf], thr, [np.inf]])
    P = np.diff(norm.cdf((edges[None, :] - dt[:, None]) / (gamma * st[:, None])), axis=1)
    g = P.argmax(1); conf = P.max(1)
    acc = conf >= tau
    if flag is not None:
        acc &= ~flag.astype(bool)
    return g, conf, acc


def macro_f1(y, p, k=4):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return np.mean(f)


def evaluate(S, seed, cnnp):
    cal = np.load(f"{RES}/{S}_{seed}_cal.npz"); te = np.load(f"{RES}/{S}_{seed}_test.npz")
    thr = np.array(SETTINGS[S]["thr"])
    out = {}
    raw = {}
    for nm, src in [("bbox", "bbox"), ("ell", "ell"), ("ell_mf", "ell_mf")]:
        raw[nm] = (cal[src], te[src])
    if cnnp is not None:
        pc, pt = cnnp[f"{S}_{seed}_cal"], cnnp[f"{S}_{seed}_test"]
        raw["cnn"] = (pc[:, 2], pt[:, 2]); raw["cnn_mf"] = (pc.mean(1), pt.mean(1))
    # proposed and ablations: (name, d-key, s-key, kwargs)
    prop_variants = {
        "prop": ("full", {}), "nobg": ("nobg", {}), "nosub": ("nosub", {}),
        "single": ("full", {"T": 1}), "uniform": ("full", {"uniform": True}),
        "nobetween": ("full", {"between": False}),
    }
    sig = {}
    for nm, (k, kw) in prop_variants.items():
        dc, sc = fused(cal[k + "_d"], cal[k + "_s"], **kw)
        dtt, stt = fused(te[k + "_d"], te[k + "_s"], **kw)
        raw[nm] = (dc, dtt); sig[nm] = (sc, stt)
    gt_c, gt_t = cal["D"], te["D"]
    yt = gradeof(gt_t, thr)
    for nm, (ec, et) in raw.items():
        a, b = fit_cal(ec, gt_c)
        pt = a * et + b
        pt = np.where(np.isfinite(pt), pt, np.nanmedian(pt))
        err = pt - gt_t
        g = gradeof(pt, thr)
        r = dict(mae=np.mean(np.abs(err)), rmse=np.sqrt(np.mean(err ** 2)), p95=np.quantile(np.abs(err), 0.95),
                 acc=np.mean(g == yt), f1=macro_f1(yt, g), abs_err=np.abs(err), correct=(g == yt), pred=pt)
        if nm in sig:
            sc, st = sig[nm]
            pc = a * raw[nm][0] + b
            ratio = np.abs(pc - gt_c) / (abs(a) * sc)
            ratio = ratio[np.isfinite(ratio) & ~cal["flag"].astype(bool)]
            gamma = np.quantile(ratio, 0.90) / Z90
            stt = abs(a) * st
            for gname, gm in [("", gamma), ("_g1", 1.0)]:
                cov = np.mean((np.abs(err) <= Z90 * gm * stt)[~te["flag"].astype(bool)])
                gg, conf, acc = decide(pt, stt, gm, thr, te["flag"])
                r["cov" + gname] = cov
                r["defer" + gname] = 1 - acc.mean()
                r["acc_acc" + gname] = np.mean(gg[acc] == yt[acc])
            r["gamma"] = gamma
            r["conf"] = decide(pt, stt, gamma, thr)[1]
            r["sig"] = stt
            if nm == "prop":
                # second pass for deferred cocoons: fuse first and second pass frames
                gg, conf, acc = decide(pt, stt, gamma, thr, te["flag"])
                final = gg.copy(); fpred = pt.copy()
                for i in np.nonzero(~acc)[0]:
                    d2 = te["p2_d"][i]; s2 = te["p2_s"][i]
                    if te["flag"][i]:
                        dd, ss = fuse(d2, s2)
                    else:
                        dd, ss = fuse(np.concatenate([te["full_d"][i], d2]), np.concatenate([te["full_s"][i], s2]))
                    final[i] = gradeof(a * dd + b, thr); fpred[i] = a * dd + b
                r["final_acc"] = np.mean(final == yt)
                r["final_mae"] = np.mean(np.abs(fpred - gt_t))
                r["final_correct"] = final == yt
                r["accept_mask"] = acc
        out[nm] = r
    out["_yt"] = yt; out["_touch"] = te["touch"]; out["_stained"] = te["stained"]; out["_flag"] = te["flag"]
    out["_gt"] = gt_t; out["_thr"] = thr
    return out


if __name__ == "__main__":
    allr = {}
    for S in "ABC":
        for seed in range(5):
            fn = f"{RES}/cnn_pred_{seed}.npz"
            cnnp = np.load(fn) if os.path.exists(fn) else None
            if not os.path.exists(f"{RES}/{S}_{seed}_test.npz"):
                continue
            allr[(S, seed)] = evaluate(S, seed, cnnp)
    import pickle
    pickle.dump(allr, open(f"{RES}/allr.pkl", "wb"))
    methods = [m for m in ["bbox", "ell", "ell_mf", "cnn", "cnn_mf", "prop", "nobg", "nosub", "single", "uniform", "nobetween"]
               if any(m in v for v in allr.values())]
    for S in "ABC":
        ks = [k for k in allr if k[0] == S]
        if not ks: continue
        print(f"== Setting {S}  seeds={len(ks)}")
        for m in methods:
            if m not in allr[ks[0]]: continue
            row = {q: [allr[k][m][q] for k in ks] for q in ["mae", "rmse", "p95", "acc", "f1"]}
            s = "  ".join(f"{q} {np.mean(v):.3f}±{np.std(v, ddof=1) if len(v)>1 else 0:.3f}" for q, v in row.items())
            extra = ""
            if "cov" in allr[ks[0]][m]:
                for q in ["cov", "cov_g1", "defer", "acc_acc", "gamma"] + (["final_acc"] if m == "prop" else []):
                    v = [allr[k][m][q] for k in ks]; extra += f" {q} {np.mean(v):.3f}±{np.std(v, ddof=1) if len(v)>1 else 0:.3f}"
            print(f"  {m:9s} {s}{extra}")
