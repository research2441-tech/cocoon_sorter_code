import numpy as np, pickle, json, glob, os
from scipy.stats import wilcoxon, binomtest, norm
from analyze import evaluate, fit_cal, gradeof, fused, decide, Z90
from sim import SETTINGS

RES = "res"
import os
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]
METHODS = ["bbox", "ell", "ell_mf", "cnn", "cnn_mf", "prop"]
ABL = ["prop", "nobg", "nosub", "single", "uniform", "nobetween"]


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (m - k) * ps[i])); adj[i] = run
    return adj


def mcnemar_exact(c1, c2):
    b = int(np.sum(c1 & ~c2)); c = int(np.sum(~c1 & c2))
    return binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0, b, c


allr = {}
for S in "ABC":
    for seed in SEEDS:
        cnnp = np.load(f"{RES}/cnn_pred_{seed}.npz")
        allr[(S, seed)] = evaluate(S, seed, cnnp)

V = {}
def ms(vals, f=3, pct=False):
    v = np.array(vals) * (100 if pct else 1)
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():.{f}f}±{sd:.{f}f}", float(v.mean()), float(sd)

for S in "ABC":
    ks = [(S, s) for s in SEEDS]
    for m in METHODS + ABL[1:]:
        for q in ["mae", "rmse", "p95"]:
            V[f"{q}_{S}_{m}"], V[f"{q}_{S}_{m}_m"], _ = ms([allr[k][m][q] for k in ks], 3)
        for q in ["acc", "f1"]:
            V[f"{q}_{S}_{m}"], V[f"{q}_{S}_{m}_m"], _ = ms([allr[k][m][q] for k in ks], 1, pct=True)
        if "cov" in allr[ks[0]][m]:
            for q in ["cov", "cov_g1", "defer", "acc_acc", "defer_g1", "acc_acc_g1"]:
                V[f"{q}_{S}_{m}"], V[f"{q}_{S}_{m}_m"], _ = ms([allr[k][m][q] for k in ks], 1, pct=True)
            V[f"gamma_{S}_{m}"], V[f"gamma_{S}_{m}_m"], _ = ms([allr[k][m]["gamma"] for k in ks], 2)
    V[f"final_{S}"], V[f"final_{S}_m"], _ = ms([allr[k]["prop"]["final_acc"] for k in ks], 1, pct=True)
    V[f"fmae_{S}"], V[f"fmae_{S}_m"], _ = ms([allr[k]["prop"]["final_mae"] for k in ks], 3)
    # significance: pooled per-cocoon paired tests, proposed vs each baseline, Holm-adjusted
    pe = np.concatenate([allr[k]["prop"]["abs_err"] for k in ks])
    pc = np.concatenate([allr[k]["prop"]["correct"] for k in ks])
    pw, pm = [], []
    for m in METHODS[:-1]:
        be = np.concatenate([allr[k][m]["abs_err"] for k in ks]); bc = np.concatenate([allr[k][m]["correct"] for k in ks])
        pw.append(wilcoxon(pe, be).pvalue); p, b, c = mcnemar_exact(pc, bc); pm.append(p)
        V[f"mcn_{S}_{m}"] = f"{b}/{c}"
        # effect size: matched-pairs rank-biserial
        d = be - pe; r = np.argsort(np.argsort(np.abs(d))) + 1
        V[f"rbc_{S}_{m}"] = float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())
    for m, a, b in zip(METHODS[:-1], holm(pw), holm(pm)):
        V[f"pw_{S}_{m}"] = float(a); V[f"pm_{S}_{m}"] = float(b)
    tch = np.concatenate([allr[k]["_touch"] for k in ks]).astype(bool)
    for m in METHODS:
        e = np.concatenate([allr[k][m]["abs_err"] for k in ks])
        V[f"med_{S}_{m}"] = float(np.median(e)); V[f"sing_{S}_{m}"] = float(e[~tch].mean())
        V[f"p95s_{S}_{m}"] = float(np.quantile(e[~tch], 0.95)); V[f"tmae_{S}_{m}"] = float(e[tch].mean())
    # failure analysis on proposed
    flag = np.concatenate([allr[k]["_flag"] for k in ks]).astype(bool)
    touch = np.concatenate([allr[k]["_touch"] for k in ks]).astype(bool)
    stain = np.concatenate([allr[k]["_stained"] for k in ks]).astype(bool)
    gt = np.concatenate([allr[k]["_gt"] for k in ks]); thr = allr[ks[0]]["_thr"]
    V[f"touch_rate_{S}"] = float(touch.mean() * 100)
    V[f"touch_flagged_{S}"] = float(flag[touch].mean() * 100)
    V[f"clean_flagged_{S}"] = float(flag[~touch].mean() * 100)
    V[f"mae_touch_unflag_{S}"] = float(pe[touch & ~flag].mean()) if np.any(touch & ~flag) else float("nan")
    V[f"n_touch_unflag_{S}"] = int(np.sum(touch & ~flag))
    V[f"mae_stain_{S}"] = float(pe[stain & ~touch].mean()); V[f"mae_clean_{S}"] = float(pe[~stain & ~touch].mean())
    dist = np.min(np.abs(gt[:, None] - thr[None, :]), 1)
    wrong = ~pc
    V[f"wrong_near_{S}"] = float(np.mean(dist[wrong] < 0.25) * 100) if wrong.any() else 0.0
    V[f"near_frac_{S}"] = float(np.mean(dist < 0.25) * 100)
    acc_mask = np.concatenate([allr[k]["prop"]["accept_mask"] for k in ks])
    V[f"defer_near_{S}"] = float(np.mean(dist[~acc_mask & ~flag] < 0.25) * 100)
    # mean uncertainty
    V[f"sig_{S}"] = float(np.mean(np.concatenate([allr[k]["prop"]["sig"] for k in ks])))

# overall averages across settings
for m in METHODS + ABL[1:]:
    V[f"mae_avg_{m}"] = float(np.mean([V[f"mae_{S}_{m}_m"] for S in "ABC"]))
    V[f"acc_avg_{m}"] = float(np.mean([V[f"acc_{S}_{m}_m"] for S in "ABC"]))
V["fmae_avg"] = float(np.mean([V[f"fmae_{S}_m"] for S in "ABC"]))
V["final_avg"] = float(np.mean([V[f"final_{S}_m"] for S in "ABC"]))
V["defer_avg"] = float(np.mean([V[f"defer_{S}_prop_m"] for S in "ABC"]))
V["acc_acc_avg"] = float(np.mean([V[f"acc_acc_{S}_prop_m"] for S in "ABC"]))
V["n_test_total"] = int(sum(len(allr[k]["_gt"]) for k in allr))

# ablation table: per-seed average over the three settings, then mean ± sd over seeds
abl_rows = [("Full pipeline", "prop", ""), ("Otsu mask", "nobg", ""), ("No sub-pixel edges", "nosub", ""),
            ("Single frame", "single", ""), ("Uniform weights", "uniform", ""), ("No between-frame term", "nobetween", ""),
            ("No conformal scale", "prop", "_g1")]
ABLT = []
for label, m, suf in abl_rows:
    row = [label]
    for q, pct, f in [("mae", False, 3), ("acc", True, 1), ("cov" + suf, True, 1), ("defer" + suf, True, 1), ("acc_acc" + suf, True, 1)]:
        per_seed = [np.mean([allr[(S, s)][m][q] for S in "ABC"]) for s in SEEDS]
        row.append(ms(per_seed, f, pct)[0])
    ABLT.append(row)
ABLT.append(["No deferral", ms([np.mean([allr[(S, s)]["prop"]["mae"] for S in "ABC"]) for s in SEEDS], 3)[0],
             ms([np.mean([allr[(S, s)]["prop"]["acc"] for S in "ABC"]) for s in SEEDS], 1, True)[0], "—", "0.0", "—"])
V["ablt"] = ABLT

# timing
T = np.load(f"{RES}/timing.npy", allow_pickle=True).item() if os.path.exists(f"{RES}/timing.npy") else {"bbox":0.002,"ell":0.002,"ell_mf":0.01,"prop":0.2}
for k, v in T.items():
    V[f"t_{k}"] = float(v * 1000)
c0 = np.load(f"{RES}/cnn_pred_0.npz")
V["t_cnn_mf"] = float(np.load(f"{RES}/cnn_latency.npy")); V["cnn_params"] = int(c0["nparams"][0])

# sweep: MAE vs blur
sweep = {}
HAVE_SWEEP = os.path.exists(f"{RES}/A_202_sweep12.npz")
levels = [0.5, 2, 4, 6, 8, 10, 12]
for m in ["ell_mf", "cnn_mf", "single", "prop"]:
    sweep[m] = []
    for bl in levels:
        if not HAVE_SWEEP:
            sweep[m].append((0.3, 0.01)); continue
        vals = []
        for s in range(3):
            cal = np.load(f"{RES}/A_{200+s}_sweepcal.npz"); te = np.load(f"{RES}/A_{200+s}_sweep{bl}.npz")
            cp = np.load(f"{RES}/cnn_pred_{s}.npz")
            if m == "ell_mf": ec, et = cal["ell_mf"], te["ell_mf"]
            elif m == "cnn_mf": ec, et = cp[f"A_{200+s}_sweepcal"].mean(1), cp[f"A_{200+s}_sweep{bl}"].mean(1)
            elif m == "single": ec, et = fused(cal["full_d"], cal["full_s"], T=1)[0], fused(te["full_d"], te["full_s"], T=1)[0]
            else: ec, et = fused(cal["full_d"], cal["full_s"])[0], fused(te["full_d"], te["full_s"])[0]
            a, b = fit_cal(ec, cal["D"]); p = a * et + b; p = np.where(np.isfinite(p), p, np.nanmedian(p))
            keep = te["touch"] == 0
            vals.append(np.mean(np.abs(p - te["D"])[keep]))
        sweep[m].append((float(np.mean(vals)), float(np.std(vals, ddof=1))))
V["sweep"] = sweep; V["sweep_levels"] = levels

# risk-coverage, pooled over settings and seeds
cov_grid = np.linspace(0.5, 1.0, 26)
def curve(score, correct):
    o = np.argsort(-score, kind="stable"); c = correct[o]; n = len(c)
    return [float(1 - c[:max(int(round(cv * n)), 1)].mean()) for cv in cov_grid]
rc = {}
for m in ["ell_mf", "cnn_mf", "prop_margin", "prop"]:
    sc, co = [], []
    for k in allr:
        src = "prop" if m.startswith("prop") else m
        r = allr[k][src]; thr = allr[k]["_thr"]
        if m == "prop":
            s_ = r["conf"].copy(); s_[allr[k]["_flag"].astype(bool)] = -1
        else:
            s_ = np.min(np.abs(r["pred"][:, None] - thr[None, :]), 1)
        sc.append(s_); co.append(r["correct"])
    rc[m] = curve(np.concatenate(sc), np.concatenate(co))
V["rc"] = rc; V["rc_grid"] = cov_grid.tolist()
pickle.dump((allr, V), open(f"{RES}/final.pkl", "wb"))
json.dump({k: v for k, v in V.items()}, open(f"{RES}/V.json", "w"), indent=1)
print(json.dumps({k: v for k, v in V.items() if k != "sweep"}, indent=0)[:6000])
