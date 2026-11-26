import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 7, "mathtext.fontset": "stix", "axes.linewidth": 0.5})
V = json.load(open("res/V.json"))
BLUE, ORG, AQ, GR = "#257de0", "#f47230", "#00b894", "#666666"
sty = {"ell_mf": ("Ellipse, 5-frame median", GR, "s", "--"), "cnn_mf": ("CNN, 5-frame mean", AQ, "^", "-."),
       "single": ("Proposed, single frame", BLUE, "o", ":"), "prop": ("Proposed, fused", ORG, "D", "-"),
       "prop_margin": ("Proposed, margin only", BLUE, "o", ":")}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.45, 1.75), dpi=600)
lv = np.array(V["sweep_levels"]); speed = lv / 6.0  # l_b = v*tau_e/kappa with tau_e = 1.5 ms, kappa = 0.25 mm
for m in ["ell_mf", "cnn_mf", "single", "prop"]:
    mu = np.array([x[0] for x in V["sweep"][m]]); sd = np.array([x[1] for x in V["sweep"][m]])
    lab, c, mk, ls = sty[m]
    a1.errorbar(speed, mu, yerr=sd, color=c, marker=mk, ms=2.6, lw=0.9, ls=ls, capsize=1.5, elinewidth=0.6, label=lab)
a1.set_xlabel("belt speed (m/s)", labelpad=1); a1.set_ylabel("MAE (mm)", labelpad=1)
a1.set_title("(a) blur stress, condition A", fontsize=7, pad=2)
a1.set_ylim(bottom=0)
g = np.array(V["rc_grid"]) * 100
for m in ["ell_mf", "cnn_mf", "prop_margin", "prop"]:
    lab, c, mk, ls = sty[m]
    a2.plot(g, np.array(V["rc"][m]) * 100, color=c, lw=0.9, ls=ls, label=lab)
a2.set_xlabel("cocoons graded (%)", labelpad=1); a2.set_ylabel("grading error (%)", labelpad=1)
a2.set_title("(b) risk vs. coverage", fontsize=7, pad=2)
a2.set_ylim(bottom=0)
for a in (a1, a2):
    a.tick_params(labelsize=6, length=2, pad=1)
    for sp in ["top", "right"]: a.spines[sp].set_visible(False)
    a.grid(color="#e6e6e6", lw=0.4)
h1, l1 = a1.get_legend_handles_labels()
h2, l2 = a2.get_legend_handles_labels()
fig.legend(h1 + [h2[2]], l1 + [l2[2]], loc="lower center", ncol=3, fontsize=5.8, frameon=False, bbox_to_anchor=(0.5, -0.02),
           handlelength=2.2, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.2)
plt.savefig("figs/fig3.png", dpi=600, bbox_inches="tight", pad_inches=0.01)
