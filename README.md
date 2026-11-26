# Uncertainty-calibrated diameter sorting of silkworm cocoons

Code for the paper "AI-Enabled Automated Conveyor System for Diameter-Based Silkworm Cocoon Sorting".
All files sit in one folder; run the commands from inside it.

## Files

| File | Purpose |
|---|---|
| `sim.py` | Physically parameterised renderer of cocoons on a roller conveyor (conditions A, B, C) |
| `measure.py` | Segmentation, sub-pixel edge profiling, per-frame diameter and uncertainty, fusion, baselines |
| `fastprof.py` | Vectorised normal-profile edge localisation used by `measure.py` |
| `run_main.py` | Generates calibration, test, training and blur-sweep sets and runs all classical estimators |
| `cnn.py` | Residual CNN regression baseline (JAX/Flax): `train <seed>` and `predict <seed>` |
| `analyze.py` | Calibration, conformal scale, reject rule, recirculation pass and per-run metrics |
| `final_stats.py` | Aggregation over seeds, Wilcoxon / McNemar tests with Holm correction, ablation, sweep, risk-coverage |
| `cnn_latency.py` | CNN inference time per cocoon |
| `fig1.py`, `fig2.py`, `fig3.py` | Figures 1-3 of the paper |

## Reproduce

```bash
pip install -r requirements.txt
python run_main.py train      # CNN training data (condition A)
python run_main.py main       # 5 seeds x 3 conditions, 200 calibration + 600 test cocoons each
python run_main.py sweep      # blur sweep, condition A, 3 seeds
python run_main.py timing     # per-cocoon latency
for s in 0 1 2 3 4; do python cnn.py train $s; python cnn.py predict $s; done
python cnn_latency.py         # CNN inference time
python final_stats.py         # writes res/V.json with every number reported in the paper
python fig1.py; python fig2.py; python fig3.py
```

Seeds are fixed inside the scripts, so the numbers in `res/V.json` match the paper.
Runtime is about two hours on a two-core CPU; no GPU is needed.
