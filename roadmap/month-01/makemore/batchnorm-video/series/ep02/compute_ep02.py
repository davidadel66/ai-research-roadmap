"""Compute all real PyTorch numbers & histograms for Episode 2 (Initialization & Kaiming Init).

Run with repo-root venv (from batchnorm-video/):
    /Users/v211476/davidrezkalla/code/ai-research-roadmap/.venv/bin/python series/ep02/compute_ep02.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

VD = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VD / "series" / "ep01"))
from makemore_data import load_splits  # noqa: E402

Xtr, Ytr, Xdev, Ydev, Xte, Yte = load_splits()

# 1. Baseline step-0 network (identical to Ep 1)
g = torch.Generator().manual_seed(42)
C = torch.randn((27, 10), generator=g)
W1 = torch.randn((30, 100), generator=g)
b1 = torch.randn(100, generator=g)
ix = torch.randint(0, Xtr.shape[0], (32,), generator=g)
emb = C[Xtr[ix]]
hpreact_raw = emb.view(32, 30) @ W1 + b1
h_raw = torch.tanh(hpreact_raw)

# Capture real wrong-view error
wrong_view_err = ""
try:
    _ = emb.view(-1, emb.shape[0]) @ W1
except RuntimeError as e:
    wrong_view_err = f"RuntimeError: {e}"

# 2. Fan-in scaling on the same layer: W1 / sqrt(30) (with b1 * 0.01 vs original b1)
W1_scaled = W1 / math.sqrt(30)
hpreact_sqrt = emb.view(32, 30) @ W1_scaled + b1
h_sqrt = torch.tanh(hpreact_sqrt)

hpreact_sqrt_b0 = emb.view(32, 30) @ W1_scaled
h_sqrt_b0 = torch.tanh(hpreact_sqrt_b0)

# 3. Sum of n random products experiment: n in [1, 4, 30, 100]
g_exp = torch.Generator().manual_seed(42)
sum_exp = {}
hist_edges = np.linspace(-15.0, 15.0, 61)
for n in (1, 4, 30, 100):
    xs = torch.randn((10000, n), generator=g_exp)
    ws = torch.randn((10000, n), generator=g_exp)
    s = (xs * ws).sum(dim=1).numpy()
    counts, _ = np.histogram(s, bins=hist_edges, density=True)
    sum_exp[str(n)] = {
        "n": n,
        "theory_std": round(math.sqrt(n), 2),
        "emp_std": round(float(s.std()), 2),
        "emp_var": round(float(s.var()), 2),
        "max_abs": round(float(np.abs(s).max()), 1),
        "hist_density": [round(float(c), 5) for c in counts],
    }

# 4. 5-layer tanh stack across gains [0.5, 1.0, 5/3, 3.0]
gains = [("0.5", 0.5), ("1.0", 1.0), ("5/3", 5.0 / 3.0), ("3.0", 3.0)]
act_edges = np.linspace(-1.0, 1.0, 41)
stack_results = {}
for label, gain in gains:
    gs = torch.Generator().manual_seed(42)
    x = torch.randn((1000, 100), generator=gs)
    layers = []
    for li in range(5):
        W = torch.randn((100, 100), generator=gs) * (gain / math.sqrt(100))
        x = torch.tanh(x @ W)
        arr = x.numpy().ravel()
        counts, _ = np.histogram(arr, bins=act_edges, density=True)
        layers.append({
            "layer": li + 1,
            "std": round(float(arr.std()), 3),
            "sat_pct": round(float((np.abs(arr) > 0.97).mean() * 100.0), 1),
            "hist_density": [round(float(c), 4) for c in counts],
        })
    stack_results[label] = layers

calc_gain = round(float(torch.nn.init.calculate_gain("tanh")), 4)
g_t = torch.Generator().manual_seed(42)
emp_inv_tanh = round(float(1.0 / torch.tanh(torch.randn(100000, generator=g_t)).std()), 2)

out = {
    "wrong_view_err": wrong_view_err,
    "raw_preact_std": round(float(hpreact_raw.std()), 2),
    "raw_sat_count": int((h_raw.abs() > 0.97).sum()),
    "raw_sat_pct": round(float((h_raw.abs() > 0.97).float().mean() * 100), 1),
    "sqrt_preact_std": round(float(hpreact_sqrt.std()), 2),
    "sqrt_sat_count": int((h_sqrt.abs() > 0.97).sum()),
    "sqrt_sat_pct": round(float((h_sqrt.abs() > 0.97).float().mean() * 100), 1),
    "sqrt_b0_preact_std": round(float(hpreact_sqrt_b0.std()), 2),
    "sqrt_b0_sat_count": int((h_sqrt_b0.abs() > 0.97).sum()),
    "sqrt_b0_sat_pct": round(float((h_sqrt_b0.abs() > 0.97).float().mean() * 100), 1),
    "sum_hist_edges": [round(float(e), 2) for e in hist_edges],
    "sum_exp": sum_exp,
    "act_hist_edges": [round(float(e), 2) for e in act_edges],
    "stack": stack_results,
    "calc_gain_tanh": calc_gain,
    "emp_inv_tanh_std": emp_inv_tanh,
}

out_path = VD / "series" / "ep02" / "ep02_data.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out))

print("wrong_view_err:", out["wrong_view_err"])
print(f"raw:      std={out['raw_preact_std']}, sat={out['raw_sat_count']}/3200 ({out['raw_sat_pct']}%)")
print(f"W1/√30:   std={out['sqrt_preact_std']}, sat={out['sqrt_sat_count']}/3200 ({out['sqrt_sat_pct']}%)")
print(f"W1/√30 b0:std={out['sqrt_b0_preact_std']}, sat={out['sqrt_b0_sat_count']}/3200 ({out['sqrt_b0_sat_pct']}%)")
for n in ("1", "4", "30", "100"):
    r = out["sum_exp"][n]
    print(f"n={n:>3s}: theory={r['theory_std']} emp_std={r['emp_std']} var={r['emp_var']}")
for label, _ in gains:
    stds = [l["std"] for l in out["stack"][label]]
    sats = [l["sat_pct"] for l in out["stack"][label]]
    print(f"gain={label:>3s}: stds={stds} | sat%={sats}")
print(f"calculate_gain('tanh') = {calc_gain}, 1/std(tanh(N(0,1))) = {emp_inv_tanh}")
