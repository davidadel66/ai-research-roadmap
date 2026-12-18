"""Compute all real PyTorch numbers for Episode 3 (Building Batch Normalization From Scratch).

Run with repo-root venv (from batchnorm-video/):
    /Users/v211476/davidrezkalla/code/ai-research-roadmap/.venv/bin/python series/ep03/compute_ep03.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

VD = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VD / "series" / "ep01"))
from makemore_data import load_splits  # noqa: E402

Xtr, Ytr, Xdev, Ydev, Xte, Yte = load_splits()

# 1. Read real 0..2000 step training drift from precomputed/depth_drift.json
drift = json.loads((VD / "precomputed" / "depth_drift.json").read_text())
steps = drift["steps"]
nobn_sat_l4 = [round(float(row[3]), 2) for row in drift["configs"]["nobn_tanh_gain1.667"]["sat_pct"]]
bn_sat_l4 = [round(float(row[3]), 2) for row in drift["configs"]["bn_tanh_gain1.667"]["sat_pct"]]

# 2. Skewed 5-number z-score example (proves shape stays skewed, NOT Gaussian!)
skew = torch.tensor([1.0, 1.2, 1.5, 2.0, 9.3])
skew_mu = float(skew.mean())
skew_std = float(skew.std(correction=0))
skew_z = ((skew - skew_mu) / skew_std).tolist()

# 3. Same Ep 1 batch hpreact (32, 100)
g = torch.Generator().manual_seed(42)
C = torch.randn((27, 10), generator=g)
W1 = torch.randn((30, 100), generator=g)
b1 = torch.randn(100, generator=g)
ix = torch.randint(0, Xtr.shape[0], (32,), generator=g)
emb = C[Xtr[ix]]
hpreact = emb.view(32, 30) @ W1 + b1

eps = 1e-5
mu = hpreact.mean(0, keepdim=True)
var_biased = hpreact.var(0, keepdim=True, correction=0)
var_unbiased = hpreact.var(0, keepdim=True, correction=1)
xhat_biased = (hpreact - mu) / torch.sqrt(var_biased + eps)
xhat_unbiased = (hpreact - mu) / torch.sqrt(var_unbiased + eps)

h_raw_sat = round(float((torch.tanh(hpreact).abs() > 0.97).float().mean() * 100), 1)
h_bn_sat = round(float((torch.tanh(xhat_biased).abs() > 0.97).float().mean() * 100), 1)
h_bn_sat_count = int((torch.tanh(xhat_biased).abs() > 0.97).sum())

# 4. Zero-variance nan trap
c_const = torch.full((32,), 2.0)
nan_val = str(float(((c_const - c_const.mean()) / c_const.std())[0]))
safe_val = round(float(((c_const - c_const.mean()) / torch.sqrt(c_const.var(correction=0) + eps))[0]), 4)

# 5. Gamma & beta recover original hpreact exactly
gamma_rec = torch.sqrt(var_biased + eps)
beta_rec = mu
recovered = gamma_rec * xhat_biased + beta_rec
recover_max_diff = float((recovered - hpreact).abs().max())
recover_allclose = bool(torch.allclose(recovered, hpreact, atol=1e-5))

# 6. Bias cancellation + autograd proof (no backward formulas!)
b1_grad_test = b1.clone().detach().requires_grad_(True)
gamma_p = torch.ones((1, 100), requires_grad=True)
beta_p = torch.zeros((1, 100), requires_grad=True)
hp = emb.view(32, 30) @ W1 + b1_grad_test
m = hp.mean(0, keepdim=True)
v = hp.var(0, keepdim=True, correction=0)
y = gamma_p * (hp - m) / torch.sqrt(v + eps) + beta_p
loss_dummy = (torch.tanh(y) ** 2).mean()
loss_dummy.backward()
b1_grad_max = float(b1_grad_test.grad.abs().max())
gamma_grad_max = float(gamma_p.grad.abs().max())
beta_grad_max = float(beta_p.grad.abs().max())

# Shift +10 invariance check
hp_shift = hpreact + 10.0
xhat_shift = (hp_shift - hp_shift.mean(0, keepdim=True)) / torch.sqrt(hp_shift.var(0, keepdim=True, correction=0) + eps)
shift_max_diff = float((xhat_shift - xhat_biased).abs().max())

# 7. Compare against PyTorch nn.BatchNorm1d(100)
bn_pt = nn.BatchNorm1d(100, eps=eps)
bn_pt.train()
pt_out = bn_pt(hpreact)
diff_unbiased = float((xhat_unbiased - pt_out).abs().max())
diff_biased = float((xhat_biased - pt_out).abs().max())
match_biased = bool(torch.allclose(xhat_biased, pt_out, atol=1e-6))

out = {
    "drift_steps": steps,
    "nobn_sat_l4": nobn_sat_l4,
    "bn_sat_l4": bn_sat_l4,
    "skew_raw": [round(float(v), 2) for v in skew],
    "skew_mu": round(skew_mu, 2),
    "skew_std": round(skew_std, 2),
    "skew_z": [round(float(v), 2) for v in skew_z],
    "h_raw_sat": h_raw_sat,
    "h_bn_sat": h_bn_sat,
    "h_bn_sat_count": h_bn_sat_count,
    "nan_val": nan_val,
    "safe_val": safe_val,
    "recover_max_diff": f"{recover_max_diff:.1e}",
    "recover_allclose": recover_allclose,
    "shift_max_diff": f"{shift_max_diff:.1e}",
    "b1_grad_max": f"{b1_grad_max:.1e}",
    "gamma_grad_max": round(gamma_grad_max, 4),
    "beta_grad_max": round(beta_grad_max, 4),
    "diff_unbiased": round(diff_unbiased, 4),
    "diff_biased": f"{diff_biased:.1e}",
    "match_biased": match_biased,
    "col0_raw": [round(float(v), 2) for v in hpreact[:16, 0]],
    "col0_z": [round(float(v), 2) for v in xhat_biased[:16, 0]],
}

out_path = VD / "series" / "ep03" / "ep03_data.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out))
for k, v in out.items():
    if k not in ("drift_steps", "nobn_sat_l4", "bn_sat_l4", "col0_raw", "col0_z"):
        print(f"{k}: {v}")
print(f"drift L4 nobn: {nobn_sat_l4[0]}% -> {nobn_sat_l4[-1]}% | bn: {bn_sat_l4[0]}% -> {bn_sat_l4[-1]}%")
