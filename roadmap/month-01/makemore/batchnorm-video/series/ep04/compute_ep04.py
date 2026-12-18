"""Compute & gather all real numbers for Episode 4 (BatchNorm in Practice).

Run with repo-root venv (from batchnorm-video/):
    /Users/v211476/davidrezkalla/code/ai-research-roadmap/.venv/bin/python series/ep04/compute_ep04.py
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

VD = Path(__file__).resolve().parents[2]

# 1. Batch-coupling jitter ('abe' -> 'l' across 50 different random batches)
jit = json.loads((VD / "precomputed" / "jitter.json").read_text())
prob_l = [round(float(v), 4) for v in jit["p_true_train_mode"]]
eval_prob_l = round(float(jit["p_true_eval"]), 4)
bn1_err = jit["batch_size_1_train_mode_error"]

# 2. Verify manual moving average matches PyTorch bn.running_mean (momentum=0.1)
g = torch.Generator().manual_seed(42)
bn_chk = nn.BatchNorm1d(100, momentum=0.1)
bn_chk.train()
rm = torch.zeros(100)
for _ in range(25):
    xb = torch.randn((32, 100), generator=g) * 2.0 + 1.5
    _ = bn_chk(xb)
    rm = 0.9 * rm + 0.1 * xb.mean(0)
rm_diff = float((rm - bn_chk.running_mean).abs().max())
rm_match = bool(torch.allclose(rm, bn_chk.running_mean, atol=1e-6))

# 3. Real running_stats trace (neuron index 3 = neuron 28)
rstats = json.loads((VD / "precomputed" / "running_stats.json").read_text())
ser = rstats["series"]
n_idx = 3
# Subsample cleanly (~60 points across first 10k steps)
step_stride = max(1, (len(ser["steps"]) - 1) // 60)
rs_steps = ser["steps"][1::step_stride]
rs_batch = [round(float(r[n_idx]), 3) for r in ser["batch_mean"][1::step_stride]]
rs_run = [round(float(r[n_idx]), 3) for r in ser["running_mean_m0.1"][1::step_stride]]
rs_true_end = round(float(rstats["true"]["mean"][-1][n_idx]), 3)

# 4. Real training comparison (precomputed/full_training.json)
ft = json.loads((VD / "precomputed" / "full_training.json").read_text())
bn_run = ft["runs"]["bn"]
nobn_run = ft["runs"]["nobn"]
bn_dev = round(float(bn_run["final_eval_mode"]["dev"]), 3)
nobn_dev = round(float(nobn_run["final_eval_mode"]["dev"]), 3)
bn_curve = [round(float(v), 3) for v in bn_run["loss_mean_per_1000"][:100]]
nobn_curve = [round(float(v), 3) for v in nobn_run["loss_mean_per_1000"][:100]]

out = {
    "jitter_prob_l": prob_l[:40],
    "jitter_min": round(min(prob_l), 3),
    "jitter_max": round(max(prob_l), 3),
    "eval_prob_l": eval_prob_l,
    "bn1_err": bn1_err,
    "rm_diff": f"{rm_diff:.1e}",
    "rm_match": rm_match,
    "rs_steps": rs_steps,
    "rs_batch": rs_batch,
    "rs_run": rs_run,
    "rs_true_end": rs_true_end,
    "bn_dev_loss": bn_dev,
    "nobn_dev_loss": nobn_dev,
    "bn_params": int(bn_run.get("n_params", 47024)),
    "bn_curve": bn_curve,
    "nobn_curve": nobn_curve,
}

out_path = VD / "series" / "ep04" / "ep04_data.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out))
for k, v in out.items():
    if not isinstance(v, list):
        print(f"{k}: {v}")
print(f"rs_steps len={len(rs_steps)}, max step={rs_steps[-1]}, end run={rs_run[-1]}, true={rs_true_end}")
