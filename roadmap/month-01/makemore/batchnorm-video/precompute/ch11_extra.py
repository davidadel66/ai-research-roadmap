#!/usr/bin/env python3
"""ch11_extra.py -- chapter-11-only REAL data that the shared make_stats.py does not produce.

Writes VD/precomputed/ch11_extra.json (read only by chapters/ch11_effect_on_training.py):

  retune     update:data ratio (log10 std(lr*grad)/std(W)) for the BN model at gain 0.2 trained
             with smaller learning rates, first 1,000 steps. Same model, seeds, batches and
             measurement as make_stats.py `update` (so it sits next to bn_tanh_gain0.2_lr0.1).
             The lr 0.1 run is recomputed too and checked against update_ratio.json.
             Measured (mean of lin1-5 over the last 200 steps): lr 0.1 -1.66, lr 0.01 -2.08,
             lr 0.005 -2.36, lr 0.003 -2.62, lr 0.002 -2.86, lr 0.001 -3.27. lr / 10 is not
             enough at gain 0.2 (the small weights grow fastest at the big lr, which already
             pulls lr 0.1 down); lr / 50 = 0.002 lands next to the -3 rule of thumb, so ch11
             shows that one. lr 0.01 is kept as a reference.
  gain_runs  update:data ratio for the BN model at lr 0.1 and gains 0.5, 1, 3 (plus 0.2 and 5/3, which
             are checked against update_ratio.json), first 1,000 steps. ch11's plot 4 follows the gain
             dial through these real stops, so it never shows one gain's run under another gain.
  nobn_grid  no-BN tanh-output histograms / std / % saturated at init (batch 1024 probe batch),
             on a dense gain grid 0.5 .. 3.0 so the ch11 ghost row never blends two far-apart
             real stops. Stops 0.5, 1, 5/3, 3 are checked against init_stats.json.

Uses make_stats.py read-only (imports its MLP / train / probe helpers; nothing is changed).
Run from VD with VD's own env:
    .venv/bin/python -I precompute/ch11_extra.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import make_stats as ms  # noqa: E402

OUT = ms.OUT / "ch11_extra.json"


def update_run(gain, lr, steps=1000):
    model = ms.MLP(use_bn=True, gain=gain)
    w2d = model.weights2d()
    ratios = []

    def on_step(step, m, lr_, loss):
        ratios.append([ms.dec(math.log10((lr_ * p.grad).std().item() / p.data.std().item()), 3) for _, p in w2d])

    losses = ms.train(model, steps, lr_fn=lambda i: lr, on_step=on_step)
    arr = np.array(ratios, dtype=float)
    names = [n for n, _ in w2d]
    summ = {n: ms.dec(arr[-200:, k].mean(), 3) for k, n in enumerate(names)}
    last50 = {n: ms.dec(arr[-50:, k].mean(), 3) for k, n in enumerate(names)}
    return names, {"config": ms.cfg_json(dict(use_bn=True, gain=gain)), "lr": lr, "ratio": ratios,
                   "loss": [ms.dec(l, 3) for l in losses], "summary_last200": summ, "summary_last50": last50}


def nobn_init(gain, X, Y):
    model = ms.MLP(use_bn=False, gain=gain)
    model.train()
    cap = {}
    loss = F.cross_entropy(model(X, capture=cap), Y)
    loss.backward()
    layers, _ = ms.summarize_init(model, cap, X.shape[0])
    return [{"layer": L["layer"], "act": L["act"]} for L in layers]


def main():
    torch.set_num_threads(1)
    out = {"_meta": ms.meta(
        "Chapter 11 extras. retune: BN model, gain 0.2, 1,000 SGD steps (batch 32, same minibatch seed as "
        "update_ratio.json) at constant lr; ratio[t][k] = log10(std(lr*grad)/std(W)) after update t+1 for "
        "weight k (weight_names). gain_runs: the same measurement at lr 0.1 for gains 0.5, 1 and 3 (0.2 and 5/3 "
        "are in update_ratio.json and are checked against it). nobn_grid: no-BN tanh model at init on the 1024-example probe batch "
        "(seed 1234), one forward+backward per gain; act hist = tanh outputs on [-1,1], 50 bins; "
        "sat_pct = % with |tanh| > 0.97. All gains share the same N(0,1) weight draws.",
        "ch11_extra"), "retune": {"runs": {}}, "gain_runs": {"lr": 0.1, "runs": {}},
        "nobn_grid": {"gains": [], "layers": []}}

    # ---- retune runs ---------------------------------------------------------
    ref = json.load(open(ms.OUT / "update_ratio.json"))["runs"]["bn_tanh_gain0.2_lr0.1"]["ratio"]
    for lr in (0.1, 0.01, 0.002):
        names, run = update_run(0.2, lr)
        out["retune"]["weight_names"] = names
        key = f"bn_tanh_gain0.2_lr{lr:g}"
        if lr == 0.1:
            dmax = float(np.max(np.abs(np.array(run["ratio"]) - np.array(ref))))
            print(f"  [{'OK ' if dmax < 2e-3 else 'BAD'}] gain 0.2 lr 0.1 reproduces update_ratio.json (max diff {dmax})")
            out["retune"]["check_lr0.1_max_abs_diff"] = dmax
            continue
        lins = [run["summary_last200"][f"lin{i}"] for i in range(1, 6)]
        print(f"  {key:<26} last200 lin1-5 {lins}  mean {np.mean(lins):.3f}")
        out["retune"]["runs"][key] = run

    # ---- lr 0.1 runs on a gain grid (plot 4 follows the dial) ------------------
    upd = json.load(open(ms.OUT / "update_ratio.json"))["runs"]
    for g, ref_key in ((0.2, "bn_tanh_gain0.2_lr0.1"), (0.5, None), (1.0, None), (5 / 3, "bn_tanh_gain1.667_lr0.1"),
                       (3.0, None)):
        names, run = update_run(g, 0.1)
        key = f"bn_tanh_gain{g:.4g}_lr0.1"
        if ref_key:
            dmax = float(np.max(np.abs(np.array(run["ratio"]) - np.array(upd[ref_key]["ratio"]))))
            print(f"  [{'OK ' if dmax < 2e-3 else 'BAD'}] gain {g:.3f} lr 0.1 reproduces update_ratio.json (max diff {dmax})")
            out["gain_runs"].setdefault("check_max_abs_diff", {})[ref_key] = dmax
            continue
        lins = [run["summary_last200"][f"lin{i}"] for i in range(1, 6)]
        print(f"  {key:<26} last200 lin1-5 {lins}  mean {np.mean(lins):.3f}")
        out["gain_runs"]["runs"][key] = {"gain": g, **run}

    # ---- dense no-BN gain grid ----------------------------------------------
    X, Y = ms.probe_batch(1024)
    init = json.load(open(ms.OUT / "init_stats.json"))["configs"]
    gains = sorted(set([round(0.5 + 0.1 * i, 4) for i in range(26)] + [5 / 3]))
    for g in gains:
        layers = nobn_init(g, X, Y)
        out["nobn_grid"]["gains"].append(g)
        out["nobn_grid"]["layers"].append(layers)
        print(f"  nobn gain {g:.3f}  sat% {[L['act']['sat_pct'] for L in layers]}")
    for g, key in ((0.5, "nobn_tanh_gain0.5"), (1.0, "nobn_tanh_gain1"), (5 / 3, "nobn_tanh_gain1.667"),
                   (3.0, "nobn_tanh_gain3")):
        mine = out["nobn_grid"]["layers"][gains.index(g)]
        theirs = init[key]["batches"]["1024"]["layers"]
        ok = all(a["act"]["hist"]["counts"] == b["act"]["hist"]["counts"] for a, b in zip(mine, theirs))
        print(f"  [{'OK ' if ok else 'BAD'}] nobn gain {g:.3f} histograms match init_stats.json")
        out["nobn_grid"].setdefault("check_matches_init_stats", {})[key] = ok
    with open(OUT, "w") as f:
        json.dump(out, f, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    print(f"  wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
