#!/usr/bin/env python3
"""
make_stats.py -- REAL numbers for the BatchNorm explainer video.

Every histogram, curve and number matrix in the video is read from
../precomputed/*.json, which this script produces from David's makemore
part-3 model (character-level MLP on names.txt). Nothing is made up.

Run with the repo-root env, read-only (it only needs torch + numpy):

    PY=/Users/v211476/davidrezkalla/code/ai-research-roadmap/.venv/bin/python
    $PY -I make_stats.py                  # every stage (~3-4 min on an M-series CPU)
    $PY -I make_stats.py init mech        # selected stages
    $PY -I make_stats.py full --force     # re-run the 200k-step trainings

Stages -> outputs (VD/precomputed/):
    tanh     tanh_saturation_table.json  Gaussian pre-activation -> tanh saturation (analytic + Monte Carlo)
    init     init_stats.json             activations / gradients after ONE forward+backward at init, 11 configs
    depth    depth_drift.json            per-layer activation std / saturation over the first 2,000 steps
    update   update_ratio.json           log10(std(lr*grad)/std(param)) per 2D weight, first 1,000 steps
    full     full_training.json          200k-step runs, BN vs no-BN (two parallel subprocesses, ~70 s)
    mech     bn_mechanics.json           one real batch of 32 through BatchNorm layer 1: x, mean, std, x_hat, y
    bias     bias_cancel.json            a Linear bias in front of BN is cancelled (output diff ~0, grad ~0)
    norm     norm_axes.json              BatchNorm vs LayerNorm vs RMSNorm on the same 8x12 matrix
    jitter   jitter.json                 one example's BN output / p(true char) across 50 batches vs eval mode
    running  running_stats.json          running_mean/var (momentum 0.1 vs 0.001) vs true train-set stats

Dependencies between stages: mech, bias and jitter use the fully trained BN model from
`full` (run automatically if its checkpoint is missing); bias + norm read bn_mechanics.json.
Checkpoints live in precompute/cache/ (safe to delete; they are regenerated). Everything is seeded and runs single-threaded on CPU, so reruns give
the same numbers.

Model (matches David's notebook / Karpathy's lecture):
    Embedding(27, 10) -> flatten 3x10 = 30
    5 x [Linear(fan_in, 100, bias=not use_bn) -> BatchNorm1d(100) (if use_bn) -> Tanh (or Identity)]
    Linear(100, 27, bias=not use_bn) -> BatchNorm1d(27) (if use_bn, gamma initialised to 0.1)
Init: embedding ~ N(0, 1); every Linear weight ~ N(0, 1) * gain / sqrt(fan_in) (== kaiming_normal_
with nonlinearity='tanh' when gain = 5/3). All configs draw the SAME underlying N(0,1) numbers from
one seeded generator, so configs differ only by scale (apples-to-apples, and animations morph cleanly).
Without BN: biases start at 0 and the output Linear is scaled by 0.1 instead of `gain` (Karpathy's
"make the last layer less confident"), the no-BN twin of gamma = 0.1.
Training: plain SGD, batch 32, lr 0.1 (0.01 from step 150k), minibatches from
torch.Generator().manual_seed(2147483647) -- so every run with the same model shares the same
batches, and e.g. the 5,000-step `mech` model is exactly step 5,000 of the full BN run.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent          # VD/precompute
VD = HERE.parent                                # VD
OUT = VD / "precomputed"
CACHE = HERE / "cache"
NAMES = VD.parent / "names.txt"                 # roadmap/month-01/makemore/names.txt (read-only)

torch.set_num_threads(1)  # tiny matmuls: 1 thread is fastest and keeps results bit-reproducible

# ---------------------------------------------------------------- seeds / constants
SEED_SHUFFLE = 42            # random.seed(42) shuffle of the word list (Karpathy / David)
SEED_WEIGHTS = 42            # weight init generator
SEED_BATCHES = 2147483647    # minibatch sampling generator (Karpathy's seed)
SEED_PROBE = 1234            # fixed probe batch (1024 train examples; batch 32 = its first 32 rows)
SEED_MECH_BATCH = 7          # the batch shown in bn_mechanics
SEED_MECH_COLS = 11          # which 12 columns go into the 8x12 close-up
SEED_JITTER = 99             # the 50 "other examples" batches in jitter
SEED_SAMPLE = 2147483647 + 10  # name sampling (Karpathy's sampling seed)
SAT = 0.97                   # |tanh| > 0.97 counts as saturated
EPS = 1e-5                   # BatchNorm1d default eps
FULL_STEPS = 200_000
LR_DECAY_STEP = 150_000
MECH_STEPS = 5_000


def lr_schedule(step: int) -> float:
    return 0.1 if step < LR_DECAY_STEP else 0.01


# ---------------------------------------------------------------- rounding / json helpers
def sig(x, n=4):
    """Round to n significant digits (None for nan/inf)."""
    x = float(x.detach()) if torch.is_tensor(x) else float(x)
    if not math.isfinite(x):
        return None
    if x == 0.0:
        return 0.0
    return float(f"{x:.{n}g}")


def dec(x, n=3):
    x = float(x.detach()) if torch.is_tensor(x) else float(x)
    return round(x, n) if math.isfinite(x) else None


def mat(t, n=3):
    a = t.detach().double().cpu().numpy() if torch.is_tensor(t) else np.asarray(t, dtype=float)
    return np.round(a, n).tolist()


def vec_sig(t, n=4):
    return [sig(v, n) for v in (t.detach().flatten().tolist() if torch.is_tensor(t) else t)]


def hist(t, bins=50, lo=None, hi=None, q=None):
    """Histogram as explicit bin edges + counts.

    Range: [lo, hi] if given, else symmetric [-R, R] with R = max|x| (q=None) or the q-quantile of |x|.
    under/over = values outside the range (only non-zero when a range or quantile clips)."""
    a = t.detach().double().flatten().cpu().numpy()
    if lo is None:
        R = float(np.quantile(np.abs(a), q)) if q else float(np.abs(a).max())
        R = R if R > 0 else 1e-12
        lo, hi = -R, R
    edges = np.linspace(lo, hi, bins + 1)
    counts, _ = np.histogram(a, bins=edges)
    return {
        "edges": [sig(e, 5) for e in edges],
        "counts": counts.astype(int).tolist(),
        "n": int(a.size),
        "under": int((a < lo).sum()),
        "over": int((a > hi).sum()),
    }


def pct(mask):
    return sig(mask.double().mean().item() * 100, 4)


def meta(desc, stage, **extra):
    m = {
        "description": desc,
        "generated_by": f"precompute/make_stats.py {stage}",
        "torch": torch.__version__,
        "seeds": {
            "shuffle": SEED_SHUFFLE, "weights": SEED_WEIGHTS, "batches": SEED_BATCHES,
            "probe": SEED_PROBE,
        },
    }
    m.update(extra)
    return m


def write_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    with open(p, "w") as f:
        json.dump(obj, f, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    print(f"  wrote precomputed/{name} ({p.stat().st_size / 1024:.1f} KB)")


def check(label, ok, value=None):
    print(f"  [{'OK ' if ok else 'BAD'}] {label}" + ("" if value is None else f": {value}"))
    return {"ok": bool(ok), "value": value}


# ---------------------------------------------------------------- data (exactly Karpathy / David)
_DATA = None


def data():
    global _DATA
    if _DATA is not None:
        return _DATA
    words = open(NAMES).read().splitlines()
    chars = sorted(set("".join(words)))
    stoi = {s: i + 1 for i, s in enumerate(chars)}
    stoi["."] = 0
    itos = {i: s for s, i in stoi.items()}
    shuffled = list(words)                      # shuffle a COPY
    random.Random(SEED_SHUFFLE).shuffle(shuffled)  # identical to random.seed(42); random.shuffle(...)
    n1, n2 = int(0.8 * len(shuffled)), int(0.9 * len(shuffled))

    def build(ws, block_size=3):
        X, Y = [], []
        for w in ws:
            ctx = [0] * block_size
            for ch in w + ".":
                ix = stoi[ch]
                X.append(ctx)
                Y.append(ix)
                ctx = ctx[1:] + [ix]
        return torch.tensor(X), torch.tensor(Y)

    Xtr, Ytr = build(shuffled[:n1])
    Xdev, Ydev = build(shuffled[n1:n2])
    Xte, Yte = build(shuffled[n2:])
    _DATA = dict(words=words, shuffled=shuffled, n1=n1, n2=n2, stoi=stoi, itos=itos,
                 Xtr=Xtr, Ytr=Ytr, Xdev=Xdev, Ydev=Ydev, Xte=Xte, Yte=Yte)
    return _DATA


def dataset_info():
    D = data()
    return {
        "n_words": len(D["words"]), "n_train_words": D["n1"], "n_dev_words": D["n2"] - D["n1"],
        "n_test_words": len(D["words"]) - D["n2"], "vocab_size": len(D["itos"]), "block_size": 3,
        "n_train_examples": int(D["Xtr"].shape[0]), "n_dev_examples": int(D["Xdev"].shape[0]),
        "n_test_examples": int(D["Xte"].shape[0]),
    }


def ctx_str(x_row):
    itos = data()["itos"]
    return "".join(itos[int(i)] for i in x_row)


# ---------------------------------------------------------------- model
class MLP(nn.Module):
    """David's model with switches: use_bn, gain, nonlinearity ('tanh'|'identity'), n_layers."""

    def __init__(self, use_bn=True, gain=5 / 3, nonlinearity="tanh", n_layers=5, n_hidden=100,
                 n_embd=10, block_size=3, vocab_size=27, bn_momentum=0.1, out_gamma=0.1,
                 out_scale_nobn=0.1, seed=SEED_WEIGHTS):
        super().__init__()
        self.use_bn, self.gain, self.nonlinearity, self.n_layers = use_bn, gain, nonlinearity, n_layers
        self.emb = nn.Embedding(vocab_size, n_embd)
        layers, fan_in = [], n_embd * block_size
        for _ in range(n_layers):
            layers.append(nn.Linear(fan_in, n_hidden, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm1d(n_hidden, momentum=bn_momentum))
            layers.append(nn.Tanh() if nonlinearity == "tanh" else nn.Identity())
            fan_in = n_hidden
        layers.append(nn.Linear(n_hidden, vocab_size, bias=not use_bn))
        if use_bn:
            layers.append(nn.BatchNorm1d(vocab_size, momentum=bn_momentum))
        self.net = nn.Sequential(*layers)

        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab_size, n_embd, generator=g))
            lins = self.linears()
            for j, lin in enumerate(lins):
                fi = lin.in_features
                w = torch.randn(lin.out_features, fi, generator=g) / fi ** 0.5
                last = j == len(lins) - 1
                w *= gain if (use_bn or not last) else out_scale_nobn
                lin.weight.copy_(w)
                if lin.bias is not None:
                    lin.bias.zero_()
            if use_bn:
                self.net[-1].weight.fill_(out_gamma)

    def linears(self):
        return [m for m in self.net if isinstance(m, nn.Linear)]

    def bns(self):
        return [m for m in self.net if isinstance(m, nn.BatchNorm1d)]

    def weights2d(self):
        names = ["emb"] + [f"lin{i + 1}" for i in range(self.n_layers)] + ["lin_out"]
        return list(zip(names, [self.emb.weight] + [m.weight for m in self.linears()]))

    def forward(self, idx, capture=None):
        x = self.emb(idx).view(idx.shape[0], -1)
        for m in self.net:
            x = m(x)
            if capture is not None:
                if isinstance(m, nn.Linear):
                    capture.setdefault("lin", []).append(x)
                elif isinstance(m, nn.BatchNorm1d):
                    capture.setdefault("bn", []).append(x)
                elif isinstance(m, (nn.Tanh, nn.Identity)):
                    if x.requires_grad:
                        x.retain_grad()
                    capture.setdefault("act", []).append(x)
        return x


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def cfg_json(cfg):
    return {"use_bn": cfg.get("use_bn", True), "gain": sig(cfg.get("gain", 5 / 3), 6),
            "nonlinearity": cfg.get("nonlinearity", "tanh"), "n_layers": cfg.get("n_layers", 5)}


@contextmanager
def frozen_bn(model):
    """Train-mode forward passes for measurement must not touch the running stats."""
    saved = [(b.running_mean.clone(), b.running_var.clone(), b.num_batches_tracked.clone())
             for b in model.bns()]
    try:
        yield
    finally:
        with torch.no_grad():
            for b, (rm, rv, nb) in zip(model.bns(), saved):
                b.running_mean.copy_(rm)
                b.running_var.copy_(rv)
                b.num_batches_tracked.copy_(nb)


@torch.no_grad()
def probe(model, X, Y):
    """Train-mode (batch statistics) forward on a fixed batch, buffers untouched."""
    with frozen_bn(model):
        model.train()
        cap = {}
        loss = F.cross_entropy(model(X, capture=cap), Y).item()
    return cap, loss


def train(model, steps, lr_fn=lr_schedule, batch_size=32, seed=SEED_BATCHES, on_step=None):
    """Plain SGD exactly like the lecture. on_step(step_done, model, lr, loss) runs after each update."""
    D = data()
    Xtr, Ytr = D["Xtr"], D["Ytr"]
    g = torch.Generator().manual_seed(seed)
    params = list(model.parameters())
    losses = np.empty(steps, dtype=np.float64)
    model.train()
    for i in range(steps):
        ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
        loss = F.cross_entropy(model(Xtr[ix]), Ytr[ix])
        for p in params:
            p.grad = None
        loss.backward()
        lr = lr_fn(i)
        with torch.no_grad():
            for p in params:
                p.add_(p.grad, alpha=-lr)
        losses[i] = loss.item()
        if on_step is not None:
            on_step(i + 1, model, lr, losses[i])
    return losses


@torch.no_grad()
def split_loss(model, X, Y):
    model.eval()
    return F.cross_entropy(model(X), Y).item()


@torch.no_grad()
def calibrated_copy(model, X):
    """Karpathy's 'calibrate after training': set each BN's mean/var to its stats over the whole set."""
    m2 = copy.deepcopy(model)
    stats = []
    hooks = [b.register_forward_pre_hook(
        lambda mod, inp: stats.append((inp[0].mean(0), inp[0].var(0, unbiased=True))))
        for b in m2.bns()]
    with frozen_bn(m2):
        m2.train()
        m2(X)
    for h in hooks:
        h.remove()
    for b, (mu, var) in zip(m2.bns(), stats):
        b.running_mean.copy_(mu)
        b.running_var.copy_(var)
    m2.eval()
    return m2


@torch.no_grad()
def sample_names(model, n=10, seed=SEED_SAMPLE):
    itos = data()["itos"]
    model.eval()
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        ctx, s = [0, 0, 0], []
        while True:
            probs = F.softmax(model(torch.tensor([ctx])), dim=1)
            ix = torch.multinomial(probs, 1, generator=g).item()
            ctx = ctx[1:] + [ix]
            if ix == 0:
                break
            s.append(itos[ix])
        out.append("".join(s))
    return out


def probe_batch(B=1024):
    D = data()
    g = torch.Generator().manual_seed(SEED_PROBE)
    ix = torch.randint(0, D["Xtr"].shape[0], (1024,), generator=g)[:B]
    return D["Xtr"][ix], D["Ytr"][ix]


# =================================================================== stage: tanh table
def stage_tanh():
    print("[tanh] Gaussian -> tanh saturation table")
    thr = math.atanh(SAT)
    rng = np.random.default_rng(0)
    z = rng.standard_normal(2_000_000)
    rows = []
    for s in [0.5, 1.0, 1.67, 5 / 3, 3.0, 5.5]:
        x = s * z
        t = np.tanh(x)
        rows.append({
            "preact_std": sig(s, 5),
            "pct_within_pm2": sig(100 * math.erf(2 / (s * math.sqrt(2))), 4),
            "pct_saturated": sig(100 * (1 - math.erf(thr / (s * math.sqrt(2)))), 4),
            "mc_pct_within_pm2": sig(100 * np.mean(np.abs(x) < 2), 4),
            "mc_pct_saturated": sig(100 * np.mean(np.abs(t) > SAT), 4),
            "mc_tanh_out_std": sig(t.std(), 4),
            "mc_mean_local_grad": sig(np.mean(1 - t ** 2), 4),
        })
    for r in rows:
        print(f"  std {r['preact_std']:<7} within+-2 {r['pct_within_pm2']:>6}%  saturated {r['pct_saturated']:>6}%"
              f"  mean tanh' {r['mc_mean_local_grad']}")
    write_json("tanh_saturation_table.json", {
        "_meta": meta("Pre-activation x ~ N(0, std^2) fed through tanh. Analytic (erf) and Monte Carlo "
                      "(2M samples). Saturated = |tanh(x)| > 0.97 <=> |x| > atanh(0.97). "
                      "mean_local_grad = E[1 - tanh(x)^2], the average factor tanh multiplies "
                      "gradients by.", "tanh"),
        "saturation_threshold_tanh": SAT,
        "saturation_threshold_x": sig(thr, 5),
        "local_grad_at_threshold": sig(1 - SAT ** 2, 4),
        "rows": rows,
    })


# =================================================================== stage: init
INIT_CONFIGS = [
    ("nobn_tanh_gain0.5", dict(use_bn=False, gain=0.5, nonlinearity="tanh")),
    ("nobn_tanh_gain1", dict(use_bn=False, gain=1.0, nonlinearity="tanh")),
    ("nobn_tanh_gain1.667", dict(use_bn=False, gain=5 / 3, nonlinearity="tanh")),
    ("nobn_tanh_gain3", dict(use_bn=False, gain=3.0, nonlinearity="tanh")),
    ("nobn_linear_gain0.5", dict(use_bn=False, gain=0.5, nonlinearity="identity")),
    ("nobn_linear_gain1", dict(use_bn=False, gain=1.0, nonlinearity="identity")),
    ("nobn_linear_gain3", dict(use_bn=False, gain=3.0, nonlinearity="identity")),
    ("bn_tanh_gain0.2", dict(use_bn=True, gain=0.2, nonlinearity="tanh")),
    ("bn_tanh_gain1", dict(use_bn=True, gain=1.0, nonlinearity="tanh")),
    ("bn_tanh_gain1.667", dict(use_bn=True, gain=5 / 3, nonlinearity="tanh")),
    ("bn_tanh_gain3", dict(use_bn=True, gain=3.0, nonlinearity="tanh")),
]


def summarize_init(model, cap, B):
    is_tanh = model.nonlinearity == "tanh"
    layers = []
    for i in range(model.n_layers):
        act = cap["act"][i]
        pre = cap["bn"][i] if model.use_bn else cap["lin"][i]
        a, gr, pr = act.detach(), act.grad.detach(), pre.detach()
        L = {
            "layer": i + 1,
            "act": {
                "mean": sig(a.mean()), "std": sig(a.std()),
                "sat_pct": pct(a.abs() > SAT) if is_tanh else None,
                "hist": hist(a, 50, -1.0, 1.0) if is_tanh else hist(a, 50),
            },
            "act_grad": {
                "mean": sig(gr.mean()), "std": sig(gr.std()), "std_times_B": sig(gr.std() * B),
                "hist": hist(gr, 60, q=0.999),
            },
            "preact": {
                "mean": sig(pr.mean()), "std": sig(pr.std()), "pct_abs_lt_2": pct(pr.abs() < 2),
                "hist": hist(pr, 60),
                "hist_common": hist(pr, 80, -8.0, 8.0),
            },
        }
        if model.use_bn:
            lo = cap["lin"][i].detach()
            L["linear_out"] = {"mean": sig(lo.mean()), "std": sig(lo.std()), "hist": hist(lo, 60)}
        layers.append(L)
    weights = []
    for name, p in model.weights2d():
        weights.append({
            "name": name, "shape": list(p.shape), "data_std": sig(p.data.std()),
            "grad_mean": sig(p.grad.mean()), "grad_std": sig(p.grad.std()),
            "grad_to_data": sig(p.grad.std() / p.data.std()),
            "hist": hist(p.grad, 60, q=0.999),
        })
    return layers, weights


def stage_init():
    print("[init] one forward+backward at initialisation")
    D = data()
    X1024, Y1024 = probe_batch(1024)
    out = {
        "_meta": meta(
            "Initialisation diagnostics after ONE forward+backward (model.train(), loss = mean cross-entropy) "
            "on a fixed batch of training examples. batch '1024' = probe batch (seed 1234); batch '32' = "
            "its first 32 rows. loss_full_train_set = initial loss over all 182,625 training examples (one "
            "train-mode forward). All configs share the same underlying N(0,1) weight draws. "
            "layers[i] = hidden block i+1: preact = input to the nonlinearity (BN output when use_bn, "
            "else Linear output incl. bias), act = tanh (or identity) output, act_grad = dLoss/d(act). "
            "Because the loss is a mean over the batch, per-element gradients scale ~1/B; std_times_B "
            "removes that. weights = every 2D parameter (emb = 27x10 embedding table, linK = [out,in]). "
            "grad_to_data = std(grad)/std(weight). Init: Linear weights N(0,1)*gain/sqrt(fan_in); with BN the "
            "output Linear also gets gain and the final BN gamma = 0.1; without BN biases are 0 and the output "
            "Linear is scaled by 0.1 instead of gain (so its tiny weights make lin_out's grad_to_data an outlier, "
            "as in the lecture). Histograms: tanh act on [-1,1] 50 bins; preact 'hist' "
            "symmetric +-max|x| 60 bins, 'hist_common' fixed [-8,8] 80 bins (same edges for every config, "
            "under/over = clipped counts); grads symmetric +-(99.9th pct of |g|) 60 bins.",
            "init"),
        "dataset": dataset_info(),
        "batch_sizes": [32, 1024],
        "configs": {},
    }
    checks = {}
    for name, cfg in INIT_CONFIGS:
        entry = {"config": cfg_json(cfg), "batches": {}}
        for B in (32, 1024):
            model = MLP(**cfg)
            entry["n_params"] = n_params(model)
            model.train()
            cap = {}
            logits = model(X1024[:B], capture=cap)
            loss = F.cross_entropy(logits, Y1024[:B])
            loss.backward()
            layers, weights = summarize_init(model, cap, B)
            if B == 1024:
                with torch.no_grad():
                    full = F.cross_entropy(model(D["Xtr"]), D["Ytr"]).item()  # train mode, batch = all
                entry["loss_full_train_set"] = sig(full, 5)
            entry["batches"][str(B)] = {
                "loss": sig(loss.item(), 5), "logits_std": sig(logits.detach().std()),
                "layers": layers, "weights": weights,
            }
        b = entry["batches"]["1024"]
        sats = [L["act"]["sat_pct"] for L in b["layers"]]
        stds = [L["act"]["std"] for L in b["layers"]]
        gstd = [L["act_grad"]["std_times_B"] for L in b["layers"]]
        print(f"  {name:<22} params {entry['n_params']:>6}  lossAll {entry['loss_full_train_set']:<8} loss32 {entry['batches']['32']['loss']:<8} "
              f"loss1024 {b['loss']:<8} act std {stds} sat% {sats} gradstd*B {gstd}")
        out["configs"][name] = entry
    c = out["configs"]
    checks["bn_param_count_47024"] = check("BN model has 47,024 params", c["bn_tanh_gain1.667"]["n_params"] == 47024,
                                           c["bn_tanh_gain1.667"]["n_params"])
    l0 = c["bn_tanh_gain1.667"]["batches"]["1024"]["loss"]
    checks["bn_initial_loss_close_to_ln27"] = check("BN gain 5/3 initial loss ~ ln 27 = 3.2958",
                                                    abs(l0 - math.log(27)) < 0.05, l0)
    pre = c["bn_tanh_gain3"]["batches"]["1024"]["layers"][2]["preact"]
    checks["bn_preact_standardised"] = check("BN output (preact) mean~0 std~1 even at gain 3",
                                             abs(pre["mean"]) < 1e-3 and abs(pre["std"] - 1) < 1e-2,
                                             [pre["mean"], pre["std"]])
    out["checks"] = checks
    out["ln_27"] = sig(math.log(27), 5)
    write_json("init_stats.json", out)


# =================================================================== stage: depth drift
def stage_depth():
    print("[depth] activation drift over the first 2,000 steps (lr 0.1)")
    configs = [
        ("nobn_tanh_gain1", dict(use_bn=False, gain=1.0)),
        ("nobn_tanh_gain1.667", dict(use_bn=False, gain=5 / 3)),
        ("bn_tanh_gain1.667", dict(use_bn=True, gain=5 / 3)),
    ]
    steps, every, snaps = 2000, 50, [0, 100, 500, 1000, 2000]
    Xp, Yp = probe_batch(1024)
    out = {"_meta": meta(
        "Training with plain SGD, lr 0.1, batch 32. Every 50 steps (step = number of updates done; step 0 = init) "
        "the fixed probe batch (1024 train examples, seed 1234) is pushed through in train mode (BN uses the "
        "probe batch's own statistics; running stats untouched). Per layer: act_std/act_mean/sat_pct of the "
        "tanh outputs (sat = |t| > 0.97), preact_std = std of the tanh input. layer arrays are [checkpoint]"
        "[layer 1..5]. hist_snapshots: tanh-output histograms on [-1,1], 40 bins, at the listed steps. "
        "train_loss_avg50 = mean minibatch loss over the 50 steps before the checkpoint (null at step 0).",
        "depth"), "steps": list(range(0, steps + 1, every)), "snapshot_steps": snaps, "configs": {}}
    for name, cfg in configs:
        model = MLP(**cfg)
        rec = {"act_std": [], "act_mean": [], "sat_pct": [], "preact_std": [], "probe_loss": [],
               "train_loss_avg50": [], "hist_snapshots": {}}
        recent = []

        def measure(step):
            cap, loss = probe(model, Xp, Yp)
            acts = cap["act"]
            pres = cap["bn"] if model.use_bn else cap["lin"]
            rec["act_std"].append([sig(a.std()) for a in acts])
            rec["act_mean"].append([sig(a.mean()) for a in acts])
            rec["sat_pct"].append([pct(a.abs() > SAT) for a in acts])
            rec["preact_std"].append([sig(pres[i].std()) for i in range(model.n_layers)])
            rec["probe_loss"].append(sig(loss, 5))
            rec["train_loss_avg50"].append(sig(np.mean(recent), 5) if recent else None)
            if step in snaps:
                rec["hist_snapshots"][str(step)] = [hist(a, 40, -1.0, 1.0) for a in acts]

        def on_step(step, m, lr, loss):
            recent.append(loss)
            if step % every == 0:
                measure(step)
                recent.clear()

        measure(0)
        train(model, steps, lr_fn=lambda i: 0.1, on_step=on_step)
        print(f"  {name:<22} step0 std {rec['act_std'][0]} sat {rec['sat_pct'][0]}")
        print(f"  {'':<22} step{steps} std {rec['act_std'][-1]} sat {rec['sat_pct'][-1]}")
        out["configs"][name] = {"config": cfg_json(cfg), **rec}
    write_json("depth_drift.json", out)


# =================================================================== stage: update ratio
def stage_update():
    print("[update] update:data ratio over the first 1,000 steps")
    runs = [
        ("bn_tanh_gain1.667_lr0.1", dict(use_bn=True, gain=5 / 3), 0.1, True),
        ("nobn_tanh_gain1.667_lr0.1", dict(use_bn=False, gain=5 / 3), 0.1, True),
        ("bn_tanh_gain0.2_lr0.1", dict(use_bn=True, gain=0.2), 0.1, True),
        ("bn_tanh_gain1.667_lr0.01", dict(use_bn=True, gain=5 / 3), 0.01, False),
        ("bn_tanh_gain1.667_lr0.001", dict(use_bn=True, gain=5 / 3), 0.001, False),
    ]
    steps = 1000
    out = {"_meta": meta(
        "Karpathy's update:data diagnostic. After each SGD update: log10( std(lr * grad) / std(param) ) for every "
        "2D weight (emb, lin1..lin5, lin_out). ratio[t][k] = step t+1 (t = 0..999), weight k in weight_names order. "
        "Rule of thumb from the lecture: around -3 (updates ~1/1000 of the values). loss = minibatch loss at that "
        "step. summary_last200 = mean of the last 200 steps per weight. 'requested' marks the 3 runs asked for; "
        "the lr 0.01 / 0.001 runs are extra contrast.", "update"),
        "steps": steps, "weight_names": None, "reference_line": -3, "runs": {}}
    for name, cfg, lr, requested in runs:
        model = MLP(**cfg)
        w2d = model.weights2d()
        out["weight_names"] = [n for n, _ in w2d]
        ratios = []

        def on_step(step, m, lr_, loss):
            ratios.append([dec(math.log10((lr_ * p.grad).std().item() / p.data.std().item()), 3)
                           for _, p in w2d])

        losses = train(model, steps, lr_fn=lambda i: lr, on_step=on_step)
        arr = np.array(ratios, dtype=float)
        summ = {n: dec(arr[-200:, k].mean(), 3) for k, (n, _) in enumerate(w2d)}
        first = {n: dec(arr[0, k], 3) for k, (n, _) in enumerate(w2d)}
        print(f"  {name:<28} last200 {summ}")
        out["runs"][name] = {"config": cfg_json(cfg), "lr": lr, "requested": requested,
                             "ratio": ratios, "loss": [dec(l, 3) for l in losses],
                             "summary_last200": summ, "summary_step1": first}
    write_json("update_ratio.json", out)


# =================================================================== stage: BN mechanics
def mech_model():
    ck = CACHE / f"mech_bn_{MECH_STEPS}.pt"
    model = MLP(use_bn=True, gain=5 / 3)
    if ck.exists():
        model.load_state_dict(torch.load(ck, weights_only=True))
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        train(model, MECH_STEPS)
        torch.save(model.state_dict(), ck)
    return model


def trained_bn_model():
    """The fully trained BN model (the BN run of full_training.json, 200k steps)."""
    if not (CACHE / "full_bn.pt").exists():
        stage_full()
    model = MLP(use_bn=True, gain=5 / 3)
    model.load_state_dict(torch.load(CACHE / "full_bn.pt", weights_only=True))
    return model


def bn_by_hand(x, gamma, beta, eps=EPS):
    mean = x.mean(0)
    var = x.var(0, unbiased=False)
    std = (var + eps).sqrt()
    xhat = (x - mean) / std
    return mean, var, std, xhat, gamma * xhat + beta


def stage_mech():
    print(f"[mech] one batch through BatchNorm layer 1 of the fully trained BN model ({FULL_STEPS} steps)")
    D = data()
    model = trained_bn_model()
    g = torch.Generator().manual_seed(SEED_MECH_BATCH)
    ix = torch.randint(0, D["Xtr"].shape[0], (32,), generator=g)
    Xb, Yb = D["Xtr"][ix], D["Ytr"][ix]
    cap, loss = probe(model, Xb, Yb)
    x = cap["lin"][0].double()            # pre-BN: Linear(30->100, no bias) output, 32 x 100
    y_mod = cap["bn"][0].double()
    bn = model.bns()[0]
    gamma, beta = bn.weight.detach().double(), bn.bias.detach().double()
    mean, var, std, xhat, y = bn_by_hand(x, gamma, beta)
    diff_biased = (y - y_mod).abs().max().item()
    std_unb = (x.var(0, unbiased=True) + EPS).sqrt()
    diff_unbiased = (gamma * (x - mean) / std_unb + beta - y_mod).abs().max().item()

    # a column that is visibly non-standard on BOTH sides: raw stats far from (0, 1) AND gamma/beta far from (1, 0)
    score = (mean.abs() + std.log().abs()) * ((gamma - 1).abs() + beta.abs())
    hcol = int(score.argmax())

    # gamma / beta start at exactly 1 / 0 and drift slowly: ranges for this BN layer at 0, 5k and 200k steps
    g5k = mech_model().bns()[0]
    gb_by_step = {
        "0": {"gamma_range": [1.0, 1.0], "beta_range": [0.0, 0.0]},
        str(MECH_STEPS): {"gamma_range": [sig(g5k.weight.min()), sig(g5k.weight.max())],
                          "beta_range": [sig(g5k.bias.min()), sig(g5k.bias.max())]},
        str(FULL_STEPS): {"gamma_range": [sig(gamma.min()), sig(gamma.max())],
                          "beta_range": [sig(beta.min()), sig(beta.max())]},
    }
    gc = torch.Generator().manual_seed(SEED_MECH_COLS)
    others = [int(c) for c in torch.randperm(100, generator=gc) if int(c) != hcol][:11]
    cols = sorted(others + [hcol])
    rows = list(range(8))

    # 8x12 close-up: computed from the 3-decimal values as displayed, stats over these 8 rows only
    sub = torch.tensor(np.round(x[rows][:, cols].numpy(), 3), dtype=torch.float64)
    gsub, bsub = gamma[cols], beta[cols]
    smean, svar, sstd, sxhat, sy = bn_by_hand(sub, gsub, bsub)

    contexts = [ctx_str(r) for r in Xb]
    targets = [D["itos"][int(t)] for t in Yb]
    xh_mean = xhat.mean(0)
    xh_std = xhat.std(0, unbiased=False)
    checks = {
        "manual_matches_pytorch_biased": check("manual BN (biased var) == nn.BatchNorm1d train output",
                                               diff_biased < 1e-5, sig(diff_biased)),
        "unbiased_var_would_differ": check("using the unbiased var instead would differ by",
                                           diff_unbiased > 1e-3, sig(diff_unbiased)),
        "xhat_col_mean_0": check("x_hat per-column mean ~ 0 (max |.|)", xh_mean.abs().max() < 1e-6,
                                 sig(xh_mean.abs().max())),
        "xhat_col_std_1": check("x_hat per-column std ~ 1 (max |std-1|)", (xh_std - 1).abs().max() < 1e-3,
                                sig((xh_std - 1).abs().max())),
        "sub_xhat_col_mean_0": check("8x12 close-up x_hat column means ~ 0", sxhat.mean(0).abs().max() < 1e-6,
                                     sig(sxhat.mean(0).abs().max())),
    }
    print(f"  highlight column {hcol}: mean {mean[hcol]:.3f} std {std[hcol]:.3f} gamma {gamma[hcol]:.3f} "
          f"beta {beta[hcol]:.3f}; batch loss {loss:.4f}")
    write_json("bn_mechanics.json", {
        "_meta": meta(
            f"One real minibatch (32 train examples, seed {SEED_MECH_BATCH}) through BatchNorm layer 1 of the fully "
            f"trained BN model (gain 5/3, the BN run of full_training.json, {FULL_STEPS} steps), in training mode. "
            "Trained (not freshly initialised) so gamma/beta are visibly learned; gamma_beta_by_step shows they "
            "start at exactly 1/0 and are still near 1/0 after 5k steps. x = output of Linear(30->100, no bias), i.e. the BN input, 32 rows (examples) x 100 columns "
            "(neurons). BatchNorm in training mode: mean/var per COLUMN over the 32 rows, var BIASED (divide by "
            "N), std = sqrt(var + eps), eps=1e-5; x_hat = (x - mean)/std; y = gamma*x_hat + beta. Matrices "
            "rounded to 3 decimals, stats to 4 s.f. 'sub' = 8x12 close-up: rows 0..7, columns sub.cols "
            "(includes the highlight column), values = the 3-decimal x shown, and its stats are computed over "
            "THOSE 8 rows (self-consistent for animating 'take the column mean'), with the same gamma/beta. "
            "row labels: contexts[i] (3 chars, '.' = start/end) -> targets[i].", "mech"),
        "steps_trained": FULL_STEPS, "bn_layer": 1, "gamma_beta_by_step": gb_by_step, "eps": EPS, "batch_indices": ix.tolist(),
        "batch_loss_train_mode": sig(loss, 5),
        "contexts": contexts, "targets": targets,
        "x": mat(x), "mean": vec_sig(mean), "var": vec_sig(var), "std": vec_sig(std),
        "x_hat": mat(xhat), "y": mat(y),
        "gamma": vec_sig(gamma), "beta": vec_sig(beta),
        "running_mean": vec_sig(bn.running_mean), "running_var": vec_sig(bn.running_var),
        "highlight": {
            "col": hcol, "mean": sig(mean[hcol]), "std": sig(std[hcol]), "var": sig(var[hcol]),
            "gamma": sig(gamma[hcol]), "beta": sig(beta[hcol]),
            "x": [dec(v) for v in x[:, hcol]], "x_hat": [dec(v) for v in xhat[:, hcol]],
            "y": [dec(v) for v in y[:, hcol]],
            "x_hat_mean": sig(xhat[:, hcol].mean()), "x_hat_std": sig(xhat[:, hcol].std(unbiased=False)),
            "y_mean": sig(y[:, hcol].mean()), "y_std": sig(y[:, hcol].std(unbiased=False)),
            "selection": "argmax over columns of (|mean| + |ln std|) * (|gamma-1| + |beta|)",
        },
        "column_stats_summary": {
            "mean_range": [sig(mean.min()), sig(mean.max())], "std_range": [sig(std.min()), sig(std.max())],
            "gamma_range": [sig(gamma.min()), sig(gamma.max())], "beta_range": [sig(beta.min()), sig(beta.max())],
        },
        "sub": {
            "rows": rows, "cols": cols, "highlight_pos": cols.index(hcol),
            "contexts": contexts[:8], "targets": targets[:8],
            "x": mat(sub), "mean": vec_sig(smean), "var": vec_sig(svar), "std": vec_sig(sstd),
            "x_hat": mat(sxhat), "gamma": vec_sig(gsub), "beta": vec_sig(bsub), "y": mat(sy),
        },
        "checks": checks,
    })


# =================================================================== stage: bias cancel
def stage_bias():
    print("[bias] a Linear bias in front of BatchNorm is cancelled")
    D = data()
    mech = json.load(open(OUT / "bn_mechanics.json"))
    model = trained_bn_model()
    ix = torch.tensor(mech["batch_indices"])
    Xb, Yb = D["Xtr"][ix], D["Ytr"][ix]
    bn = model.bns()[0]
    W1 = model.linears()[0].weight.detach()
    gamma, beta = bn.weight.detach(), bn.bias.detach()
    with torch.no_grad():
        h = model.emb(Xb).view(32, -1)
        z = h @ W1.T
        res = {}
        for dtype_name, dt in (("float32", torch.float32), ("float64", torch.float64)):
            zz, gg, bb = z.to(dt), gamma.to(dt), beta.to(dt)
            y0 = F.batch_norm(zz, None, None, gg, bb, training=True, eps=EPS)
            y10 = F.batch_norm(zz + 10.0, None, None, gg, bb, training=True, eps=EPS)
            brand = torch.randn(100, generator=torch.Generator().manual_seed(5), dtype=dt) * 10
            yr = F.batch_norm(zz + brand, None, None, gg, bb, training=True, eps=EPS)
            res[dtype_name] = {"max_abs_diff_bias10": sig((y10 - y0).abs().max()),
                               "max_abs_diff_random_bias": sig((yr - y0).abs().max())}
        col_means_without = z.mean(0)[:6]
        col_means_with = (z + 10).mean(0)[:6]

    # gradient of a real bias (init 10) sitting in front of BN layer 1
    mb = copy.deepcopy(model)
    old = mb.net[0]
    newlin = nn.Linear(old.in_features, old.out_features, bias=True)
    with torch.no_grad():
        newlin.weight.copy_(old.weight)
        newlin.bias.fill_(10.0)
    mb.net[0] = newlin
    mb.train()
    with frozen_bn(mb):
        loss = F.cross_entropy(mb(Xb), Yb)
        for p in mb.parameters():
            p.grad = None
        loss.backward()
    bias_grad = newlin.bias.grad.detach()
    w_grad = newlin.weight.grad.detach()
    beta_grad = mb.bns()[0].bias.grad.detach()

    # keep training it for 1,000 steps: the bias never moves, beta does
    beta0 = mb.bns()[0].bias.detach().clone()
    train(mb, 1000, lr_fn=lambda i: 0.1, seed=SEED_BATCHES + 1)
    bias_drift = (newlin.bias.detach() - 10.0).abs().max().item()
    beta_drift = (mb.bns()[0].bias.detach() - beta0).abs().max().item()

    checks = {
        "bn_output_unchanged_by_bias_f32": check("float32 max |BN(z+10) - BN(z)|",
                                                 res["float32"]["max_abs_diff_bias10"] < 1e-4,
                                                 res["float32"]["max_abs_diff_bias10"]),
        "bn_output_unchanged_by_bias_f64": check("float64 max |BN(z+10) - BN(z)|",
                                                 res["float64"]["max_abs_diff_bias10"] < 1e-10,
                                                 res["float64"]["max_abs_diff_bias10"]),
        "bias_grad_zero": check("max |dL/db| (bias before BN)", bias_grad.abs().max() < 1e-6,
                                sig(bias_grad.abs().max())),
        "bias_does_not_move": check("max |b - 10| after 1,000 SGD steps", bias_drift < 1e-4, sig(bias_drift)),
    }
    print(f"  weight grad std {w_grad.std():.3e}, beta grad mean|.| {beta_grad.abs().mean():.3e}, "
          f"beta drift {beta_drift:.3f}")
    write_json("bias_cancel.json", {
        "_meta": meta(
            "Bias before BatchNorm is redundant. Same batch and fully trained model as bn_mechanics (BN layer 1). "
            "z = h @ W1^T (no bias). BN in train mode subtracts the per-column batch mean, so z + b gives the "
            "same output for any constant-per-neuron b. Tested with b = +10 for every neuron and with a random "
            "b ~ N(0, 10^2) per neuron, in float32 (what the model uses; the tiny residual is round-off) and "
            "float64. Gradient: a real nn.Linear bias (init 10) inserted before BN layer 1; one forward+"
            "backward on the batch (mean CE). For scale, the same layer's weight-gradient std and BN beta-"
            "gradient mean|.| are given. Then 1,000 more SGD steps (lr 0.1): the bias stays at exactly 10.0 in "
            "float32 (lr * its ~1e-8 round-off gradient is far below float32 resolution at 10), while beta moves "
            "(beta takes over the bias's job).", "bias"),
        "bias_value": 10.0,
        "bn_output_max_abs_diff": res,
        "col_means_first6": {"without_bias": vec_sig(col_means_without), "with_bias10": vec_sig(col_means_with)},
        "grad": {"bias_abs_max": sig(bias_grad.abs().max()), "bias_abs_mean": sig(bias_grad.abs().mean()),
                 "weight_grad_std": sig(w_grad.std()), "weight_grad_abs_max": sig(w_grad.abs().max()),
                 "beta_grad_abs_mean": sig(beta_grad.abs().mean())},
        "after_1000_steps": {"bias_max_abs_change": sig(bias_drift), "beta_max_abs_change": sig(beta_drift)},
        "checks": checks,
    })


# =================================================================== stage: norm axes
def stage_norm():
    print("[norm] BatchNorm vs LayerNorm vs RMSNorm on one 8x12 matrix")
    mech = json.load(open(OUT / "bn_mechanics.json"))
    x = torch.tensor(mech["sub"]["x"], dtype=torch.float64)       # 8 examples x 12 features
    eps = EPS
    bmean, bvar = x.mean(0), x.var(0, unbiased=False)
    bn = (x - bmean) / (bvar + eps).sqrt()
    lmean, lvar = x.mean(1, keepdim=True), x.var(1, unbiased=False, keepdim=True)
    ln = (x - lmean) / (lvar + eps).sqrt()
    rms = (x.pow(2).mean(1, keepdim=True) + eps).sqrt()
    rn = x / rms
    ref_bn = F.batch_norm(x, None, None, training=True, eps=eps)
    ref_ln = F.layer_norm(x, (12,), eps=eps)
    ref_rn = F.rms_norm(x, (12,), eps=eps)
    checks = {
        "bn_matches_F.batch_norm": check("BN by hand == F.batch_norm", (bn - ref_bn).abs().max() < 1e-9,
                                         sig((bn - ref_bn).abs().max())),
        "ln_matches_F.layer_norm": check("LN by hand == F.layer_norm", (ln - ref_ln).abs().max() < 1e-9,
                                         sig((ln - ref_ln).abs().max())),
        "rms_matches_F.rms_norm": check("RMS by hand == F.rms_norm", (rn - ref_rn).abs().max() < 1e-9,
                                        sig((rn - ref_rn).abs().max())),
        "bn_cols_mean0": check("BN: column means ~0", bn.mean(0).abs().max() < 1e-9),
        "ln_rows_mean0": check("LN: row means ~0", ln.mean(1).abs().max() < 1e-9),
        "rms_rows_rms1": check("RMS: row RMS ~1", (rn.pow(2).mean(1).sqrt() - 1).abs().max() < 1e-4),
    }
    write_json("norm_axes.json", {
        "_meta": meta(
            "Same 8x12 matrix as bn_mechanics.sub.x (8 examples = rows, 12 neurons = columns, real pre-BN "
            "values). BatchNorm: stats per COLUMN (down the batch). LayerNorm: stats per ROW (across one "
            "example's features). RMSNorm: per ROW, divide by sqrt(mean(x^2)+eps), no mean subtraction. "
            "Variances biased (divide by N), eps = 1e-5 for all three. No learned gamma/beta here (gamma=1, "
            "beta=0). NOTE: a real LayerNorm/RMSNorm on this layer would use all 100 features; here the row "
            "stats use the 12 features shown so the animation is self-consistent.", "norm"),
        "x": mat(x), "contexts": mech["sub"]["contexts"], "targets": mech["sub"]["targets"],
        "cols": mech["sub"]["cols"], "eps": eps,
        "batchnorm": {"axis": "column (over the batch)", "mean": vec_sig(bmean), "std": vec_sig((bvar + eps).sqrt()),
                      "out": mat(bn)},
        "layernorm": {"axis": "row (over features)", "mean": vec_sig(lmean), "std": vec_sig((lvar + eps).sqrt()),
                      "out": mat(ln)},
        "rmsnorm": {"axis": "row (over features), no centring", "rms": vec_sig(rms), "out": mat(rn),
                    "out_row_means": vec_sig(rn.mean(1))},
        "checks": checks,
    })


# =================================================================== stage: full training
def full_run(kind):
    """One full 200k-step run (called in its own subprocess by stage_full)."""
    use_bn = kind == "bn"
    D = data()
    model = MLP(use_bn=use_bn, gain=5 / 3)
    t0 = time.time()
    losses = train(model, FULL_STEPS)
    secs = time.time() - t0
    lg = np.log10(losses)
    res = {
        "kind": kind, "config": cfg_json({"use_bn": use_bn, "gain": 5 / 3}), "n_params": n_params(model),
        "steps": FULL_STEPS, "seconds": round(secs, 1),
        "log10_loss_mean_per_1000": [dec(v, 4) for v in lg.reshape(-1, 1000).mean(1)],
        "loss_mean_per_1000": [dec(v, 4) for v in losses.reshape(-1, 1000).mean(1)],
        "log10_loss_every_100th": [dec(v, 4) for v in lg[::100]],
        "log10_loss_first_1000": [dec(v, 4) for v in lg[:1000]],
        "loss_first_step": dec(losses[0], 4),
        "final_eval_mode": {s: dec(split_loss(model, D[f"X{s}"], D[f"Y{s}"]), 4) for s in ("tr", "dev", "te")},
        "samples_eval_mode": sample_names(model, 10),
    }
    if use_bn:
        cal = calibrated_copy(model, D["Xtr"])
        res["final_calibrated_stats"] = {s: dec(split_loss(cal, D[f"X{s}"], D[f"Y{s}"]), 4)
                                         for s in ("tr", "dev", "te")}
        res["running_vs_calibrated_max_abs_diff"] = [
            {"mean": sig((a.running_mean - b.running_mean).abs().max()),
             "var_rel": sig(((a.running_var - b.running_var).abs() / b.running_var).max())}
            for a, b in zip(model.bns(), cal.bns())]
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CACHE / f"full_{kind}.pt")
    json.dump(res, open(CACHE / f"full_{kind}.json", "w"))
    print(f"  [{kind}] {FULL_STEPS} steps in {secs:.0f}s  final eval {res['final_eval_mode']}")


def stage_full(force=False):
    print(f"[full] {FULL_STEPS}-step training, BN vs no-BN (2 parallel processes)")
    kinds = ["bn", "nobn"]
    todo = [k for k in kinds if force or not (CACHE / f"full_{k}.json").exists()]
    procs = [subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), "_fullrun", k]) for k in todo]
    for p in procs:
        if p.wait() != 0:
            raise SystemExit("full run failed")
    runs = {k: json.load(open(CACHE / f"full_{k}.json")) for k in kinds}
    bn, nobn = runs["bn"], runs["nobn"]
    checks = {
        "bn_params": check("BN params 47,024", bn["n_params"] == 47024, bn["n_params"]),
        "bn_first_loss": check("BN first-step loss ~3.3", abs(bn["loss_first_step"] - 3.3) < 0.1, bn["loss_first_step"]),
        "nobn_first_loss": check("no-BN first-step loss ~3.3", abs(nobn["loss_first_step"] - 3.3) < 0.1,
                                 nobn["loss_first_step"]),
    }
    for k in kinds:
        print(f"  {k}: eval {runs[k]['final_eval_mode']}  samples {runs[k]['samples_eval_mode']}")
    if "final_calibrated_stats" in bn:
        print(f"  bn calibrated: {bn['final_calibrated_stats']}")
    write_json("full_training.json", {
        "_meta": meta(
            f"Full runs, gain 5/3, batch 32, plain SGD, {FULL_STEPS} steps, lr 0.1 then 0.01 from step "
            f"{LR_DECAY_STEP} (no step reduction was needed: ~1 min per run on CPU). log10_loss_mean_per_1000[k] = "
            "mean of log10(minibatch loss) over steps 1000k..1000k+999 (Karpathy's plot); "
            "loss_mean_per_1000 = plain mean loss. log10_loss_every_100th = raw noisy per-step value at steps "
            "0,100,... final_eval_mode = model.eval() loss on full splits (tr/dev/te) with the running stats; "
            "final_calibrated_stats (BN) = Karpathy's post-training calibration: BN mean/var recomputed over the "
            "whole training set. samples: 10 names, eval mode, torch.Generator seed 2147483657.", "full"),
        "dataset": dataset_info(), "lr_schedule": {"0": 0.1, str(LR_DECAY_STEP): 0.01},
        "runs": runs, "checks": checks,
    })


# =================================================================== stage: jitter
def stage_jitter():
    print("[jitter] one example, 50 different batches (train mode) vs eval mode")
    D = data()
    if not (CACHE / "full_bn.pt").exists():
        stage_full()
    model = MLP(use_bn=True, gain=5 / 3)
    model.load_state_dict(torch.load(CACHE / "full_bn.pt", weights_only=True))
    Xtr, Ytr, stoi = D["Xtr"], D["Ytr"], D["stoi"]
    g = torch.Generator().manual_seed(SEED_JITTER)
    others = [torch.randint(0, Xtr.shape[0], (31,), generator=g) for _ in range(50)]
    L_A, L_B = 0, 4   # BN layers 1 and 5 (0-based index into model.bns())

    @torch.no_grad()
    def run_train_mode(x, y):
        """Return (bn1 output row 0, bn5 output row 0, p_true row 0, argmax row 0) for each of the 50 batches."""
        b1, b5, pt, am = [], [], [], []
        with frozen_bn(model):
            model.train()
            for o in others:
                cap = {}
                logits = model(torch.cat([x[None], Xtr[o]]), capture=cap)
                p = F.softmax(logits[0], 0)
                b1.append(cap["bn"][L_A][0])
                b5.append(cap["bn"][L_B][0])
                pt.append(p[y].item())
                am.append(int(p.argmax()))
        return torch.stack(b1), torch.stack(b5), np.array(pt), am

    @torch.no_grad()
    def run_eval(x, y, m=model):
        m.eval()
        cap = {}
        p = F.softmax(m(x[None], capture=cap)[0], 0)
        return cap["bn"][L_A][0], cap["bn"][L_B][0], p[y].item(), int(p.argmax())

    # candidate examples: every position of a few well-known names that are in the TRAINING split
    train_words = set(D["shuffled"][:D["n1"]])
    cands = []
    for w in ["emma", "olivia", "ava", "isabella", "sophia", "charlotte", "mia", "amelia", "harper", "evelyn"]:
        if w not in train_words:
            continue
        ctx = [0, 0, 0]
        for ch in w + ".":
            cands.append((w, torch.tensor(ctx), stoi[ch]))
            ctx = ctx[1:] + [stoi[ch]]
    best = None
    for w, x, y in cands:
        pe = run_eval(x, y)[2]
        if not (0.2 <= pe <= 0.8):
            continue
        s = run_train_mode(x, y)[2].std()
        if best is None or s > best[0]:
            best = (s, w, x, y)
    _, word, x0, y0 = best
    b1, b5, pt, am = run_train_mode(x0, y0)
    e1, e5, pe, ame = run_eval(x0, y0)
    cal = calibrated_copy(model, Xtr)
    c1, c5, pc, _ = run_eval(x0, y0, cal)
    n1 = [int(i) for i in b1.std(0).argsort(descending=True)[:4]]
    n5 = [int(i) for i in b5.std(0).argsort(descending=True)[:4]]

    # how typical is that? 300 random training examples, same 50 batches
    gt = torch.Generator().manual_seed(SEED_JITTER + 1)
    rnd = torch.randint(0, Xtr.shape[0], (300,), generator=gt)
    stds, bn1_sd, bn5_sd, absdev, meandev = [], [], [], [], []
    for i in rnd:
        bb1, bb5, ptr, _ = run_train_mode(Xtr[i], int(Ytr[i]))
        ee1, ee5, pev, _ = run_eval(Xtr[i], int(Ytr[i]))
        stds.append(ptr.std())
        absdev.append(np.abs(ptr - pev).mean())
        meandev.append(abs(ptr.mean() - pev))
        bn1_sd.append(bb1.std(0).median().item())
        bn5_sd.append(bb5.std(0).median().item())

    # batch size 1 in training mode is an error
    try:
        with frozen_bn(model):
            model.train()
            model(Xtr[:1])
        err = None
    except Exception as ex:  # noqa: BLE001
        err = f"{type(ex).__name__}: {ex}"
    checks = {"batch1_train_raises": check("training-mode forward with batch size 1 raises", err is not None, err)}
    itos = D["itos"]
    print(f"  example '{ctx_str(x0)}' -> '{itos[y0]}' (from '{word}'): eval p={pe:.4f}; train-mode p "
          f"mean {pt.mean():.4f} std {pt.std():.4f} range [{pt.min():.4f}, {pt.max():.4f}]")
    print(f"  typical (300 random): median std of p_true {np.median(stds):.4f}")
    write_json("jitter.json", {
        "_meta": meta(
            "Batch coupling ('jitter'). Fully trained BN model (full_training.json BN run). One fixed training "
            "example is placed in 50 different batches (row 0 + 31 random training examples, seed 99) and pushed "
            "through in TRAIN mode (batch statistics; running stats untouched). For each batch: its BN output "
            "at BN layer 1 and BN layer 5 (the last hidden BN) for 4 neurons (the 4 with the largest spread across "
            "batches, chosen for visibility) and p(true next char). eval = model.eval() (running stats, no batch "
            "dependence) for the same example; eval_calibrated = eval mode with BN stats recomputed over the whole "
            "training set (Karpathy's calibration). The example was selected among every position of a few common "
            "names in the training split as the one with the largest p_true spread among those with eval "
            "p in [0.2, 0.8] -- i.e. a vivid case; 'typical' gives the same measures over 300 random "
            "training examples for honest narration.", "jitter"),
        "example": {"word": word, "context": ctx_str(x0), "target": itos[y0], "target_index": y0},
        "n_batches": 50,
        "p_true_train_mode": [dec(v, 4) for v in pt], "argmax_train_mode": [itos[a] for a in am],
        "p_true_eval": dec(pe, 4), "argmax_eval": itos[ame], "p_true_eval_calibrated": dec(pc, 4),
        "p_true_summary": {"mean": dec(pt.mean(), 4), "std": dec(pt.std(), 4), "min": dec(pt.min(), 4),
                           "max": dec(pt.max(), 4)},
        "bn_layer1": {"neurons": n1, "train_mode": mat(b1[:, n1]), "eval": [dec(e1[n]) for n in n1],
                      "eval_calibrated": [dec(c1[n]) for n in n1],
                      "std_across_batches": [sig(b1[:, n].std()) for n in n1]},
        "bn_layer5": {"neurons": n5, "train_mode": mat(b5[:, n5]), "eval": [dec(e5[n]) for n in n5],
                      "eval_calibrated": [dec(c5[n]) for n in n5],
                      "std_across_batches": [sig(b5[:, n].std()) for n in n5]},
        "typical_300_random_examples": {
            "median_std_p_true": sig(np.median(stds)), "p90_std_p_true": sig(np.quantile(stds, 0.9)),
            "median_mean_abs_dev_from_eval_p_true": sig(np.median(absdev)),
            "median_abs_gap_train_mode_mean_vs_eval_p_true": sig(np.median(meandev)),
            "median_bn1_output_std_across_batches": sig(np.median(bn1_sd)),
            "median_bn5_output_std_across_batches": sig(np.median(bn5_sd)),
        },
        "batch_size_1_train_mode_error": err,
        "checks": checks,
    })


# =================================================================== stage: running stats
def stage_running():
    steps, every, true_every, dense = 10_000, 10, 50, 200
    print(f"[running] running stats vs true train-set stats over {steps} steps")
    D = data()
    Xtr, Ytr, Xdev, Ydev = D["Xtr"], D["Ytr"], D["Xdev"], D["Ydev"]
    model = MLP(use_bn=True, gain=5 / 3)   # momentum 0.1 (PyTorch default)
    bns = model.bns()
    ema001 = [(torch.zeros_like(b.running_mean), torch.ones_like(b.running_var)) for b in bns]  # momentum 0.001
    ema01 = [(torch.zeros_like(b.running_mean), torch.ones_like(b.running_var)) for b in bns]   # manual check of 0.1
    last_batch = {}
    active = {"on": False}

    def make_hook(k):
        def hook(mod, inp):
            if not active["on"]:
                return
            x = inp[0].detach()
            mu, var_u, var_b = x.mean(0), x.var(0, unbiased=True), x.var(0, unbiased=False)
            for store, m in ((ema001, 0.001), (ema01, 0.1)):
                rm, rv = store[k]
                rm.mul_(1 - m).add_(m * mu)
                rv.mul_(1 - m).add_(m * var_u)
            if k == 0:
                last_batch["mean"], last_batch["var_u"], last_batch["var_b"] = mu, var_u, var_b
        return hook

    hooks = [b.register_forward_pre_hook(make_hook(k)) for k, b in enumerate(bns)]
    rec = {"steps": [], "running_mean_m0.1": [], "running_var_m0.1": [], "running_mean_m0.001": [],
           "running_var_m0.001": [], "batch_mean": [], "batch_var_unbiased": []}
    true_rec = {"steps": [], "mean": [], "var": []}
    all100 = {"m01": [], "m0001": [], "true": []}
    evals = []
    eval_steps = {500, 1000, 2000, 5000, 10000}

    @torch.no_grad()
    def true_layer1():
        z = model.emb(Xtr).view(Xtr.shape[0], -1) @ model.linears()[0].weight.T
        return z.mean(0), z.var(0, unbiased=True)

    @torch.no_grad()
    def dev_loss_with(stats):
        m2 = copy.deepcopy(model)
        for b, (rm, rv) in zip(m2.bns(), stats):
            b.running_mean.copy_(rm)
            b.running_var.copy_(rv)
        return split_loss(m2, Xdev, Ydev)

    def snapshot(step):
        rec["steps"].append(step)
        rec["running_mean_m0.1"].append(bns[0].running_mean.clone())
        rec["running_var_m0.1"].append(bns[0].running_var.clone())
        rec["running_mean_m0.001"].append(ema001[0][0].clone())
        rec["running_var_m0.001"].append(ema001[0][1].clone())
        rec["batch_mean"].append(last_batch.get("mean", torch.full((100,), float("nan"))).clone())
        rec["batch_var_unbiased"].append(last_batch.get("var_u", torch.full((100,), float("nan"))).clone())

    def on_step(step, m, lr, loss):
        active["on"] = False
        if step <= dense or step % every == 0:
            snapshot(step)
        if step % true_every == 0:
            mu, var = true_layer1()
            true_rec["steps"].append(step)
            true_rec["mean"].append(mu)
            true_rec["var"].append(var)
        if step in eval_steps:
            cal = calibrated_copy(model, Xtr)
            evals.append({"step": step,
                          "dev_loss_running_m0.1": dec(split_loss(model, Xdev, Ydev), 4),
                          "dev_loss_running_m0.001": dec(dev_loss_with(ema001), 4),
                          "dev_loss_calibrated": dec(split_loss(cal, Xdev, Ydev), 4)})
            model.train()
        active["on"] = True

    snapshot(0)
    mu0, var0 = true_layer1()
    true_rec["steps"].append(0)
    true_rec["mean"].append(mu0)
    true_rec["var"].append(var0)
    active["on"] = True
    losses = train(model, steps, lr_fn=lambda i: 0.1, on_step=on_step)
    active["on"] = False
    for h in hooks:
        h.remove()

    # manual EMA (unbiased var) must reproduce PyTorch's buffers exactly; a biased-var EMA would not
    d_mean = max((b.running_mean - e[0]).abs().max().item() for b, e in zip(bns, ema01))
    d_var = max((b.running_var - e[1]).abs().max().item() for b, e in zip(bns, ema01))
    full_ck = CACHE / "full_bn.json"
    same_as_full = None
    if full_ck.exists():
        fl = json.load(open(full_ck))["log10_loss_first_1000"]
        same_as_full = float(np.max(np.abs(np.log10(losses[:1000]) - np.array(fl))))

    # choose 4 neurons of BN layer 1: largest |true mean| at the end (most travel from the 0 init)
    tm_end = true_rec["mean"][-1]
    neurons = [int(i) for i in tm_end.abs().argsort(descending=True)[:4]]

    def pick(lst, n=4):
        return [[sig(v[i], 4) for i in neurons] for v in lst]

    checks = {
        "manual_ema_matches_pytorch_mean": check("manual EMA(0.1) of batch mean == running_mean", d_mean < 1e-5,
                                                 sig(d_mean)),
        "manual_ema_unbiased_matches_pytorch_var": check("manual EMA(0.1) of UNBIASED batch var == running_var",
                                                         d_var < 1e-4, sig(d_var)),
    }
    if same_as_full is not None:
        checks["same_trajectory_as_full_bn_run"] = check(
            "first 1,000 losses identical to the full BN run (max |dlog10|, stored at 4 dp)", same_as_full < 1e-3,
            sig(same_as_full))
    tm, tv = true_rec["mean"][-1], true_rec["var"][-1]
    err_end = {
        "m0.1_mean_abs_err_median": sig((bns[0].running_mean - tm).abs().median()),
        "m0.001_mean_abs_err_median": sig((ema001[0][0] - tm).abs().median()),
        "m0.1_var_rel_err_median": sig(((bns[0].running_var - tv).abs() / tv).median()),
        "m0.001_var_rel_err_median": sig(((ema001[0][1] - tv).abs() / tv).median()),
    }
    for e in evals:
        print(f"  step {e['step']:>6}: dev loss  m=0.1 {e['dev_loss_running_m0.1']}  m=0.001 "
              f"{e['dev_loss_running_m0.001']}  calibrated {e['dev_loss_calibrated']}")
    print(f"  neurons {neurons}; end-of-run errors vs true: {err_end}")
    write_json("running_stats.json", {
        "_meta": meta(
            f"BN model, gain 5/3, lr 0.1, batch 32, {steps} steps (same seed/batches as the full BN run, so this "
            "is its first 10k steps). BatchNorm layer 1, 4 neurons (largest |true mean| at the end). "
            "running_*_m0.1 = PyTorch's buffers (momentum=0.1: running = 0.9*running + 0.1*batch_stat; "
            "running_var uses the UNBIASED batch var). running_*_m0.001 = the same EMA with momentum 0.001 "
            "(Karpathy's hand-written 0.999/0.001; note his version tracked std, this tracks var like PyTorch), "
            "computed from the same batch stats; both start at mean 0 / var 1. batch_* = the stats of that "
            f"step's minibatch. Series sampled at every step for steps 0..{dense}, then every {every} steps "
            f"(index with 'steps'). true = mean / var of the BN layer-1 input over all training examples with "
            f"the weights at that step, every {true_every} steps. dev_loss_checkpoints: eval-mode dev loss using "
            "each set of statistics in ALL 6 BN layers (calibrated = exact train-set stats).", "running"),
        "bn_layer": 1, "neurons": neurons, "steps_total": steps,
        "series": {"steps": rec["steps"], **{k: pick(v) for k, v in rec.items() if k != "steps"}},
        "true": {"steps": true_rec["steps"], "mean": pick(true_rec["mean"]), "var": pick(true_rec["var"])},
        "end_of_run_error_vs_true_all100": err_end,
        "dev_loss_checkpoints": evals,
        "train_loss_mean_last1000": dec(losses[-1000:].mean(), 4),
        "checks": checks,
    })


# =================================================================== main
STAGES = {
    "tanh": stage_tanh, "init": stage_init, "depth": stage_depth, "update": stage_update, "full": None,
    "mech": stage_mech, "bias": stage_bias, "norm": stage_norm, "jitter": stage_jitter,
    "running": stage_running,
}

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "_fullrun":
        full_run(sys.argv[2])
        sys.exit(0)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="*", default=list(STAGES), help=f"subset of {list(STAGES)}")
    ap.add_argument("--force", action="store_true", help="re-run cached trainings (full, mech checkpoint)")
    args = ap.parse_args()
    if args.force:
        for f in CACHE.glob("mech_bn_*.pt"):
            f.unlink()
    for s in args.stages:
        t0 = time.time()
        if s == "full":
            stage_full(force=args.force)
        else:
            STAGES[s]()
        print(f"  ({s}: {time.time() - t0:.1f}s)\n")
