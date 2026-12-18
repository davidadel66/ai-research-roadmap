"""Plumbing from makemore part 2, moved out of the episode notebooks.

names.txt -> three-letter contexts -> 80/10/10 split by names. It is the same code as
David's makemore notebooks (build_dataset, random.seed(42) shuffle), with one change:
it shuffles a COPY of the word list, so re-running a notebook cell never re-shuffles an
already shuffled list (which would change how many examples land in the training split).
"""
import random
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
# A shipped episode folder has names.txt next to this file; inside the repo it is
# roadmap/month-01/makemore/names.txt (three folders up).
NAMES = next(p for p in (HERE / "names.txt", HERE.parents[2] / "names.txt") if p.exists())


def build_dataset(words, string_to_idx, block_size=3):
    X, Y = [], []
    for word in words:
        context = [0] * block_size
        for ch in word + ".":
            X.append(context)
            Y.append(string_to_idx[ch])
            context = context[1:] + [string_to_idx[ch]]
    return torch.tensor(X), torch.tensor(Y)


def load_splits(block_size=3, seed=42):
    words = NAMES.read_text().splitlines()
    chars = sorted(set("".join(words)))
    string_to_idx = {s: i + 1 for i, s in enumerate(chars)}
    string_to_idx["."] = 0
    shuffled = list(words)
    random.Random(seed).shuffle(shuffled)        # same order as random.seed(42); random.shuffle(words)
    n1, n2 = int(0.8 * len(shuffled)), int(0.9 * len(shuffled))
    Xtr, Ytr = build_dataset(shuffled[:n1], string_to_idx, block_size)
    Xdev, Ydev = build_dataset(shuffled[n1:n2], string_to_idx, block_size)
    Xte, Yte = build_dataset(shuffled[n2:], string_to_idx, block_size)
    return Xtr, Ytr, Xdev, Ydev, Xte, Yte
