import random
from nn import MLP
from sklearn.datasets import make_moons
from matplotlib import pyplot as plt

# --- data ---
X, y = make_moons(n_samples=100, noise=0.1, random_state=1)
X = X.tolist()                              # numpy → plain Python floats (safer with Value math)
y = [1.0 if t == 1 else -1.0 for t in y]    # labels 0/1 → -1/+1, so prediction = sign of the score

# --- hyperparameters (shared by every run so the comparison is fair) ---
nn_in = 2
epochs = 100
batch_size = 32
lr_start, lr_end = 0.1, 0.01                # linear decay: big steps early, small steps to settle at the end


def lr_at(epoch):
    """Linear decay from lr_start (epoch 0) to lr_end (last epoch)."""
    return lr_start - (lr_start - lr_end) * epoch / (epochs - 1)


def train(nn_out, name):
    random.seed(0)  # reset per run: same starting randomness for baseline and MLP
    model = MLP(nn_in, nn_out)
    print(f"{'#'*10} {name}: MLP({nn_in}, {nn_out}), {len(model.parameters())} params {'#'*10}")

    for epoch in range(epochs):
        lr = lr_at(epoch)

        # shuffle indices (not X and y separately) so each X[i] stays paired with y[i]
        idx = list(range(len(X)))
        random.shuffle(idx)

        for start in range(0, len(idx), batch_size):
            batch = idx[start:start + batch_size]       # last batch may be smaller; that's fine

            loss = sum((model(X[i]) - y[i])**2 for i in batch) / len(batch)

            model.zero_grad()
            loss.backward()
            for p in model.parameters():
                p.data -= lr * p.grad

        if epoch % 10 == 0 or epoch == epochs - 1:
            correct = sum((model(X[i]).data > 0) == (y[i] > 0) for i in range(len(X)))
            print(f"epoch {epoch:3d}  lr {lr:.3f}  last batch loss {loss.data:.4f}  train acc {correct / len(X):.0%}")

    return model


baseline = train([1], "BASELINE (linear)")
model = train([16, 16, 1], "MLP")
