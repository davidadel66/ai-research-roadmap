import random
from nn import MLP
from sklearn.datasets import make_moons
from matplotlib import pyplot as plt

X, y = make_moons(n_samples=100, noise=0.1, random_state=1)
X = X.tolist()
y = [1.0 if t == 1 else -1.0 for t in y]

nn_in = 2
epochs = 100
batch_size = 32
lr_start, lr_end = 0.1, 0.01


def lr_at(epoch):
    return lr_start - (lr_start - lr_end) * epoch / (epochs - 1) # lr decay


def train(nn_out, name):
    random.seed(0)
    model = MLP(nn_in, nn_out)
    print(f"{'#'*10} {name}: MLP({nn_in}, {nn_out}), {len(model.parameters())} params {'#'*10}")

    for epoch in range(epochs):
        lr = lr_at(epoch)

        idx = list(range(len(X)))
        random.shuffle(idx)

        for start in range(0, len(idx), batch_size):
            batch = idx[start:start + batch_size]

            loss = sum((model(X[i]) - y[i])**2 for i in batch) / len(batch)

            model.zero_grad()
            loss.backward()
            for p in model.parameters():
                p.data -= lr * p.grad

        if epoch % 10 == 0 or epoch == epochs - 1:
            correct = sum((model(X[i]).data > 0) == (y[i] > 0) for i in range(len(X)))
            print(f"epoch {epoch:3d}  lr {lr:.3f}  last batch loss {loss.data:.4f}  train acc {correct / len(X):.0%}")

    return model


def accuracy(m):
    return sum((m(X[i]).data > 0) == (y[i] > 0) for i in range(len(X))) / len(X)


def plot_decision_boundaries(panels, path="decision_boundary.png", steps=60):
    blue, orange = "#2a78d6", "#eb6834"
    surface, ink, ink2, muted, axis = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"

    xs, ys = [p[0] for p in X], [p[1] for p in X]
    x_min, x_max = min(xs) - 0.5, max(xs) + 0.5
    y_min, y_max = min(ys) - 0.5, max(ys) + 0.5
    gx = [x_min + (x_max - x_min) * i / (steps - 1) for i in range(steps)]
    gy = [y_min + (y_max - y_min) * j / (steps - 1) for j in range(steps)]

    plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 4.8), sharex=True, sharey=True, facecolor=surface)

    for ax, (m, title) in zip(axes, panels):
        Z = [[m([px, py]).data for px in gx] for py in gy]

        ax.set_facecolor(surface)
        ax.contourf(gx, gy, Z, levels=[-1e9, 0, 1e9], colors=[blue, orange], alpha=0.12)
        ax.contour(gx, gy, Z, levels=[0], colors=[ink2], linewidths=2)

        for label, color, marker, name in [(-1.0, blue, "o", "class −1"), (1.0, orange, "s", "class +1")]:
            pts = [p for p, t in zip(X, y) if t == label]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=42, c=color, marker=marker,
                       edgecolors=surface, linewidths=1.2, label=name, zorder=3)

        ax.set_title(f"{title}\n{accuracy(m):.0%} train accuracy", color=ink, fontsize=12, loc="left")
        ax.tick_params(colors=muted, labelsize=9)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(axis)
            ax.spines[side].set_linewidth(0.8)
        ax.set_xlabel("x₁", color=ink2)
    axes[0].set_ylabel("x₂", color=ink2)

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=ink2, linewidth=2))
    labels.append("decision boundary (score = 0)")
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, labelcolor=ink2, fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150, facecolor=surface)
    print(f"saved {path}")


baseline = train([1], "BASELINE (linear)")
model = train([16, 16, 1], "MLP")
plot_decision_boundaries([(baseline, "Linear baseline · MLP(2, [1])"),
                          (model, "MLP(2, [16, 16, 1]) + LR decay")])
