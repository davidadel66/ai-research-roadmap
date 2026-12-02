from nn import MLP
from sklearn.datasets import make_moons
from matplotlib import pyplot as plt


X, y = make_moons(n_samples=100, noise=0.1, random_state=1)
print(X.shape, set(y.tolist()))
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.show()
