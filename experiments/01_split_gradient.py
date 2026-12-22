import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(8, 3))
true_w = np.array([2.0, -1.0, 0.5])
y = X @ true_w

def gradient(X, y, w):
    error = X @ w - y  # how wrong each prediction is
    return 2 * X.T @ error / len(X)  # the slope: step against it to improve

w = np.zeros(3)

full = gradient(X, y, w)

# Two workers see 4 examples each, then average their gradients
worker_0 = gradient(X[:4], y[:4], w)
worker_1 = gradient(X[4:], y[4:], w)
average = (worker_0 + worker_1) / 2

print("one worker: ", full)
print("two workers:", average)
print("same?", np.allclose(full, average))

# Train using the two-worker gradient
for step in range(200):
    g0 = gradient(X[:4], y[:4], w)
    g1 = gradient(X[4:], y[4:], w)
    w -= 0.1 * (g0 + g1) / 2

print("learned w:", w.round(3))

