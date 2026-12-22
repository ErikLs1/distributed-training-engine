import numpy as np

# XOR
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

rng = np.random.default_rng(0);
params = {
    "W1": rng.normal(size=(2, 4)), # layer 1: 2 inputs -> 4 hidden
    "b1": np.zeros(4),
    "W2": rng.normal(size=(4, 1)), # layer 2: 4 hidden -> 1 output
    "b2": np.zeros(1),
}

def forward(p):
    h = np.tanh(X @ p["W1"] + p["b1"]) # layer 1
    pred = h @ p["W2"] + p["b2"]       # layer 2
    loss = np.mean((pred - y) ** 2)
    return loss, h, pred

def backward(p, h, pred):
    # Walk backward from the loss, one layer at a time
    d_pred = 2 * (pred - y) / len(X) # how the loss changes with pred
    grads = {
        "W2": h.T @ d_pred,
        "b2": d_pred.sum(axis=0),
    }
    d_h = d_pred @ p["W2"].T  # send the error back to layer 1
    d_pre = d_h * (1 - h ** 2)  # through tanh (its slope is 1 - tanh^2)
    grads["W1"] = X.T @ d_pre
    grads["b1"] = d_pre.sum(axis=0)
    return grads

def numerical_gradient(p, name, eps=1e-6):
    grad = np.zeros_like(p[name])
    for i in np.ndindex(p[name].shape):
        old = p[name][i]
        p[name][i] = old + eps
        loss_up = forward(p)[0]
        p[name][i] = old - eps
        loss_down = forward(p)[0]
        p[name][i] = old
        grad[i] = (loss_up - loss_down) / (2 * eps)
    return grad


# Runs only when you start this file directly, not when step 3 loads it
if __name__ == "__main__":
    loss, h, pred = forward(params)
    grads = backward(params, h, pred)
    for name in params:
        diff = np.max(np.abs(grads[name] - numerical_gradient(params, name)))
        print(f"{name}: biggest difference {diff:.1e}")

    # Train
    for step in range(501):
        loss, h, pred = forward(params)
        grads = backward(params, h, pred)
        for name in params:
            params[name] -= 0.1 * grads[name]
        if step % 100 == 0:
            print(f"step {step:4d}  loss {loss:.4f}")

    print("predictions:", pred.ravel().round(2), " targets:", y.ravel())
