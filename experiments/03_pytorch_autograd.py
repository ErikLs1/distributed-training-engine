import runpy
from pathlib import Path

import numpy as np
import torch

# Load step 2's data, starting weights and functions (its training doesn't run)
step2 = runpy.run_path(str(Path(__file__).with_name("02_backprop.py")))
start = step2["params"]

X = torch.tensor(step2["X"])
y = torch.tensor(step2["y"])
params = {
    name: torch.tensor(value, requires_grad=True) for name, value in start.items()
}


def forward(p):
    h = torch.tanh(X @ p["W1"] + p["b1"])   # layer 1
    pred = h @ p["W2"] + p["b2"]            # layer 2
    loss = torch.mean((pred - y) ** 2)
    return loss, pred


# Check: does PyTorch get the same gradients as your step 2 code?
loss, _ = forward(params)
loss.backward()

_, h_np, pred_np = step2["forward"](start)
manual = step2["backward"](start, h_np, pred_np)
for name in params:
    diff = np.max(np.abs(params[name].grad.numpy() - manual[name]))
    print(f"{name}: biggest difference {diff:.1e}")

# Train, letting PyTorch do the bookkeeping
optimizer = torch.optim.SGD(params.values(), lr=0.1)

for step in range(501):
    optimizer.zero_grad()      # clear old gradients (PyTorch adds to them otherwise)
    loss, pred = forward(params)
    loss.backward()            # compute new gradients
    optimizer.step()           # update: param -= 0.1 * gradient
    if step % 100 == 0:
        print(f"step {step:4d}  loss {loss.item():.4f}")

print("predictions:", pred.detach().numpy().ravel().round(2), " targets:", y.numpy().ravel())
