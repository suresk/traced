"""Trains the network on 300 images only, to show overfitting (Chapter 14).

Starts from weights/cnn-init.pt, takes 200 full-batch steps at learning rate 0.2, and
every 5 steps measures the loss on the 300 training images and on 5,000 images held out
of training. Writes weights/cnn-heldout.pt: those measurements, the step at which the
held-out loss was lowest, the weights at that step and the weights at step 200.

The book loads the shipped file, so you do not need to run this. If you do, expect
different numbers: the first 50 steps are rough at this learning rate, and a difference
in the last digit between machines grows into a visibly different run.

    python train_heldout.py
"""
import copy

import torch
import torch.nn.functional as F
from torchvision import datasets

from chapters.cnn import Net

train = datasets.MNIST("data", train=True, download=True)
X, Y = (train.data.float() / 255).unsqueeze(1), train.targets

# @listing loop
xs, ys = X[:300], Y[:300]  # all this network will train on
xv, yv = X[55000:], Y[55000:]  # 5,000 images it never trains on
small = Net()
small.load_state_dict(torch.load("weights/cnn-init.pt"))  # the untrained weights
opt = torch.optim.SGD(small.parameters(), lr=0.2)
rows, best, kept = [], 99.0, None
for step in range(201):
    if step % 5 == 0:
        with torch.no_grad():
            seen, out_v = F.cross_entropy(small(xs), ys).item(), small(xv)
        held = F.cross_entropy(out_v, yv).item()
        right = (out_v.argmax(dim=1) == yv).float().mean().item()
        rows.append((step, seen, held, right))
        if held < best:
            best, kept, kept_step = held, copy.deepcopy(small.state_dict()), step
        # @hide
        last = copy.deepcopy(small.state_dict())  # ends as the weights measured at step 200
        # @show
    loss = F.cross_entropy(small(xs), ys)
    opt.zero_grad()
    loss.backward()
    opt.step()
# @end

print("step  train   held out  held-out accuracy")
for step, seen, held, right in rows:
    if step % 25 == 0:
        print(f"{step:<6}{seen:.4f}  {held:.4f}    {right:.4f}")
print(f"lowest held-out loss {best:.4f}, at step {kept_step}")
record = {"rows": rows, "kept_step": kept_step, "kept": kept, "last": last}
torch.save(record, "weights/cnn-heldout.pt")
