"""Chapter 5: One patch, one filter.

Run it from the code/ directory: python chapters/ch05.py
"""

# @listing patch
import torch
from torchvision import datasets

torch.set_printoptions(sci_mode=False)
test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
patch = f[8:11, 7:10]
print(patch)
# @end

# @listing filter
k = torch.tensor([[1.0, 1.0, 1.0],
                  [0.0, 0.0, 0.0],
                  [-1.0, -1.0, -1.0]])
print(patch * k)
print((patch * k).sum())
# @end

assert abs((patch * k).sum().item() - 2.9882) < 1e-4 and abs(3 * 254 / 255 - 2.9882) < 1e-4

# @listing respond
def respond(r, c):
    return (f[r:r + 3, c:c + 3] * k).sum()

print(respond(8, 7), respond(6, 7))
print(respond(2, 2), respond(7, 7), respond(14, 15))
# @end

assert abs(respond(6, 7).item() + 2.9882) < 1e-4 and respond(2, 2).item() == 0
assert abs(respond(7, 7).item() - 0.7647) < 1e-4 and abs(respond(14, 15).item() + 0.6039) < 1e-4

every = torch.stack([torch.stack([respond(r, c) for c in range(26)]) for r in range(26)])
assert every.numel() == 676 and every.argmax().item() == 8 * 26 + 7 and every.argmin().item() == 6 * 26 + 7
# 2.9882 is as large as the response gets, and position a shares it with two other positions.
assert abs(every.max().item() - respond(8, 7).item()) < 1e-6
assert ((every - every.max()).abs() < 1e-5).sum() == 3
# Position d: 1.94 of ink in the top row of its window against 1.18 in the bottom row.
assert abs(f[7, 7:10].sum().item() - 1.9412) < 1e-4 and abs(f[9, 7:10].sum().item() - 1.1765) < 1e-4
# Position e: 1.21 in the top row and 1.81 in the bottom row.
assert abs(f[14, 15:18].sum().item() - 1.2078) < 1e-4 and abs(f[16, 15:18].sum().item() - 1.8118) < 1e-4

# @listing above
print(f[6:9, 7:10])
print(f[14:17, 15:18])
# @end

# @listing dot
print(patch.flatten() @ k.flatten())
# @end

# @listing conv
import torch.nn.functional as F

x = patch.view(1, 1, 3, 3)
w = k.view(1, 1, 3, 3)
y = F.conv2d(x, w)
print(y.shape)
print(y)
# @end

# @listing learned
params = torch.load("weights/cnn.pt")
print(params["conv1.weight"].shape, params["conv1.bias"].shape)
k2 = params["conv1.weight"][2, 0]
b2 = params["conv1.bias"][2]
print(k2)
print(b2)
# @end

# @listing learned-respond
print((patch * k2).sum() + b2)
print(F.conv2d(x, k2.view(1, 1, 3, 3), b2.view(1)))
print((f[6:9, 7:10] * k2).sum() + b2, (f[2:5, 2:5] * k2).sum() + b2)
# @end

r1 = ((patch * k2).sum() + b2).item()
assert abs(r1 - 2.1595) < 2e-3 and abs(((f[6:9, 7:10] * k2).sum() + b2).item() + 2.0915) < 2e-3
assert abs(k2[0].sum().item() - 2.1990) < 2e-3 and abs(k2[2].sum().item() + 2.1136) < 2e-3
assert abs(b2.item() + 0.0067) < 2e-4
# "About 70 percent of the size": 0.72 at position a, 0.70 at position b, and the weights
# of the top and bottom rows average 0.72 in size where the hand-made filter's are 1.
assert abs(r1 / 2.9882 - 0.72) < 0.01 and abs(2.0915 / 2.9882 - 0.70) < 0.01
assert abs(k2[[0, 2]].abs().mean().item() - 0.72) < 0.01
assert (k2 > 0).sum() == 4 and abs(k2.sum().item() - 0.1225) < 2e-3

# ---- Change it and predict: the answers' listings ----

# @listing ans-flat
ones = torch.ones(3, 3)
print((ones * k).sum(), (0.3 * ones * k).sum())
print(((patch + 0.5) * k).sum())
print(k2.sum(), (ones * k2).sum() + b2)
# @end

# @listing ans-vertical
kv = k.T
print(kv)
side = f[14:17, 15:18]
print((side * kv).sum(), (side * k).sum())
print((patch * kv).sum())
# @end

# @listing ans-max
best = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
print((best * k).sum())
best2 = (k2 > 0).float()
print(best2)
print((best2 * k2).sum() + b2)
# @end

# @listing ans-flip
flipped = k.flip(0, 1)
print(flipped)
print((patch * flipped).sum())
# @end
