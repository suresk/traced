"""Chapter 9: The receptive field.

Run it from the code/ directory: python chapters/ch09.py
"""

# @listing setup
import torch
import torch.nn.functional as F
from torchvision import datasets

torch.set_printoptions(sci_mode=False)
test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
params = torch.load("weights/cnn.pt")
W1, b1 = params["conv1.weight"], params["conv1.bias"]
W2, b2 = params["conv2.weight"], params["conv2.bias"]


def features(image):
    x = image.view(1, 1, 28, 28)
    h1 = F.max_pool2d(F.relu(F.conv2d(x, W1, b1)), 2)
    return F.max_pool2d(F.relu(F.conv2d(h1, W2, b2)), 2)


h2 = features(f)
print(h2.shape)
print(h2[0, 2, 1, 1])
# @end

# @listing field
def field(layers):
    size, jump = 1, 1
    for kernel, stride in layers:
        size += (kernel - 1) * jump
        jump *= stride
    return size, jump


net = [(3, 1), (2, 2), (3, 1), (2, 2)]
for n in range(1, 5):
    print(net[n - 1], field(net[:n]))
# @end

assert field(net) == (10, 4) and field(net[:3]) == (8, 2) and field(net[:2]) == (4, 2)
# ResNet-18's main path: a 7 x 7 convolution of stride 2, a 3 x 3 pooling of stride 2, then
# sixteen 3 x 3 convolutions in four stages, the last three stages opening with stride 2.
# That is 17 convolutions, and the field of a final position is 435 pixels, more than 224.
resnet = [(7, 2), (3, 2)] + [(3, 1)] * 4 + ([(3, 2)] + [(3, 1)] * 3) * 3
assert len(resnet) - 1 == 17 and field(resnet) == (435, 32)

# @listing mask
inside = torch.zeros(28, 28)
inside[4:14, 4:14] = 1
print(features(f * inside)[0, 2, 1, 1])
print(features(f * (1 - inside))[0, 2, 1, 1])
print((f * inside).sum(), f.sum())
# @end

assert abs(features(f * inside)[0, 2, 1, 1].item() - 7.6083) < 3e-3
assert abs((f * inside).sum().item() - 15.2275) < 1e-3
assert abs(100 / 784 - 0.13) < 0.005 and abs(15.2275 / 72.3686 - 0.21) < 0.005

# @listing measure
base = h2[0, 2, 1, 1]
change = torch.zeros(28, 28)
for r in range(28):
    for c in range(28):
        g = f.clone()
        g[r, c] = 1 - g[r, c]
        change[r, c] = features(g)[0, 2, 1, 1] - base
moved = change.abs() > 1e-6
print(moved.sum())
print(moved.any(dim=1).nonzero().flatten())
print(moved.any(dim=0).nonzero().flatten())
# @end

assert moved.sum() == 64 and moved[6:14, 6:14].all()
assert abs(change.min().item() + 1.0492) < 3e-3 and divmod(change.argmin().item(), 28) == (11, 11)

# @listing winner
x = f.view(1, 1, 28, 28)
h1 = F.max_pool2d(F.relu(F.conv2d(x, W1, b1)), 2)
a2 = F.conv2d(h1, W2, b2)
print(a2[0, 2, 2:4, 2:4])
# @end

# No single flip changes which of the four candidates wins the maximum.
for r in range(28):
    for c in range(28):
        g = f.clone()
        g[r, c] = 1 - g[r, c]
        hg = F.max_pool2d(F.relu(F.conv2d(g.view(1, 1, 28, 28), W1, b1)), 2)
        assert F.conv2d(hg, W2, b2)[0, 2, 2:4, 2:4].argmax() == 3

# @listing largest
print(change.min(), divmod(change.argmin().item(), 28))
print(f[11, 9:13], change[11, 9:13])
print(f[8, 7:12])
print(change[8, 7:12])
print((change > 0).sum(), change.max())
# @end

assert (change > 0).sum() == 10 and (change < 0).sum() == 54
assert abs(change.max().item() - 0.1158) < 3e-3

# @listing unused
print([(4 * i, 4 * i + 9) for i in range(5)])
border = f.clone()
border[26:, :] = 1.0
border[:, 26:] = 1.0
print(torch.allclose(features(border), h2, atol=1e-5))
# @end

# @listing foot
print(f[26, 9:15])
print(f[27].sum(), f[:, 26:].sum())
digits = test.data.float() / 255
outside = digits[:, 26:, :].sum(dim=(1, 2)) + digits[:, :, 26:].sum(dim=(1, 2))
print((outside > 0).sum())
# @end

assert abs(f[26].sum().item() - 2.3529) < 1e-3 and (outside > 0).sum() == 1134
foot = f.clone()
foot[26:, :] = 0
# Erasing the foot's last row changes none of the 400 values.
assert torch.allclose(features(foot), h2, atol=1e-5)

# ---- Change it and predict: the answers' listings ----

# @listing ans-third
print(field(net + [(3, 1)]), field(net + [(3, 1), (2, 2)]))
# @end

# @listing ans-five
print(field([(5, 1), (2, 2), (5, 1), (2, 2)]))
print(field([(3, 1), (3, 1)]), 2 * 3 * 3, 5 * 5)
# @end

# @listing ans-corner
corner = torch.zeros(28, 28)
corner[16:26, 16:26] = 1
print(torch.allclose(features(f * corner)[0, :, 4, 4], h2[0, :, 4, 4], atol=1e-5))
print(torch.allclose(features(f * corner)[0, :, 4, 3], h2[0, :, 4, 3], atol=1e-5))
# @end

# The values at (4, 3) change by far more than the tolerance.
assert (features(f * corner)[0, :, 4, 3] - h2[0, :, 4, 3]).abs().max() > 1

# @listing ans-stride
print(field([(7, 2), (3, 2)]))
# @end
