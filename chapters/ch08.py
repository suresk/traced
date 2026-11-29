"""Chapter 8: ReLU and pooling.

Run it from the code/ directory: python chapters/ch08.py
"""

# @listing setup
import torch
import torch.nn.functional as F
from torchvision import datasets

torch.set_printoptions(sci_mode=False)
test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
x = f.view(1, 1, 28, 28)
params = torch.load("weights/cnn.pt")
W1, b1 = params["conv1.weight"], params["conv1.bias"]
W2, b2 = params["conv2.weight"], params["conv2.bias"]
a1 = F.conv2d(x, W1, b1)
print(a1.shape)
print(a1[0, :, 8, 7])
# @end

# @listing relu
r1 = F.relu(a1)
print(r1.shape)
print(r1[0, :, 8, 7])
# @end

# ReLU written two other ways gives exactly the same tensor.
assert torch.equal(r1, torch.clamp(a1, min=0)) and torch.equal(r1, torch.where(a1 > 0, a1, 0.0))

# @listing zeros
print((a1 < 0).float().mean())
print((a1[0] < 0).float().mean(dim=(1, 2)))
print((a1 < -0.1).float().mean())
# @end

zero = (a1[0] < 0).float().mean(dim=(1, 2))
assert abs((a1 < 0).float().mean().item() - 0.4486) < 1e-3
assert abs(zero[2].item() - 0.846) < 1e-3 and abs(zero[3].item() - 0.101) < 1e-3
assert abs((a1 < -0.1).float().mean().item() - 0.0743) < 1e-3
# Background: the 475 positions whose 3 x 3 window holds no ink. First-layer filter 2 is
# negative at all of them (it reports its bias, -0.0067), and 78 percent of all the negative
# values in the eight maps are at background positions.
blank = F.conv2d(x, torch.ones(1, 1, 3, 3))[0, 0] == 0
assert blank.sum() == 475 and (a1[0, 2][blank] < 0).all() and abs(b1[2].item() + 0.0067) < 1e-4
share = ((a1[0] < 0) & blank).sum() / (a1[0] < 0).sum()
assert abs(share.item() - 0.783) < 5e-3

# @listing region
print(a1[0, 2, 6:10, 4:10])
print(r1[0, 2, 6:10, 4:10])
# @end

# @listing collapse
A = torch.tensor([[1.0, 2.0], [3.0, -4.0]])
B = torch.tensor([[0.0, 1.0], [1.0, -1.0]])
v = torch.tensor([1.0, 1.0])
print(A @ v)
print(B @ (A @ v))
print((B @ A) @ v)
print(B @ F.relu(A @ v))
# @end

# Two 3 x 3 convolutions with nothing between them are one 5 x 5 convolution: read the 5 x 5
# filter off by sending 25 single-pixel images through the pair (one channel, no biases).
pair = lambda image: F.conv2d(F.conv2d(image, W1[2:3]), W2[2:3, 2:3])
K5 = torch.zeros(5, 5)
for i in range(5):
    for j in range(5):
        dot = torch.zeros(1, 1, 5, 5)
        dot[0, 0, i, j] = 1
        K5[i, j] = pair(dot).item()
assert torch.allclose(pair(x), F.conv2d(x, K5.view(1, 1, 5, 5)), atol=1e-4)
# With max pooling between them (and still no ReLU) the pair is no longer linear: the output
# for a sum of two images is not the sum of the outputs.
pooled_pair = lambda image: F.conv2d(F.max_pool2d(F.conv2d(image, W1), 2), W2)
other = torch.rand(1, 1, 28, 28, generator=torch.Generator().manual_seed(0))
assert (pooled_pair(x + other) - pooled_pair(x) - pooled_pair(other)).abs().max() > 1

# @listing pool
h1 = F.max_pool2d(r1, 2)
print(h1.shape)
print(r1[0, 2, 8:10, 6:8])
print(h1[0, 2, 4, 3])
# @end

assert abs(h1[0, 2, 4, 3].item() - 2.1595) < 2e-3 and r1.numel() == 5408 and h1.numel() == 1352

# @listing pool-region
print(r1[0, 2, 6:12, 4:10])
print(h1[0, 2, 3:6, 2:5])
# @end

# @listing pool-loop
out = torch.zeros(13, 13)
for i in range(13):
    for j in range(13):
        out[i, j] = r1[0, 2, 2 * i:2 * i + 2, 2 * j:2 * j + 2].max()
print(torch.equal(out, h1[0, 2]))
# @end

# @listing shift
def first_layer(image):
    return F.relu(F.conv2d(image.view(1, 1, 28, 28), W1, b1))

r_moved = first_layer(torch.roll(f, shifts=1, dims=1))
h_moved = F.max_pool2d(r_moved, 2)
print((r_moved - r1).abs().sum() / r1.sum())
print((h_moved - h1).abs().sum() / h1.sum())
# @end

assert f[:, -2:].sum() == 0  # the ink ends at column 21, so rolling by 1 or 2 wraps only blank margin
assert abs(((r_moved - r1).abs().sum() / r1.sum()).item() - 0.3126) < 2e-3
assert abs(((h_moved - h1).abs().sum() / h1.sum()).item() - 0.2560) < 2e-3

# @listing shift-two
h_two = F.max_pool2d(first_layer(torch.roll(f, shifts=2, dims=1)), 2)
print(torch.allclose(h_two, torch.roll(h1, shifts=1, dims=3), atol=1e-6))
# @end

# Two poolings: the final maps move by exactly one cell when the digit moves four columns
# (the cells that stay on the 5 x 5 grid are compared; nothing is cut off at 4).
def _final(image):
    h = F.max_pool2d(first_layer(image), 2)
    return F.max_pool2d(F.relu(F.conv2d(h, W2, b2)), 2)


assert f[:, -4:].sum() == 0
assert torch.allclose(_final(torch.roll(f, shifts=4, dims=1))[..., 1:], _final(f)[..., :-1], atol=1e-5)
for _s in (1, 2, 3):
    assert not torch.allclose(_final(torch.roll(f, shifts=_s, dims=1))[..., 1:], _final(f)[..., :-1], atol=1e-3)

# @listing second
a2 = F.conv2d(h1, W2, b2)
r2 = F.relu(a2)
h2 = F.max_pool2d(r2, 2)
print(a2.shape, r2.shape, h2.shape)
print(h2[0, 2])
# @end

assert abs(h2[0, 2, 1, 1].item() - 7.6083) < 3e-3 and h2.numel() == 400
assert abs((a2 < 0).float().mean().item() - 0.6601) < 2e-3

# ---- Change it and predict: the answers' listings ----

# @listing ans-relu
t = torch.tensor([-2.0, -0.5, 0.5, 2.0])
print(F.relu(t))
print(F.relu(-t))
print(F.relu(t) - F.relu(-t))
# @end

# @listing ans-odd
print(11 // 2, 11 * 11 - 10 * 10)
edge = r2.clone()
edge[:, :, 10, :] = 100.0
edge[:, :, :, 10] = 100.0
print(torch.equal(F.max_pool2d(edge, 2), h2))
# @end

# @listing ans-avg
block = r1[0, 2, 8:10, 6:8]
print(block.max(), block.mean())
print(F.avg_pool2d(r1, 2)[0, 2, 4, 3])
# @end

# The largest response first-layer filter 2 can give: every positive weight on a pixel of 1.
assert abs((W1[2].clamp(min=0).sum() + b1[2]).item() - 2.44) < 0.01

# @listing ans-dead
dead = F.relu(F.conv2d(x, W1[2:3], b1[2:3] - 10))
print(dead.max(), (dead == 0).all())
# @end
