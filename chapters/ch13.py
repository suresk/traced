"""Chapter 13: The chain rule, backwards.

Run it from the code/ directory: python chapters/ch13.py
"""

# @listing rates
print(f"b per unit of a  {(3 * 2.001 - 3 * 2.0) / 0.001:.3f}")
print(f"c per unit of b  {(6.001 ** 2 - 6.0 ** 2) / 0.001:.3f}")
print(f"c per unit of a  {((3 * 2.001) ** 2 - (3 * 2.0) ** 2) / 0.001:.3f}")
# @end

assert abs(6.001 ** 2 - 6.0 ** 2 - 0.012001) < 1e-9

# @listing toy
import torch

a = torch.tensor(2.0, requires_grad=True)
b = 3 * a
c = b ** 2
c.backward()
print(b, c)
print(a.grad)
# @end

# @listing setup
import torch.nn.functional as F
from torchvision import datasets

import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from cnn import Net

torch.set_printoptions(sci_mode=False)
test = datasets.MNIST("data", train=False, download=True)
x = (test.data[406:407].float() / 255).unsqueeze(1)
y = test.targets[406:407]
model = Net()
model.load_state_dict(torch.load("weights/cnn.pt"))

a1 = model.conv1(x)
r1 = F.relu(a1)
h1 = F.max_pool2d(r1, 2)
a2 = model.conv2(h1)
r2 = F.relu(a2)
h2 = F.max_pool2d(r2, 2)
v = h2.flatten(start_dim=1)
z = model.fc(v)
loss = F.cross_entropy(z, y)
for t in (a1, r1, h1, a2, r2, h2, v, z):
    t.retain_grad()
loss.backward()
print(loss)
print(model.conv1.weight.grad[7, 0, 2, 2])
# @end

assert abs(model.conv1.weight.grad[7, 0, 2, 2].item() - 0.9487) < 1e-3

# @listing logit-nudge
zd = z.detach().double()[0]


def loss_of(logits):
    return (torch.logsumexp(logits, dim=0) - logits[5]).item()


print("logit  slope")
for k in (9, 5, 8):
    nudged = zd.clone()
    nudged[k] += 0.001
    print(f"{k:<7}{(loss_of(nudged) - loss_of(zd)) / 0.001:.4f}")
# @end

assert abs(loss_of(zd) - loss.item()) < 1e-5

# @listing logits
p = torch.softmax(z.detach(), dim=1)
print(z.grad)
print(p)
# @end

t = torch.zeros(1, 10)
t[0, 5] = 1
assert torch.allclose(z.grad, p - t, atol=1e-6)
assert abs(z.grad[0, 9].item() - 0.9229) < 2e-3 and abs(z.grad[0, 5].item() + 0.9522) < 2e-3
assert z.grad.abs().max() < 1 and (z.grad[0, [0, 1, 2, 3, 4, 6, 7, 8]]).abs().max() < 0.03

# @listing small
import math

print(f"{math.exp(0.001):.7f} {math.log(1.001):.7f}")
# @end

# @listing fc-v
W = model.fc.weight.detach()
print(v.grad.shape)
print(torch.allclose(v.grad, z.grad @ W, atol=1e-6))
print(v.grad[0].argmax(), v.grad[0].max())
print(v[0, 307].detach(), W[5, 307], W[9, 307])
# @end

g307 = v.grad[0, 307].item()
assert 307 == 25 * 12 + 5 * 1 + 2 and abs(g307 - (z.grad[0] @ W[:, 307]).item()) < 1e-6
assert abs(g307 - 0.4371) < 2e-3 and abs(v[0, 307].item() - 3.1232) < 3e-3
assert abs(W[5, 307].item() + 0.1798) < 5e-4 and abs(W[9, 307].item() - 0.2863) < 5e-4
assert abs(-0.9522 * -0.1798 - 0.1712) < 5e-4 and abs(0.9229 * 0.2863 - 0.2642) < 5e-4
assert abs(g307 - 0.1712 - 0.2642 - 0.0017) < 3e-4
# Activation 307 has the largest gradient of the 400 and is not the largest value.
assert abs(3.1232 * 0.2863 - 0.89) < 5e-3 and abs(3.1232 * -0.1798 + 0.56) < 5e-3
assert v.grad[0].argmax() == 307 and (v[0] > v[0, 307]).sum() == 78 and abs(v.max().item() - 7.65) < 0.01
# 307 is the most positive gradient; one negative entry (index 234) is slightly larger in size.
assert v.grad[0].argmin() == 234 and abs(v.grad[0, 234].item() + 0.4579) < 2e-3

# @listing fc-w
print(model.fc.weight.grad.shape)
print(torch.allclose(model.fc.weight.grad, z.grad.T @ v.detach(), atol=1e-6))
print(model.fc.weight.grad[5, 307], model.fc.weight.grad[9, 307])
print((model.fc.weight.grad == 0).sum(), (v == 0).sum())
# @end

assert abs(model.fc.weight.grad[5, 307].item() + 2.974) < 5e-3 and abs(model.fc.weight.grad[9, 307].item() - 2.882) < 5e-3
assert (v == 0).sum() == 178

assert (model.fc.weight.grad == 0).sum() == 10 * (v == 0).sum()
assert torch.allclose(model.fc.bias.grad, z.grad[0], atol=1e-7)

# @listing pool
print(h2.grad.shape, r2.grad.shape)
print(r2[0, 12, 2:4, 4:6].detach())
print(h2.grad[0, 12, 1, 2])
print(r2.grad[0, 12, 2:4, 4:6])
print((r2.grad != 0).sum(), (h2.grad != 0).sum())
# @end

assert (r2.grad != 0).sum() + (r2.grad == 0).sum() == 1936 and 1936 - 400 == 1536
assert r2[0, 12, 2:4, 4:6].argmax() == 3  # the winner is at row 3, column 5 of the map

# @listing relu
print(a2[0, 12, 3, 5].detach(), a2.grad[0, 12, 3, 5])
print(torch.equal(a2.grad, r2.grad * (a2 > 0)))
print((a2 > 0).sum(), (a2.grad != 0).sum())
# @end

assert abs(a2.grad[0, 12, 3, 5].item() - 0.4371) < 2e-3

# @listing conv-one
W2 = model.conv2.weight.detach()
total, paths, live = 0.0, 0, 0
for f in range(16):
    for a in range(3):
        for b in range(3):
            g = a2.grad[0, f, 5 - a, 6 - b]
            total += g * W2[f, 7, a, b]
            paths += 1
            live += int(g != 0)
print(paths, live)
print(total, h1.grad[0, 7, 5, 6])
print(W2[12, 7, 2, 1], a2.grad[0, 12, 3, 5] * W2[12, 7, 2, 1])
# @end

assert paths == 144 and live == 16 and abs(total.item() - h1.grad[0, 7, 5, 6].item()) < 1e-6
assert abs(total.item() - 0.2102) < 1e-3 and abs(W2[12, 7, 2, 1].item() - 0.1984) < 5e-4
assert abs((a2.grad[0, 12, 3, 5] * W2[12, 7, 2, 1]).item() - 0.0867) < 5e-4

# @listing conv-back
print(h1.grad.shape)
print(torch.allclose(h1.grad, F.conv_transpose2d(a2.grad, W2), atol=1e-5))
# @end

assert torch.allclose(model.conv2.bias.grad, a2.grad.sum(dim=(0, 2, 3)), atol=1e-5)

# @listing first
print(r1[0, 7, 10:12, 12:14].detach())
print(r1.grad[0, 7, 10:12, 12:14])
print(a1[0, 7, 10, 12].detach(), a1.grad[0, 7, 10, 12])
print((a1.grad != 0).sum(), a1.grad.numel())
# @end

assert abs(a1[0, 7, 10, 12].item() - 1.7292) < 2e-3 and abs(a1.grad[0, 7, 10, 12].item() - 0.2102) < 1e-3
assert abs(h1[0, 7, 5, 6].item() - 1.7292) < 2e-3 and r1[0, 7, 10:12, 12:14].argmax() == 0
assert torch.equal(a1.grad, r1.grad * (a1 > 0))

# @listing weight
arriving = a1.grad[0, 7]
pixels = x[0, 0, 2:28, 2:28]
print(arriving.shape, pixels.shape)
print(arriving[10, 12], pixels[10, 12], arriving[10, 12] * pixels[10, 12])
print((arriving * pixels).sum())
# @end

assert abs((arriving * pixels).sum().item() - 0.9487) < 1e-3
prod = arriving * pixels
assert (arriving != 0).sum() == 128 and (prod != 0).sum() == 61
assert abs(prod[prod > 0].sum().item() - 3.03) < 0.01 and abs(prod[prod < 0].sum().item() + 2.08) < 0.01
assert (a1.grad != 0).sum() == 810 and (a2 > 0).sum() == 661 and (a2.grad != 0).sum() == 222
assert abs(prod[10, 12].item() - 0.2094) < 1e-3 and abs(x[0, 0, 12, 14].item() - 0.9961) < 1e-4
assert (prod > prod[10, 12]).sum() == 2  # the third largest of the positive products
assert torch.allclose(model.conv1.bias.grad[7], arriving.sum(), atol=1e-5)
assert abs(model.conv1.bias.grad[7].item() - 0.4902) < 1e-3

# @listing filter
print(F.conv2d(x, a1.grad[:, 7:8])[0, 0])
print(model.conv1.weight.grad[7, 0])
# @end

assert torch.allclose(F.conv2d(x, a1.grad[:, 7:8])[0, 0], model.conv1.weight.grad[7, 0], atol=1e-5)

# @listing graph
made = {"a1": a1, "r1": r1, "h1": h1, "v": v, "z": z, "loss": loss}
for name, t in made.items():
    print(f"{name:6}{type(t.grad_fn).__name__}")
# @end

# (was @listing accumulate; Exercise 13.3 runs the same experiment)
before = model.conv1.weight.grad[7, 0, 2, 2].item()
F.cross_entropy(model(x), y).backward()
assert abs(model.conv1.weight.grad[7, 0, 2, 2].item() - 2 * before) < 1e-6  # backward() adds
model.zero_grad()
assert model.conv1.weight.grad is None  # zero_grad() resets to None, not to zeros

# @listing input
image = x.clone().requires_grad_()
F.cross_entropy(model(image), y).backward()
print(image.grad.shape)
print(image.grad.abs().max(), divmod(image.grad.abs().argmax().item(), 28))
inked = x.clone()
inked[0, 0, 8, 18] = 1.0
print(x[0, 0, 8, 18], F.cross_entropy(model(inked), y).detach())
# @end

assert image.grad[0, 0, 8, 18] > 0 and abs(F.cross_entropy(model(inked), y).item() - 3.9967) < 5e-3
assert abs(torch.softmax(model(inked), dim=1)[0, 9].item() - 0.9617) < 2e-3

# @listing field
seven = (test.data[:1].float() / 255).unsqueeze(1).requires_grad_()
feats = F.max_pool2d(F.relu(model.conv1(seven)), 2)
feats = F.max_pool2d(F.relu(model.conv2(feats)), 2)
feats[0, 2, 1, 1].backward()
touched = seven.grad[0, 0] != 0
print(touched.sum())
print(touched.any(dim=1).nonzero().flatten())
# @end

assert touched.sum() == 57 and touched.any(dim=1).nonzero().flatten().tolist() == list(range(6, 14))
assert touched.any(dim=0).nonzero().flatten().tolist() == list(range(6, 14))


def bar(img):
    with torch.no_grad():
        f1 = F.max_pool2d(F.relu(model.conv1(img)), 2)
        return F.max_pool2d(F.relu(model.conv2(f1)), 2)[0, 2, 1, 1].item()


# The seven pixels of Chapter 9's 8 x 8 block with a zero gradient. For five of them a
# tiny increase does change the value: they feed pooling blocks whose values are tied.
missed = [(i, j) for i in range(6, 14) for j in range(6, 14) if not touched[i, j]]
moved = []
for i, j in missed:
    img = seven.detach().clone()
    img[0, 0, i, j] += 0.001
    moved.append(bar(img) != bar(seven.detach()))
assert len(missed) == 7 and sum(moved) == 5, (missed, moved)

# ---- Change it and predict: the answers' listings ----

# @listing ans-toy
u = torch.tensor(1.5, requires_grad=True)
out = torch.relu(4 * u - 2) ** 2
out.backward()
print(out, u.grad)
u2 = torch.tensor(0.4, requires_grad=True)
out2 = torch.relu(4 * u2 - 2) ** 2
out2.backward()
print(out2, u2.grad)
# @end

# @listing ans-dead
dead = Net()
dead.load_state_dict(torch.load("weights/cnn.pt"))
with torch.no_grad():
    dead.conv1.bias[2] = -10.0
F.cross_entropy(dead(x), y).backward()
print(dead.conv1.weight.grad[2, 0])
print(dead.conv1.bias.grad[2], dead.conv2.weight.grad[:, 2].abs().max())
# @end

# No patch of pixels between 0 and 1 can lift the dead filter's output above zero.
assert dead.conv1.weight[2].clamp(min=0).sum() < 10

# @listing ans-twice
model.zero_grad()
F.cross_entropy(model(x), y).backward()
once = model.fc.bias.grad.clone()
F.cross_entropy(model(x), y).backward()
print(torch.allclose(model.fc.bias.grad, 2 * once))
# @end
