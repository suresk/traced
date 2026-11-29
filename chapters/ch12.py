"""Chapter 12: Nudge one weight.

Run it from the code/ directory: python chapters/ch12.py
"""

# @listing setup
import torch
import torch.nn.functional as F
from torchvision import datasets

import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from cnn import Net

torch.set_printoptions(sci_mode=False)
test = datasets.MNIST("data", train=False, download=True)
x = (test.data[406:407].double() / 255).unsqueeze(1)
y = test.targets[406:407]
model = Net()
model.load_state_dict(torch.load("weights/cnn.pt"))
model.double()
w = model.conv1.weight


def loss_now():
    with torch.no_grad():
        return F.cross_entropy(model(x), y).item()


print(x.shape, x.dtype, y)
print(f"{loss_now():.6f}")
# @end

# @listing weight
print(w.detach()[7, 0])
print(f"{w[7, 0, 2, 2].item():.6f}")
# @end

# @listing nudge
def loss_with(delta, index=(7, 0, 2, 2)):
    old = w[index].item()
    with torch.no_grad():
        w[index] = old + delta
    result = loss_now()
    with torch.no_grad():
        w[index] = old
    return result


base = loss_with(0.0)
moved = loss_with(0.001)
print(f"{base:.7f} {moved:.7f} {moved - base:.7f}")
print(f"{(moved - base) / 0.001:.4f}")
# @end

assert abs(base - 3.0402146) < 2e-6 and abs(moved - 3.0411634) < 2e-6
assert abs((moved - base) - 0.0009488) < 1e-6 and abs((moved - base) / 0.001 - 0.9488) < 2e-4
assert abs(w[7, 0, 2, 2].item() - 0.658262) < 2e-6

# @listing sizes
print("nudge     loss      slope")
for delta in (0.5, 0.1, 0.01, 0.001, 0.0001, 0.000001):
    slope = (loss_with(delta) - base) / delta
    print(f"{delta:<10g}{loss_with(delta):.6f}  {slope:.4f}")
# @end

# @listing predict
slope = (loss_with(0.000001) - base) / 0.000001
print("change  predicted  measured  miss")
for delta in (0.001, -0.001, -0.01, -0.05, -0.1, -0.2, -1.0):
    line, real = base + slope * delta, loss_with(delta)
    print(f"{delta:<8}{line:<11.4f}{real:<10.4f}{real - line:+.4f}")
# @end

assert abs(slope - 0.9487) < 5e-4
assert abs(loss_with(-0.05) - (base - 0.05 * slope) - 0.0027) < 2e-4
assert abs(loss_with(-0.1) - (base - 0.1 * slope) - 0.0093) < 2e-4
assert abs(loss_with(-0.2) - (base - 0.2 * slope)) < 1.5e-4 and abs(loss_with(-1.0) - 2.0412) < 2e-4

# @listing slopes
def slope_at(delta):
    return (loss_with(delta + 0.000001) - loss_with(delta)) / 0.000001


print("change  slope there")
for delta in (0.0, -0.005, -0.01, -0.05, -0.1, -0.15, -0.2):
    print(f"{delta:<8}{slope_at(delta):.4f}")
# @end

assert abs(slope_at(-0.005) - 0.9484) < 3e-4 and abs(slope_at(-0.01) - 0.8838) < 3e-4
assert abs(slope_at(-0.1) - 0.8138) < 3e-4 and abs(slope_at(-0.15) - 1.0691) < 3e-4

# @listing switches
def switches(delta):
    """Which ReLU outputs are on and which positions win each pooling."""
    old = w[7, 0, 2, 2].item()
    with torch.no_grad():
        w[7, 0, 2, 2] = old + delta
        a1 = model.conv1(x)
        h1, win1 = F.max_pool2d(F.relu(a1), 2, return_indices=True)
        a2 = model.conv2(h1)
        h2, win2 = F.max_pool2d(F.relu(a2), 2, return_indices=True)
        w[7, 0, 2, 2] = old
    return a1 > 0, win1, a2 > 0, win2


print("from    to      relu 1  pool 1  relu 2  pool 2")
for lo, hi in ((0.0, 0.001), (-0.005, -0.01), (0.0, -0.2), (0.0, -1.0)):
    changed = [(p != q).sum().item() for p, q in zip(switches(lo), switches(hi))]
    print(f"{lo:<8}{hi:<8}" + "".join(f"{n:<8}" for n in changed).rstrip())
# @end

assert [(p != q).sum().item() for p, q in zip(switches(-0.005), switches(-0.01))] == [1, 0, 0, 0]
assert sum((p != q).sum().item() for p, q in zip(switches(0.0), switches(-0.2))) == 27
assert sum((p != q).sum().item() for p, q in zip(switches(0.0), switches(-1.0))) == 160
assert sum((p != q).sum().item() for p, q in zip(switches(0.0), switches(-0.005))) == 1

# The note on 64-bit floats: in float32 the nudge moves the loss by only a few of the
# smallest steps a float32 near 3.04 can take, so the measured slope is mostly rounding. (What
# it comes out as depends on the machine, so the check is on the step size, not the slope.)
m32 = Net()
m32.load_state_dict(torch.load("weights/cnn.pt"))
with torch.no_grad():
    l32 = F.cross_entropy(m32(x.float()), y)
    step32 = (torch.nextafter(l32, l32 + 1) - l32).item()
    assert 0.9487 * 0.000001 < 5 * step32  # the expected change is under five such steps

# A parameter cannot be overwritten in place while PyTorch is recording.
try:
    w[7, 0, 2, 2] = 0.0
    raise AssertionError("expected PyTorch to refuse")
except RuntimeError:
    pass
assert abs(w[7, 0, 2, 2].item() - 0.658262) < 2e-6

# @listing backward
loss = F.cross_entropy(model(x), y)
loss.backward()
print(w.grad.shape)
print(f"{w.grad[7, 0, 2, 2].item():.4f}")
# @end

assert abs(w.grad[7, 0, 2, 2].item() - 0.9487) < 5e-4

# @listing all72
measured = torch.zeros(8, 1, 3, 3, dtype=torch.float64)
for index in [(c, 0, a, b) for c in range(8) for a in range(3) for b in range(3)]:
    measured[index] = (loss_with(0.000001, index) - base) / 0.000001
print(torch.allclose(measured, w.grad, atol=1e-4))
print(w.grad[7, 0])
# @end

# @listing shapes
print("parameter     shape           largest")
for name, p in model.named_parameters():
    print(f"{name:14}{str(tuple(p.grad.shape)):16}{p.grad.abs().max().item():.4f}")
# @end

assert sum(p.numel() for p in model.parameters()) == 5258

# @listing directions
start = [p.detach().clone() for p in model.parameters()]
grads = [p.grad for p in model.parameters()]


def drop(direction, length=0.001):
    """How far the loss falls after a move of `length` against `direction`."""
    size = sum((d ** 2).sum() for d in direction).sqrt()
    with torch.no_grad():
        for p, s, d in zip(model.parameters(), start, direction):
            p.copy_(s - length * d / size)
    after = loss_now()
    with torch.no_grad():
        for p, s in zip(model.parameters(), start):
            p.copy_(s)
    return base - after


torch.manual_seed(0)
tries = [drop([torch.randn_like(g) for g in grads]) for _ in range(1000)]
top = max(g.abs().max() for g in grads)
print(f"against the gradient     {drop(grads):.4f}")
print(f"signs only               {drop([g.sign() for g in grads]):.4f}")
print(f"largest derivative only  {drop([g * (g.abs() == top) for g in grads]):.4f}")
print(f"best of 1,000 at random  {max(tries):.4f}")
# @end

assert abs(drop(grads) - 0.0701) < 2e-4 and abs(drop([g.sign() for g in grads]) - 0.0278) < 2e-4
assert abs(drop([g * (g.abs() == top) for g in grads]) - 0.0073) < 2e-4 and abs(top.item() - 7.2835) < 1e-3
assert 25 < 0.0701 / max(tries) < 27 and sum(t > 0 for t in tries) > 400 and sum(t < 0 for t in tries) > 400
assert abs(loss_now() - base) < 1e-12

# @listing squares
squares = sum((g ** 2).sum().item() for g in grads)
print(f"{squares:.1f} {0.0001 * squares:.4f}")
# @end

assert abs(squares - 4940.9) < 5 and abs(squares ** 0.5 - 70.29) < 0.05, squares

# @listing step
Xt = (test.data.double() / 255).unsqueeze(1)
print("rate    loss on 406  test digits right")
for rate in (0.0, 0.0001, 0.001, 0.01, 0.1):
    with torch.no_grad():
        for p, s, g in zip(model.parameters(), start, grads):
            p.copy_(s - rate * g)
        right = (model(Xt).argmax(dim=1) == test.targets).sum().item()
    print(f"{rate:<8}{loss_now():<13.4f}{right}")
with torch.no_grad():
    for p, s in zip(model.parameters(), start):
        p.copy_(s)
# @end

assert abs(base - 2.5542 - 0.4860) < 2e-4 and abs(loss_now() - base) < 1e-12

# ---- Change it and predict: the answers' listings ----

# @listing ans-bias
p = torch.softmax(model(x), dim=1)[0].detach()
print(model.fc.bias.grad)
print(p)
# @end

onehot = torch.zeros(10, dtype=torch.float64)
onehot[5] = 1
assert torch.allclose(model.fc.bias.grad, p - onehot, atol=1e-9)

# @listing ans-seven
x7 = (test.data[:1].double() / 255).unsqueeze(1)
model.zero_grad()
loss7 = F.cross_entropy(model(x7), test.targets[:1])
loss7.backward()
ours, largest = w.grad[7, 0, 2, 2].item(), w.grad.abs().max().item()
print("loss      ours      largest of the 72")
print(f"{loss7.item():.6f}  {ours:.6f}  {largest:.6f}")
# @end

assert 6000 < 0.9487 / ours < 7500

# @listing ans-two
model.zero_grad()
F.cross_entropy(model(x), y).backward()
g1, g2 = w.grad[7, 0, 2, 2].item(), w.grad[6, 0, 0, 2].item()
old = w[6, 0, 0, 2].item()
with torch.no_grad():
    w[6, 0, 0, 2] = old + 0.01
    w[7, 0, 2, 2] += 0.01
together = loss_now()
with torch.no_grad():
    w[6, 0, 0, 2] = old
    w[7, 0, 2, 2] -= 0.01
print(f"{g1:.4f} {g2:.4f} {base + 0.01 * (g1 + g2):.6f} {together:.6f}")
# @end

assert abs(together - 3.041367) < 2e-6 and abs(base + 0.01 * (g1 + g2) - 3.041366) < 2e-6
