"""Chapter 11: Wrong is one number.

Run it from the code/ directory: python chapters/ch11.py
"""

# @listing setup
import math

import torch
import torch.nn.functional as F
from torchvision import datasets

import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from cnn import Net

torch.set_printoptions(sci_mode=False)
test = datasets.MNIST("data", train=False, download=True)
Xt = (test.data.float() / 255).unsqueeze(1)
Yt = test.targets
model = Net()
model.load_state_dict(torch.load("weights/cnn.pt"))
model.eval()
with torch.no_grad():
    Lt = model(Xt)
print(Lt.shape, (Lt.argmax(dim=1) == Yt).sum())
# @end

# @listing wrong
z = Lt[406]
print(Yt[406], z.argmax())
print(z)
p = torch.softmax(z, dim=0)
print(p)
# @end

assert Yt[406] == 5 and z.argmax() == 9
assert abs(p[9].item() - 0.9229) < 2e-3 and abs(p[5].item() - 0.0478) < 5e-4 and abs(p[8].item() - 0.0262) < 5e-4, p

# @listing loss
print(-torch.log(p[5]))
print(-torch.log(torch.softmax(Lt[0], dim=0)[7]))
# @end

loss406 = -torch.log(p[5]).item()
loss0 = -torch.log(torch.softmax(Lt[0], dim=0)[7]).item()
assert abs(loss406 - 3.0402) < 3e-3 and abs(loss0 - 0.000143) < 2e-5

# @listing table
print("p       -log p   1 - p")
for q in (0.9999, 0.99, 0.9, 0.5, 0.1, 0.0478, 0.01, 0.001):
    print(f"{q:<8}{-math.log(q):<9.4f}{1 - q:.4f}")
# @end

# @listing tiny
far = torch.tensor([0.0, 120.0])
print(torch.softmax(far, dim=0))
print(-torch.log(torch.softmax(far, dim=0)[0]))
print(torch.logsumexp(far, dim=0) - far[0])
# @end

assert torch.softmax(far, dim=0)[0] == 0 and torch.isinf(-torch.log(torch.softmax(far, dim=0)[0]))
assert abs((torch.logsumexp(far, dim=0) - far[0]).item() - 120) < 1e-4
assert 1e-53 < math.exp(-120) < 1e-51
assert torch.tensor(1e-45) > 0 and torch.tensor(1e-46) == 0  # float32's smallest positive number
assert torch.softmax(torch.tensor([0.0, 90.0]), dim=0)[0] > 0 and torch.softmax(torch.tensor([0.0, 110.0]), dim=0)[0] == 0

# @listing logsumexp
print(torch.logsumexp(z, dim=0))
print(torch.logsumexp(z, dim=0) - z[5])
print(torch.log_softmax(z, dim=0)[5])
# @end

lse = torch.logsumexp(z, dim=0).item()
assert abs(lse - 10.1859) < 3e-3 and abs(z[5].item() - 7.1456) < 3e-3 and abs(z[9].item() - 10.1056) < 3e-3
assert abs((z[9] - z[5]).item() - 2.96) < 5e-3 and lse > z.max().item()

# @listing ce
print(F.cross_entropy(z.view(1, 10), Yt[406].view(1)))
print(F.cross_entropy(Lt[:1], Yt[:1]))
# @end

# @listing ce-bug
print(F.cross_entropy(p.view(1, 10), Yt[406].view(1)))
# @end

assert abs(F.cross_entropy(p.view(1, 10), Yt[406].view(1)).item() - 2.4028) < 3e-3
# The best a doubled softmax can do with ten classes: probability 1 on the right one.
assert abs(F.cross_entropy(torch.eye(10)[5:6], Yt[406].view(1)).item() - 1.46) < 5e-3

# @listing batch
losses = F.cross_entropy(Lt, Yt, reduction="none")
print(losses.shape)
print(losses[:8])
print(losses.mean(), F.cross_entropy(Lt, Yt))
# @end

assert abs(losses.mean().item() - 0.0499) < 5e-4

# @listing spread
wrong = Lt.argmax(dim=1) != Yt
print(losses.median(), losses.max(), losses.argmax())
print((losses < 0.01).sum(), (losses > 1).sum())
print(losses[wrong].sum(), losses.sum())
print(losses[losses < 0.01].sum(), losses[losses > 1].sum())
# @end

assert (losses < 0.01).sum() == 8616 and (losses > 1).sum() == 135 and losses.argmax() == 3073
assert abs(losses[wrong].sum().item() - 346.75) < 0.5 and abs(losses.sum().item() - 499.39) < 0.5
assert abs(losses.max().item() - 7.5377) < 5e-3 and abs(346.75 / 499.39 - 0.694) < 2e-3
assert abs(losses.median().item() - 0.0002) < 5e-5 and wrong.sum() == 164
assert not wrong[losses < 0.5].any()  # Figure 11.3's caption: every loss below 0.5 is a right answer
assert abs(losses[losses < 0.01].sum().item() - 7.68) < 0.05 and abs(losses[losses > 1].sum().item() - 322.35) < 0.5
assert abs(322.35 / 499.39 - 0.645) < 2e-3 and abs(7.68 / 499.39 - 0.0154) < 2e-4
assert abs(math.exp(-7.5377) - 0.0005) < 5e-5
assert abs((499.39 - 7.68) / 10000 - 0.0492) < 5e-5 and abs(math.exp(3.0) - 20) < 0.1
assert abs(-math.log(0.9229) - 0.0803) < 2e-4 and abs(164 / 10000 - 0.016) < 5e-4

# @listing one-weight
w = model.conv1.weight
with torch.no_grad():
    old = w[7, 0, 2, 2].item()
    w[7, 0, 2, 2] = old + 0.001
    Ln = model(Xt)
    w[7, 0, 2, 2] = old
print((Ln.argmax(dim=1) == Yt).sum(), (Ln.argmax(dim=1) != Lt.argmax(dim=1)).sum())
print(f"{F.cross_entropy(Lt, Yt).item():.6f} {F.cross_entropy(Ln, Yt).item():.6f}")
# @end

assert (Ln.argmax(dim=1) != Lt.argmax(dim=1)).sum() == 0
assert abs(F.cross_entropy(Lt, Yt).item() - 0.049939) < 2e-6 and abs(F.cross_entropy(Ln, Yt).item() - 0.049952) < 2e-6
with torch.no_grad():
    assert torch.equal(model(Xt), Lt)

# @listing untrained
start = Net()
start.load_state_dict(torch.load("weights/cnn-init.pt"))
with torch.no_grad():
    L0 = start(Xt)
print(torch.softmax(L0[406], dim=0))
print(F.cross_entropy(L0, Yt), f"{math.log(10):.4f}")
print((L0.argmax(dim=1) == Yt).float().mean())
# @end

assert abs(F.cross_entropy(L0, Yt).item() - 2.2955) < 2e-3 and abs(math.log(10) - 2.3026) < 1e-4
assert abs((L0.argmax(dim=1) == Yt).float().mean().item() - 0.1373) < 5e-4
spread0 = torch.softmax(L0[406], dim=0)
assert spread0.min() > 0.09 and spread0.max() < 0.115

# ---- Change it and predict: the answers' listings ----

# @listing ans-uniform
print(f"{math.log(10):.4f} {math.log(1000):.4f} {math.log(50257):.4f}")
# @end

# @listing ans-worst
print(Yt[3073], Lt[3073].argmax())
print(torch.softmax(Lt[3073], dim=0)[1], f"{math.exp(-7.5377):.6f}")
# @end

# @listing ans-scale
print("scale  mean p  mean loss")
for scale in (0.5, 1.0, 2.0):
    scaled = scale * Lt
    right = torch.softmax(scaled, dim=1)[torch.arange(10000), Yt]
    loss = F.cross_entropy(scaled, Yt)
    print(f"{scale:<7}{right.mean().item():<8.4f}{loss.item():.4f}")
# @end

# @listing ans-flip
print(F.cross_entropy(z.view(1, 10), torch.tensor([9])))
print(F.cross_entropy(z.view(1, 10), torch.tensor([1])))
print(f"{p[1].item():.1e}", -torch.log(p[1]))
# @end

assert abs(F.cross_entropy(z.view(1, 10), torch.tensor([1])).item() - 22.2478) < 5e-3
assert abs(p[1].item() - 2.18e-10) < 2e-11 and abs(z[1].item() + 12.0620) < 3e-3
