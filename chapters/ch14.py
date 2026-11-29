"""Chapter 14: One step, then 7,504.

Run it from the code/ directory: python chapters/ch14.py
"""

# @listing setup
import torch
import torch.nn.functional as F
from torchvision import datasets

import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from cnn import Net

torch.set_printoptions(sci_mode=False)
train = datasets.MNIST("data", train=True, download=True)
test = datasets.MNIST("data", train=False, download=True)
X, Y = (train.data.float() / 255).unsqueeze(1), train.targets
Xt, Yt = (test.data.float() / 255).unsqueeze(1), test.targets
print(X.shape, Xt.shape)


def untrained():
    net = Net()
    net.load_state_dict(torch.load("weights/cnn-init.pt"))
    return net


model = untrained()
# @end

# @listing batch
xb, yb = X[:64], Y[:64]
print(yb[:10])
loss = F.cross_entropy(model(xb), yb)
loss.backward()
print(loss)
# @end

assert abs(loss.item() - 2.2996) < 2e-3
with torch.no_grad():
    p0 = torch.softmax(model(xb), dim=1)
assert 0.08 < p0.min() and p0.max() < 0.12  # every class near a tenth, for every image
assert torch.bincount(yb, minlength=10).min() == 4 and torch.bincount(yb, minlength=10).max() == 9

# @listing each
def flat_gradient(net):
    return torch.cat([p.grad.flatten() for p in net.parameters()])


single, each = untrained(), []
for i in range(64):
    single.zero_grad()
    F.cross_entropy(single(xb[i:i + 1]), yb[i:i + 1]).backward()
    each.append(flat_gradient(single))
each = torch.stack(each)
print(each.shape)
print(torch.allclose(each.mean(dim=0), flat_gradient(model), atol=1e-6))
# @end

# @listing cancel
sizes = each.norm(dim=1)
print(sizes.min(), sizes.mean(), sizes.max())
print(each.mean(dim=0).norm())
# @end

assert abs(sizes.mean().item() - 3.0337) < 2e-3 and abs(each.mean(dim=0).norm().item() - 0.3452) < 1e-3
assert 8.5 < sizes.mean() / each.mean(dim=0).norm() < 9.0  # "about a ninth"

# (was @listing pairs) Same-label pairs of images agree; different-label pairs mildly oppose.
cos = F.cosine_similarity(each[:, None], each[None, :], dim=2)
same = yb[:, None] == yb[None, :]
other = ~torch.eye(64, dtype=torch.bool)

assert abs(cos[same & other].mean().item() - 0.8983) < 2e-3 and abs(cos[~same].mean().item() + 0.0949) < 2e-3

# @listing step
print(sum((p.grad ** 2).sum() for p in model.parameters()))
before = model.conv1.weight[7, 0, 2, 2].item()
with torch.no_grad():
    for p in model.parameters():
        p -= 0.05 * p.grad
after = model.conv1.weight[7, 0, 2, 2].item()
print(f"{before:.6f} {after:.6f}")
with torch.no_grad():
    print(F.cross_entropy(model(xb), yb))
# @end

norm2 = sum((p.grad ** 2).sum().item() for p in model.parameters())
assert abs(norm2 - 0.1192) < 2e-4 and abs(0.05 * norm2 - 0.0060) < 5e-5
assert abs(2.2996 - 0.05 * norm2 - 2.2937) < 2e-4 and abs(before - 0.2747) < 5e-4

# @listing optimizer
other_net = untrained()
opt = torch.optim.SGD(other_net.parameters(), lr=0.05)
loss = F.cross_entropy(other_net(xb), yb)
opt.zero_grad()
loss.backward()
opt.step()
pairs = zip(model.parameters(), other_net.parameters())
print(all(torch.allclose(p, q, atol=1e-7) for p, q in pairs))
# @end

# @listing history
history = torch.load("weights/cnn-history.pt")
losses = history["loss"]
print(len(losses), 60000 / 64)
print(losses[:5])
print(losses[:100].mean(), losses[100:200].mean(), losses[838:938].mean())
print(losses[-938:].mean())
print(history["accuracy"])
print(losses[-938:].min(), losses[-938:].max())
# @end

assert len(losses) == 7504 and 938 * 8 == 7504 and 60000 - 937 * 64 == 32
assert abs(losses[:100].mean().item() - 1.7388) < 2e-3 and abs(losses[-938:].mean().item() - 0.0530) < 1e-3
assert abs(losses[-938:].max().item() - 0.3718) < 2e-3 and abs(losses.min().item() - 0.0017) < 2e-4
assert 200 < losses[-938:].max() / losses[-938:].min() < 230  # "a factor of about two hundred"

# @listing filters
print("step   filter 7  filter 2")
for step, filters in history["filters"].items():
    ours, edge = filters[7, 0, 2, 2].item(), filters[2, 0, 0, 0].item()
    print(f"{step:<7}{ours:.4f}    {edge:.4f}")
# @end

f0, f8 = history["filters"][0], history["filters"][7504]
moved = (f8 - f0).flatten(start_dim=1).norm(dim=1)
assert set(moved.argsort()[:2].tolist()) == {3, 4}  # filters 3 and 4 changed least
assert (f0[2, 0, 0] > 0).all() and (f0[2, 0, 2] < 0).all()  # filter 2 began with its top row up, bottom row down
assert (f0[6, 0, :, 0] > 0).all() and (f0[6, 0, :, 2] < 0).all()  # filter 6: left column up, right column down
assert abs(f8[7, 0, 2, 2].item() - 0.6583) < 1e-3 and abs(f8[2, 0, 0, 0].item() - 0.7664) < 1e-3

# @listing rates
rates = torch.load("weights/cnn-rates.pt")
print("run         first   last   test acc  dead 1st-layer filters")
for name, run in rates.items():
    first = run["loss"][:100].mean().item()
    last = run["loss"][-100:].mean().item()
    print(f"{name:12}{first:.3f}  {last:.3f}  {run['accuracy']:.4f}    {run['dead']}")
# @end

assert abs(rates["sgd 0.05"]["accuracy"] - 0.9618) < 1e-4 and abs(rates["sgd 2"]["accuracy"] - 0.1010) < 1e-4
assert abs(rates["sgd 0.005"]["accuracy"] - 0.8569) < 1e-4 and abs(rates["adam 0.001"]["accuracy"] - 0.9716) < 1e-4
assert abs(rates["sgd 0.5"]["accuracy"] - 0.9707) < 1e-4 and rates["sgd 2"]["dead"] == 3

# @listing dead
def dead(net):
    with torch.no_grad():
        a1 = F.relu(net.conv1(Xt[:1000]))
        a2 = F.relu(net.conv2(F.max_pool2d(a1, 2)))
    return [int((a.amax(dim=(0, 2, 3)) == 0).sum()) for a in (a1, a2)]
# @end

# @listing wild
torch.manual_seed(0)  # the three lines that give the recorded run's batches
wild = untrained()
order = torch.randperm(len(X))
opt = torch.optim.SGD(wild.parameters(), lr=2.0)
trace = []
print("step  loss    dead of 8  dead of 16")
for step, i in enumerate(range(0, len(X), 64), start=1):
    idx = order[i:i + 64]
    loss = F.cross_entropy(wild(X[idx]), Y[idx])
    opt.zero_grad()
    loss.backward()
    opt.step()
    trace.append(loss.item())
    if step <= 5:
        d1, d2 = dead(wild)
        print(f"{step:<6}{loss.item():.4f}  {d1}          {d2}")
# @end

# The run above is the recorded one: same losses at every step.
assert len(trace) == 938 and torch.allclose(torch.tensor(trace), rates["sgd 2"]["loss"], atol=1e-4)
assert dead(wild) == [3, 16] and abs(sum(trace) / 938 - 2.31) < 5e-3 and abs(trace[1] - 2.58) < 0.01
assert all(p.grad.abs().max() == 0 for n, p in wild.named_parameters() if n != "fc.bias")

# @listing stuck
with torch.no_grad():
    out = wild(Xt)
print(out[0])
print(wild.fc.bias.data)
print((out == out[0]).all())
print(torch.bincount(out.argmax(dim=1), minlength=10))
print((Yt == 3).sum())
# @end

assert (out.argmax(dim=1) == 3).all() and (Yt == 3).sum() == 1010
assert abs((out.argmax(dim=1) == Yt).float().mean().item() - rates["sgd 2"]["accuracy"]) < 1e-6

# @listing traintest
final = Net()
final.load_state_dict(torch.load("weights/cnn.pt"))
with torch.no_grad():
    out, out_t = final(X), final(Xt)
print("train", (out.argmax(dim=1) == Y).float().mean(), F.cross_entropy(out, Y))
print("test ", (out_t.argmax(dim=1) == Yt).float().mean(), F.cross_entropy(out_t, Yt))
# @end

assert (out.argmax(dim=1) == Y).sum() == 59115

# These two listings train as they run, so their last digits differ between platforms.
# @tolerance memorize 0.02
# @tolerance once 0.02

# @listing memorize
import copy

xs, ys = X[:300], Y[:300]  # all this network will train on
xv, yv = X[55000:], Y[55000:]  # 5,000 images it never trains on
small = untrained()
opt = torch.optim.SGD(small.parameters(), lr=0.2)
best, kept = 99.0, None
print("step  train   held out  held-out accuracy")
for step in range(201):
    if step % 25 == 0:
        with torch.no_grad():
            seen, out_v = F.cross_entropy(small(xs), ys).item(), small(xv)
        held = F.cross_entropy(out_v, yv).item()
        right = (out_v.argmax(dim=1) == yv).float().mean().item()
        print(f"{step:<6}{seen:.4f}  {held:.4f}    {right:.4f}")
        if held < best:
            best, kept, kept_step = held, copy.deepcopy(small.state_dict()), step
    loss = F.cross_entropy(small(xs), ys)
    opt.zero_grad()
    loss.backward()
    opt.step()
# @end

assert kept_step == 75 and abs(best - 0.4270) < 5e-3 and seen < 0.01 and held > best + 0.1
assert 0.86 < right < 0.89  # held-out accuracy stays near 87 percent while the held-out loss climbs

# Past step 75 the network gets no more held-out images wrong; it grows surer of its mistakes.
def wrong_loss(net):
    with torch.no_grad():
        o = net(xv)
    each_loss, miss = F.cross_entropy(o, yv, reduction="none"), o.argmax(dim=1) != yv
    return int(miss.sum()), each_loss[miss].mean().item()


early = untrained()
early.load_state_dict(kept)
n75, l75 = wrong_loss(early)
n200, l200 = wrong_loss(small)
assert n200 <= n75 and abs(l75 - 2.66) < 0.05 and abs(l200 - 4.13) < 0.05  # "about 2.7", "about 4.1"
# The prose quotes this listing loosely, because it trains as it runs: about 0.10 and under
# 0.01 on the 300 images, about 0.43 and about 0.54 on the held-out ones.
with torch.no_grad():
    assert abs(F.cross_entropy(early(xs), ys).item() - 0.10) < 0.01 and abs(held - 0.54) < 0.01

# @listing once
print(kept_step)
small.load_state_dict(kept)
with torch.no_grad():
    out_t = small(Xt)
print((out_t.argmax(dim=1) == Yt).float().mean(), F.cross_entropy(out_t, Yt))
# @end

# "About 84 percent of the test set, with a loss near 0.54."
assert 0.83 < (out_t.argmax(dim=1) == Yt).float().mean() < 0.85 and abs(F.cross_entropy(out_t, Yt).item() - 0.54) < 0.01

# ---- Change it and predict: the answers' listings ----

# @listing ans-steps
import math

for batch in (1, 32, 64, 128, 60000):
    print(batch, math.ceil(60000 / batch))
# @end

# @listing ans-predict
print("rate  predicted  measured")
for rate in (0.05, 0.5, 5):
    fresh = untrained()
    loss = F.cross_entropy(fresh(xb), yb)
    loss.backward()
    size = sum((p.grad ** 2).sum().item() for p in fresh.parameters())
    with torch.no_grad():
        for p in fresh.parameters():
            p -= rate * p.grad
        after = F.cross_entropy(fresh(xb), yb).item()
    print(f"{rate:<6}{loss.item() - rate * size:.4f}     {after:.4f}")
# @end

# @listing ans-agree
def gradient(net, rows):
    net.zero_grad()
    F.cross_entropy(net(X[rows]), Y[rows]).backward()
    return flat_gradient(net)


print("           size 1  size 2  cosine")
for name, net in (("untrained", untrained()), ("trained", final)):
    g1, g2 = gradient(net, slice(0, 64)), gradient(net, slice(64, 128))
    agree = F.cosine_similarity(g1, g2, dim=0).item()
    print(f"{name:11}{g1.norm().item():.4f}  {g2.norm().item():.4f}  {agree:.4f}")
# @end

with torch.no_grad():
    second = F.cross_entropy(final(X[64:128]), Y[64:128], reduction="none")
    first = final(X[:64]).argmax(dim=1) == Y[:64]
    wrong2 = final(X[64:128]).argmax(dim=1) != Y[64:128]
assert first.all() and wrong2.sum() == 1 and abs(second.max().item() - 5.9) < 0.1
# That one image supplies most of the second batch's gradient on the trained network.
w = 64 + int(wrong2.nonzero())
g_all, g_one = gradient(final, slice(64, 128)), gradient(final, slice(w, w + 1)) / 64
assert F.cosine_similarity(g_all, g_one, dim=0) > 0.9 and g_one.norm() > 0.85 * g_all.norm()
