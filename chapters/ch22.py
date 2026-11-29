"""Chapter 22: A photograph through ResNet-18.

Run it from the code/ directory: python chapters/ch22.py
"""

# @listing load
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import models
from torchvision.transforms import functional as TF

torch.set_printoptions(sci_mode=False, linewidth=86)
weights = models.ResNet18_Weights.IMAGENET1K_V1
net = models.resnet18(weights=weights)
net.eval()
names = weights.meta["categories"]
print(len(names), names[949])
print(sum(p.numel() for p in net.parameters()))
# @end

assert sum(p.numel() for p in net.parameters()) == 11_689_512
assert 2200 < 11_689_512 / 5258 < 2250  # "about 2,200 times" the digit network

# @listing prepare
image = Image.open("images/strawberries.jpg")
cropped = TF.center_crop(TF.resize(image, 256), 224)
t = TF.to_tensor(cropped)
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
x = ((t - mean) / std).unsqueeze(0)
print(t.shape, x.shape)
print(t.mean(dim=(1, 2)), x[0].mean(dim=(1, 2)))
print(torch.allclose(x[0], weights.transforms()(image), atol=1e-5))
# @end

# @listing answer
with torch.no_grad():
    logits = net(x)
p = torch.softmax(logits, dim=1)[0]
print(logits.shape)
for i in p.topk(5).indices:
    print(f"{names[i]:12}{p[i].item():.4f}")
# @end

assert abs(p[949].item() - 0.9985) < 5e-4

# Forgetting the normalization: the network still says strawberry, at 0.13, and its second
# choice is "Band Aid". (A printed listing in the first revision; the text now states it.)
with torch.no_grad():
    raw = torch.softmax(net(t.unsqueeze(0)), dim=1)[0]
assert raw.argmax().item() == 949 and abs(raw[949].item() - 0.133) < 0.005
assert names[raw.topk(2).indices[1]] == "Band Aid"

# @listing meta
print(weights.meta["_metrics"]["ImageNet-1K"])
# @end

# @listing stages
print(f"{'stage':14}{'shape':20}{'values':>8}")
with torch.no_grad():
    h = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    print(f"{'conv1, pool':14}{str(tuple(h.shape)):20}{h.numel():8}")
    for name in ("layer1", "layer2", "layer3", "layer4"):
        h = getattr(net, name)(h)
        print(f"{name:14}{str(tuple(h.shape)):20}{h.numel():8}")
    maps = h
    pooled = net.avgpool(maps).flatten(start_dim=1)
    print(f"{'avgpool':14}{str(tuple(pooled.shape)):20}{pooled.numel():8}")
    print(torch.allclose(net.fc(pooled), logits, atol=1e-4))
# @end

def count(module):
    return sum(q.numel() for q in module.parameters())


# The parameter column of the chapter's table. The stem's 9,536 is the convolution's 9,408
# weights plus the 128 of its normalization layer.
assert net.conv1.weight.numel() == 9408 and count(net.bn1) == 128
rows = [count(net.conv1) + count(net.bn1)] + [
    count(getattr(net, name)) for name in ("layer1", "layer2", "layer3", "layer4", "fc")]
assert rows == [9_536, 147_968, 525_568, 2_099_712, 8_393_728, 513_000]
assert sum(rows) == 11_689_512                 # the table's six rows are the whole model
assert round(100 * rows[4] / sum(rows)) == 72  # "72 percent" in layer4

# The multiplications of one forward pass: every convolution output is in_channels * k * k
# products, and the linear layer is 512 * 1000.
seen = {}
hooks = [m.register_forward_hook(lambda m, i, o: seen.__setitem__(m, o.shape))
         for m in net.modules() if isinstance(m, nn.Conv2d)]
with torch.no_grad():
    net(x)
for hook in hooks:
    hook.remove()
mults = sum(o[1] * o[2] * o[3] * m.in_channels * m.kernel_size[0] ** 2 for m, o in seen.items())
assert len(seen) == 20 and mults + 512 * 1000 == 1_814_073_344
assert sum(1 for m in seen if m.kernel_size == (1, 1)) == 3  # 17 on the main path, 3 shortcuts
# Each stage does 0.41 to 0.46 billion of the multiplications.
for stage in (net.layer1, net.layer2, net.layer3, net.layer4):
    inside = set(stage.modules())
    work = sum(o[1] * o[2] * o[3] * m.in_channels * m.kernel_size[0] ** 2
               for m, o in seen.items() if m in inside)
    assert 0.41e9 < work < 0.465e9, work
assert abs(weights.meta["_file_size"] - 45) < 1  # "about 45 MB"

# The receptive field of a final position by Chapter 9's formula, along the main path.
field, jump = 1, 1
path = [net.conv1, net.maxpool] + [c for stage in (net.layer1, net.layer2, net.layer3, net.layer4)
                                   for b in stage for c in (b.conv1, b.conv2)]
for m in path:
    k = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
    s = m.stride if isinstance(m.stride, int) else m.stride[0]
    field, jump = field + (k - 1) * jump, jump * s
assert (field, jump) == (435, 32)

# @listing first
W = net.conv1.weight.detach()
print(W.shape)
with torch.no_grad():
    a = net.conv1(x)
print(a.shape)
print(W[28].sum(dim=(1, 2)), W[33].sum(dim=(1, 2)))
# @end

sums = W.sum(dim=(2, 3))
assert abs(sums[28, 0].item() - 4.51) < 0.02 and abs(sums[28, 1].item() + 3.81) < 0.02
assert abs(sums[33, 1].item() - 4.73) < 0.02 and sums[33, 0] < -2 and sums[33, 2] < -1.5

# @listing bn
bn = net.bn1
shape = (1, 64, 1, 1)
center, spread = bn.running_mean.view(shape), bn.running_var.view(shape)
z = (a - center) / torch.sqrt(spread + bn.eps)
by_hand = z * bn.weight.view(shape) + bn.bias.view(shape)
with torch.no_grad():
    print(torch.allclose(by_hand, bn(a), atol=1e-4))
print(z[0, 28].mean(), z[0, 33].mean())
# @end

# Channel 28 is the most above its stored average of all 64 on this photograph.
per_channel = z[0].mean(dim=(1, 2))
assert per_channel.argmax().item() == 28 and abs(per_channel[28].item() - 4.12) < 0.02
assert abs(per_channel[33].item() + 4.02) < 0.02

# @listing block
with torch.no_grad():
    inp = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    b = net.layer1[0]
    branch = b.bn2(b.conv2(F.relu(b.bn1(b.conv1(inp)))))
    out = F.relu(inp + branch)
    print(inp.shape, branch.shape)
    print(torch.allclose(out, b(inp), atol=1e-5))
# @end

# The three 1 x 1 convolutions sit on the shortcuts of the first blocks of layer2 to layer4.
assert net.layer1[0].downsample is None
assert all(getattr(net, n)[0].downsample[0].kernel_size == (1, 1) for n in ("layer2", "layer3", "layer4"))

# @listing pool
print(torch.allclose(pooled[0], maps[0].mean(dim=(1, 2)), atol=1e-5))
w = net.fc.weight[949].detach()
bias = net.fc.bias[949].detach()
print(net.fc.weight.shape, (w * pooled[0]).sum() + bias, logits[0, 949])
# @end

# @listing shift
with torch.no_grad():
    for shift in (0, 1, 2, 4, 16, 32, 64):
        moved = F.pad(x, (shift, 0))[:, :, :, :224]
        print(f"{shift:<4}{torch.softmax(net(moved), dim=1)[0, 949].item():.4f}")
# @end

with torch.no_grad():
    shifted = [torch.softmax(net(F.pad(x, (s, 0))[:, :, :, :224]), dim=1)[0, 949].item()
               for s in (1, 2, 4, 16, 32, 64)]
assert min(shifted) > 0.99 and max(shifted) < 0.9985  # "above 0.99", and never the same number

# @listing cam
cam = (w.view(512, 1, 1) * maps[0]).sum(dim=0)
print(cam.shape)
print(cam.mean() + bias)
print(cam.max(), divmod(cam.argmax().item(), 7), cam.min())
# @end

assert divmod(cam.argmax().item(), 7) == (1, 1), divmod(cam.argmax().item(), 7)
# The block of cells the text names (rows 1 and 2, columns 1 to 3) is in the top ten of 49,
# and so are two cells at the lower left.
top_cells = {divmod(i, 7) for i in cam.flatten().topk(10).indices.tolist()}
assert {(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)} <= top_cells, top_cells
assert cam.min() > 0
assert {(5, 0), (5, 1), (6, 1)} & top_cells, top_cells

# @listing saliency
pixels = x.clone().requires_grad_()
net(pixels)[0, 949].backward()
saliency = pixels.grad[0].abs().amax(dim=0)
print(pixels.grad.shape, saliency.shape)
print(divmod(saliency.argmax().item(), 224))
# @end

# How local is one cell of the class map? The gradient of the brightest cell, (1, 1), with
# respect to the pixels: about half of its magnitude lies in the 96-pixel square around the
# cell's own position (the cell covers rows and columns 32 to 63), 18 percent of the photograph.
probe = x.clone().requires_grad_()
deep = net.layer4(net.layer3(net.layer2(net.layer1(
    net.maxpool(net.relu(net.bn1(net.conv1(probe))))))))
(w.view(512, 1, 1) * deep[0]).sum(dim=0)[1, 1].backward()
reach = probe.grad[0].abs().sum(dim=0)
share = (reach[0:96, 0:96].sum() / reach.sum()).item()
assert 0.45 < share < 0.55 and abs(96 * 96 / 224 ** 2 - 0.18) < 0.005, share

# ---- Change it and predict: the answers' listings ----

# @listing ans-sizes
print((224 + 2 * 3 - 7) // 2 + 1, (112 + 2 * 1 - 3) // 2 + 1)
big = net.layer4[0].conv1.weight
print(big.shape, big.numel(), big.numel() // 80, big.numel() // 5258)
# @end

# @listing ans-gray
gray = t.mean(dim=0, keepdim=True).repeat(3, 1, 1)
with torch.no_grad():
    q = torch.softmax(net(((gray - mean) / std).unsqueeze(0)), dim=1)[0]
for i in q.topk(3).indices:
    print(f"{names[i]:12}{q[i].item():.4f}")
print(f"{q[949].item():.4f}")
# @end

# @listing ans-train
import copy

saved = copy.deepcopy(net.state_dict())
net.train()
with torch.no_grad():
    r = torch.softmax(net(x), dim=1)[0]
net.eval()
net.load_state_dict(saved)
print(names[r.argmax()], f"{r.max().item():.4f}", f"{r[949].item():.4f}")
# @end

# @listing ans-train-why
own = (a - a.mean(dim=(0, 2, 3), keepdim=True)) / a.std(dim=(0, 2, 3), keepdim=True)
print(f"{z[0, 28].mean().item():.2f} {own[0, 28].mean().abs().item():.2f}")
norms = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
for m in norms[:5]:
    m.train()
with torch.no_grad():
    r = torch.softmax(net(x), dim=1)[0]
net.eval()
net.load_state_dict(saved)
print(len(norms), names[r.argmax()], f"{r.max().item():.4f}", f"{r[949].item():.4f}")
# @end

assert names[r.argmax()] == "golf ball" and names[q.argmax()] == "golf ball"
with torch.no_grad():
    assert abs(torch.softmax(net(x), dim=1)[0, 949].item() - 0.9985) < 5e-4  # restored

# @listing ans-large
full = ((TF.to_tensor(image) - mean) / std).unsqueeze(0)
with torch.no_grad():
    deep = net.layer4(net.layer3(net.layer2(net.layer1(
        net.maxpool(net.relu(net.bn1(net.conv1(full))))))))
    s = torch.softmax(net(full), dim=1)[0]
print(full.shape, deep.shape, net.avgpool(deep).shape)
print(names[s.argmax()], f"{s.max().item():.4f}")
# @end
