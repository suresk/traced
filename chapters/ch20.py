"""Chapter 20: The rest of the block.

Run it from the code/ directory: python chapters/ch20.py
"""

# @listing setup
import math
import random

import torch
import torch.nn.functional as F

import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from gpt import GPT
from words import ID, NAMES, PLACES, THINGS, VOCAB, decode, encode

torch.set_printoptions(sci_mode=False, linewidth=86)
torch.set_grad_enabled(False)
model = GPT(vocab=55, width=16, layers=2, heads=2, context=16)
model.load_state_dict(torch.load("weights/lm.pt"))
model.eval()
text = "When Mary and John went to the store, John gave a drink to"
ids = torch.tensor(encode(text))
tokens = [VOCAB[i] for i in ids]
block = model.blocks[0]
x = model.tok(ids) + model.pos(torch.arange(14))
print(x.shape)
# @end

# @listing residual
gathered = block.attn(block.ln1(x).view(1, 14, 16))[0]
x1 = x + gathered
print(gathered.shape, x1.shape)
print(x[13].norm(), gathered[13].norm(), x1[13].norm())
# @end

# @listing norm
row = x[13]
print(row.mean(), row.std(unbiased=False))
standard = (row - row.mean()) / row.std(unbiased=False)
print(standard.mean(), standard.std(unbiased=False))
by_hand = standard * block.ln1.weight + block.ln1.bias
print(torch.allclose(by_hand, block.ln1(row), atol=1e-4))
# @end

assert abs(row.mean().item() + 0.4570) < 1e-3 and abs(row.std(unbiased=False).item() - 1.4176) < 1e-3

# The learned scale is close to 1 and the shift close to 0 in this layer.
assert 0.95 < block.ln1.weight.min().item() and block.ln1.weight.max().item() < 1.35
assert block.ln1.bias.abs().max().item() < 0.12

# @listing mlp
hidden = F.gelu(block.fc(block.ln2(x1)), approximate="tanh")
computed = block.proj(hidden)
x2 = x1 + computed
print(hidden.shape, computed.shape, x2.shape)
print(torch.allclose(x2, block(x.view(1, 14, 16))[0], atol=1e-5))
# @end

# The MLP works on each position separately: position 13 alone gives the same result.
alone = block.proj(F.gelu(block.fc(block.ln2(x1[13:14])), approximate="tanh"))
assert torch.allclose(alone[0], computed[13], atol=1e-6)

# @listing gelu
z = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
print(F.relu(z))
print(F.gelu(z, approximate="tanh"))
# @end

# GELU's slope: small and not zero at -1, and exactly zero far to the left in float32.
zg = torch.tensor([-10.0, -1.0], requires_grad=True)
with torch.enable_grad():
    F.gelu(zg, approximate="tanh").sum().backward()
assert zg.grad[0].item() == 0.0 and abs(zg.grad[1].item()) > 0.05

# The MLP is the larger half of the block.
attn = sum(p.numel() for p in block.attn.parameters())
mlp = sum(p.numel() for p in block.fc.parameters())
mlp += sum(p.numel() for p in block.proj.parameters())
assert (attn, mlp) == (1088, 2128) and sum(p.numel() for p in block.parameters()) == 3280

# @listing second
model(ids.view(1, 14))
A = model.blocks[1].attn.weights[0]
print(A.shape)
for head in range(2):
    best = A[head, 13].argmax().item()
    print(head, best, tokens[best], A[head, 13, best])
# @end

assert abs(A[0, 13, 1].item() - 0.91) < 0.01 and abs(A[1, 13, 3].item() - 0.91) < 0.01

# @listing stories
PATTERNS = ["When {a} and {b} went to the {p}, {s} gave a {t} to",
            "After {a} and {b} arrived at the {p}, {s} handed the {t} to",
            "While {a} and {b} sat in the {p}, {s} showed the {t} to"]


def stories(n, seed=0):
    rng, rows = random.Random(seed), []
    for _ in range(n):
        a, b = rng.sample(NAMES, 2)
        p, t = rng.choice(PLACES), rng.choice(THINGS)
        pattern = rng.choice(PATTERNS)
        rows.append(encode(pattern.format(a=a, b=b, s=rng.choice([a, b]), p=p, t=t)))
    return torch.tensor(rows)


S = stories(2000)
answer = S[:, 1] + S[:, 3] - S[:, 9]
print(S.shape)
for row in (0, 1):
    print(decode(S[row].tolist()), "->", VOCAB[answer[row]])
# @end

# @listing run
def run(ids, edits=None):
    N, T = ids.shape
    x = model.tok(ids) + model.pos(torch.arange(T))
    future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    wrote = []
    for layer, b in enumerate(model.blocks):
        q, k, v = b.attn.qkv(b.ln1(x)).view(N, T, 3, 2, 8).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(8)
        out = scores.masked_fill(future, -math.inf).softmax(dim=-1) @ v
        for (where, head), value in (edits or {}).items():
            if where == layer:
                out[:, head, -1] = value
        wrote.append(out[:, :, -1])
        x = x + b.attn.proj(out.transpose(1, 2).reshape(N, T, 16))
        x = x + b.proj(F.gelu(b.fc(b.ln2(x)), approximate="tanh"))
    return model.ln(x[:, -1]) @ model.tok.weight.T, torch.stack(wrote, dim=1)


def right(logits, answer):
    return (logits.argmax(dim=1) == answer).float().mean().item()


logits, wrote = run(S)
print(logits.shape, wrote.shape)
print(torch.allclose(logits, model(S)[:, -1], atol=1e-5))
print(f"{right(logits, answer):.4f}")
# @end

HEADS = [(0, 0), (0, 1), (1, 0), (1, 1)]
intact = right(logits, answer)
assert abs(intact - 0.9975) < 2e-3

# @listing where
model(S)
print("head  position  mean weight  lowest")
for layer in range(2):
    W = model.blocks[layer].attn.weights[:, :, -1]
    for head in range(2):
        best = W[:, head].mean(dim=0).argmax().item()
        low, avg = W[:, head, best].min().item(), W[:, head, best].mean().item()
        print(f"{layer}.{head}   {best:<10}{avg:.2f}         {low:.2f}")
# @end

# @listing zero
one = ids.view(1, 14)
print("head  P(Mary)  top")
p = run(one)[0][0].softmax(dim=0)
print(f"none  {p[ID['Mary']]:.3f}    {VOCAB[p.argmax()]}")
for layer, head in ((0, 0), (0, 1), (1, 0), (1, 1)):
    p = run(one, {(layer, head): 0.0})[0][0].softmax(dim=0)
    print(f"{layer}.{head}   {p[ID['Mary']]:.3f}    {VOCAB[p.argmax()]}")
# @end

# @listing ablate
mean = wrote.mean(dim=0)
print(mean.shape)
print("head  zeroed  mean")
for layer, head in ((0, 0), (0, 1), (1, 0), (1, 1)):
    zeroed = right(run(S, {(layer, head): 0.0})[0], answer)
    averaged = right(run(S, {(layer, head): mean[layer, head]})[0], answer)
    print(f"{layer}.{head}   {zeroed:.3f}   {averaged:.3f}")
# @end

acc_zero = {h: right(run(S, {h: 0.0})[0], answer) for h in HEADS}
acc_mean = {h: right(run(S, {h: mean[h]})[0], answer) for h in HEADS}
assert max(acc_zero.values()) < 0.40 and acc_mean[(0, 1)] > 0.99
assert abs(acc_mean[(0, 0)] - 0.487) < 0.02 and abs(acc_mean[(1, 0)] - 0.771) < 0.02
assert abs(acc_mean[(1, 1)] - 0.257) < 0.02
# Without the giver head's information the model still answers one of the two names in
# nearly nine sentences in ten, and nearly four in five of its wrong answers are the giver.
miss = run(S, {(0, 0): mean[0, 0]})[0].argmax(dim=1)
assert 0.75 < ((miss == S[:, 9])[miss != answer]).float().mean().item() < 0.81
assert 0.87 < ((miss == S[:, 9]) | (miss == answer)).float().mean().item() < 0.91
# Each head's largest weight is on the same position in (nearly) every sentence.
for (layer, head), spot in zip(HEADS, (9, 2, 1, 3)):
    top = model.blocks[layer].attn.weights[:, head, -1].argmax(dim=1)
    assert (top == spot).float().mean().item() > 0.99

# @listing constant
print("head  length of mean  typical distance from it")
spread = (wrote - mean).norm(dim=-1).mean(dim=0)
for layer, head in ((0, 0), (0, 1), (1, 0), (1, 1)):
    length = mean[layer, head].norm().item()
    print(f"{layer}.{head}   {length:.2f}            {spread[layer, head]:.2f}")
# @end

assert spread[0, 1].item() < 0.15 and spread.min().item() == spread[0, 1].item()

# @listing patch-one
mary_gave = one.clone()
mary_gave[0, 9] = ID["Mary"]
print(decode(mary_gave[0].tolist()))
donor = run(mary_gave)[1]
print("head  P(Mary)  P(John)")
for layer, head in ((0, 0), (0, 1), (1, 0), (1, 1)):
    p = run(one, {(layer, head): donor[:, layer, head]})[0][0].softmax(dim=0)
    print(f"{layer}.{head}   {p[ID['Mary']]:.3f}    {p[ID['John']]:.3f}")
# @end

# @listing patch
other = S.clone()
other[:, 9] = answer
donor = run(other)[1]
print("head  same answer  the other name")
for layer, head in ((0, 0), (0, 1), (1, 0), (1, 1)):
    patched = run(S, {(layer, head): donor[:, layer, head]})[0]
    same, flipped = right(patched, answer), right(patched, S[:, 9])
    print(f"{layer}.{head}   {same:.3f}        {flipped:.3f}")
# @end

flip = {h: right(run(S, {h: donor[:, h[0], h[1]]})[0], S[:, 9]) for h in HEADS}
assert flip[(0, 0)] > 0.97 and max(flip[(0, 1)], flip[(1, 0)], flip[(1, 1)]) < 0.01

# ---- Change it and predict: the answers' listings ----

# @listing ans-norm
v = torch.tensor([1.0, 2.0, 3.0, 4.0])
print(v.mean(), v.std(unbiased=False))
print((v - v.mean()) / v.std(unbiased=False))
print(F.layer_norm(v, (4,)))
print(F.layer_norm(10 * v + 7, (4,)))
# @end

# @listing ans-params
D = 768
attention = D * 3 * D + 3 * D + D * D + D
mlp_big = D * 4 * D + 4 * D + 4 * D * D + D
print(attention, mlp_big, 4 * D, attention + mlp_big + 4 * D)
# @end

assert attention + mlp_big + 4 * D == 7_087_872

# @listing ans-names
rng = random.Random(1)
spot = torch.where(S[:, 9] == S[:, 3], 1, 3)
spare = [rng.choice([n for n in NAMES if ID[n] not in row]) for row in S.tolist()]
third = torch.tensor([ID[n] for n in spare])
other = S.clone()
other[torch.arange(2000), spot] = third
print(decode(S[0].tolist()))
print(decode(other[0].tolist()))
donor = run(other)[1]
print("patched      answer was the first name  the second name")
for heads in ([(1, 0)], [(1, 1)], [(1, 0), (1, 1)]):
    edits = {(layer, head): donor[:, layer, head] for layer, head in heads}
    new = run(S, edits)[0].argmax(dim=1) == third
    label = " and ".join(f"{layer}.{head}" for layer, head in heads)
    print(f"{label:13}{new[spot == 1].float().mean().item():.3f}"
          f"{new[spot == 3].float().mean().item():27.3f}")
# @end

# @listing ans-one
small = GPT(vocab=55, width=16, layers=1, heads=2, context=16)
print(sum(p.numel() for p in small.parameters()))
# @end
