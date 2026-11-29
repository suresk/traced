"""Chapter 19: No looking ahead, and many heads.

Run it from the code/ directory: python chapters/ch19.py
"""

# @listing setup
import math

import torch

import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from gpt import GPT
from words import VOCAB, encode

torch.set_printoptions(sci_mode=False, linewidth=86)
model = GPT(vocab=55, width=16, layers=2, heads=2, context=16)
model.load_state_dict(torch.load("weights/lm.pt"))
model.eval()
text = "When Mary and John went to the store, John gave a drink to"
ids = torch.tensor(encode(text))
tokens = [VOCAB[i] for i in ids]
block = model.blocks[0]
with torch.no_grad():
    x = model.tok(ids) + model.pos(torch.arange(14))
    u = block.ln1(x)
W, bias = block.attn.qkv.weight.detach(), block.attn.qkv.bias.detach()
# @end

# @listing all
Q = u @ W[0:8].T + bias[0:8]
K = u @ W[16:24].T + bias[16:24]
V = u @ W[32:40].T + bias[32:40]
S = Q @ K.T / math.sqrt(8)
print(Q.shape, K.shape, S.shape)
print(S[13, 9], S[5, 4])
# @end

assert abs(S[13, 9].item() - 7.030) < 5e-3

# @listing future
print(S[5, 4:9])
print(tokens[4:9])
# @end

# @listing mask
future = torch.triu(torch.ones(14, 14, dtype=torch.bool), diagonal=1)
print(future[:4, :6].int())
masked = S.masked_fill(future, float("-inf"))
print(masked[2, :5])
# @end

# @listing weights
A = torch.softmax(masked, dim=1)
print(A.shape, A.sum(dim=1)[:4])
print(A[0, :3])
print(A[2, :5])
print(A[13, 9], A[5, 4])
# @end

assert abs(A[5, 4].item() - 0.9604) < 1e-3 and A[0, 0] == 1

# @listing out
out0 = A @ V
print(out0.shape)
# @end

# @listing causal
other = ids.clone()
other[13] = ids[11]
with torch.no_grad():
    first = model(ids.view(1, 14))
    second = model(other.view(1, 14))
print(tokens[11])
print(torch.equal(first[0, :13], second[0, :13]))
print(torch.equal(first[0, 13], second[0, 13]))
# @end

# @listing order
with torch.no_grad():
    bare = model.tok(ids)
    keys = block.ln1(bare) @ W[16:24].T + bias[16:24]
print(torch.equal(bare[3], bare[9]), torch.equal(keys[3], keys[9]))
print(torch.equal(K[3], K[9]))
# @end

# The mask is itself a faint source of order: with no position vectors at all, rows 3 and 9
# differ after block 0, by as much as 1.16 in one entry.
with torch.no_grad():
    after = block(bare.view(1, 14, 16))[0]
assert abs((after[3] - after[9]).abs().max().item() - 1.16) < 0.01

# @listing second
Q1 = u @ W[8:16].T + bias[8:16]
K1 = u @ W[24:32].T + bias[24:32]
V1 = u @ W[40:48].T + bias[40:48]
S1 = (Q1 @ K1.T / math.sqrt(8)).masked_fill(future, float("-inf"))
A1 = torch.softmax(S1, dim=1)
print(A1[13])
print(tokens[A1[13].argmax()], tokens[A[13].argmax()])
# @end

assert abs(A1[13, 2].item() - 0.88) < 0.01
# Head 1 gives position 1 about 0.03 of its weight from the last position, and head 0 less.
assert abs(A1[13, 1].item() - 0.027) < 2e-3 and A[13, 1].item() < 0.01

# @listing both
print("pos token  head 0       head 1")
for t in range(14):
    a, b = A[t].argmax().item(), A1[t].argmax().item()
    head0 = f"{tokens[a]:6}{A[t, a].item():.2f}"
    head1 = f"{tokens[b]:6}{A1[t, b].item():.2f}"
    print(f"{t:<3}{tokens[t]:7}{head0}   {head1}")
# @end

# @listing fixed
lily = "After Lily and Omar arrived at the park, Lily handed the key to"
ids2 = torch.tensor(encode(lily))
with torch.no_grad():
    u2 = block.ln1(model.tok(ids2) + model.pos(torch.arange(14)))
print(torch.equal(u2[2], u[2]), torch.equal(u2[13], u[13]))
S2 = (u2 @ W[8:16].T + bias[8:16]) @ (u2 @ W[24:32].T + bias[24:32]).T / math.sqrt(8)
A2 = torch.softmax(S2.masked_fill(future, float("-inf")), dim=1)
print(A2[13, 2])
ours, theirs = A1[13] @ V1, A2[13] @ (u2 @ W[40:48].T + bias[40:48])
print(ours.norm(), theirs.norm(), (ours - theirs).norm())
# @end

assert abs(A2[13, 2].item() - 0.88) < 0.03 and (ours - theirs).norm().item() < 0.3

# @listing combine
both = torch.cat([out0, A1 @ V1], dim=1)
print(both.shape)
proj = block.attn.proj
with torch.no_grad():
    result = proj(both)
    print(torch.allclose(result, block.attn(u.view(1, 14, 16))[0], atol=1e-5))
print(torch.allclose(block.attn.weights[0, 0], A, atol=1e-5))
# @end

# @listing shapes
with torch.no_grad():
    qkv = block.attn.qkv(u.view(1, 14, 16))
print(qkv.shape)
q, k, v = qkv.view(1, 14, 3, 2, 8).permute(2, 0, 3, 1, 4)
print(q.shape)
print((q @ k.transpose(-2, -1)).shape)
print(torch.allclose(q[0, 0], Q, atol=1e-6), torch.allclose(q[0, 1], Q1, atol=1e-6))
# @end

n_attn = sum(p.numel() for p in block.attn.parameters())
assert n_attn == 1088 and 16 * 48 + 48 == 816 and 16 * 16 + 16 == 272

# ---- Change it and predict: the answers' listings ----

# @listing ans-shapes
print(1 * 12 * 14 * 14, 768 // 12, 12 * 12 * 14 * 14)
print(1024 * 1024, 12 * 12 * 1024 * 1024)
# @end

# @listing ans-nomask
open_A = torch.softmax(S, dim=1)
print(open_A[0, :3], open_A[0].argmax())
print(torch.allclose(open_A[13], A[13]))
# @end

# @listing ans-count
print(sum(p.numel() for p in block.attn.parameters()))
print([tuple(p.shape) for p in block.attn.parameters()])
# @end
