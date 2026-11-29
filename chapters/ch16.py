"""Chapter 16: A sentence is integers.

Run it from the code/ directory: python chapters/ch16.py
"""

# @listing words
import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from words import ID, VOCAB, decode, encode

print(len(VOCAB))
print(VOCAB[:10])
print(ID["Mary"], ID["John"], ID["to"], ID[","])
# @end

# @listing encode
text = "When Mary and John went to the store, John gave a drink to"
ids = encode(text)
print(len(ids))
print(ids)
print(decode(ids))
# @end

assert ids == [20, 12, 23, 8, 52, 50, 49, 48, 0, 8, 34, 22, 31, 50] and len(VOCAB) == 55
# As bytes: one per character, and the first four are W, h, e, n.
assert len(text) == len(text.encode("utf-8")) == 58 and list(text.encode("utf-8")[:4]) == [87, 104, 101, 110]

# train_lm.py is in code/, not chapters/, and reads a seed from the command line when it is
# imported. A session started in code/ has neither problem; the tools that run this file do.
import sys

sys.path.insert(0, ".")
argv, sys.argv = sys.argv, sys.argv[:1]

# @listing training
import random

from train_lm import TRAIN_PAIRS, sentence

rng = random.Random(4)
for _ in range(5):
    print(sentence(rng, TRAIN_PAIRS))
# @end

import train_lm
from words import NAMES, PLACES, THINGS

sys.argv = argv
assert len(train_lm.TEMPLATES) == 4 and len(train_lm.FILLER) == 3  # seven patterns
assert len(NAMES) == 16 and len(PLACES) == 8 and len(THINGS) == 8
assert len(train_lm.PAIRS) == 240 and len(train_lm.HELD) == 70 and len(TRAIN_PAIRS) == 170
assert len({frozenset(pair) for pair in train_lm.HELD}) == 35  # 35 of the 120 unordered pairs
assert {name for pair in TRAIN_PAIRS for name in pair} == set(NAMES)  # every name is trained on
assert ("Mary", "John") in TRAIN_PAIRS and ("John", "Mary") in TRAIN_PAIRS
# Sentences the generator can write: 4 stories x 2 givers, one short pattern that names both
# people, and two that name only the first.
assert 170 * 64 * 8 + 170 * 64 + 2 * 16 * 64 == 99_968
filled = [pattern.format(a="Mary", b="John", s="John", o="Mary", p="store", t="drink")
          for pattern in train_lm.TEMPLATES + train_lm.FILLER]
assert [len(encode(f)) for f in filled] == [16, 16, 15, 16, 10, 10, 10]
assert filled[0] == text + " Mary."  # the book's sentence is one the generator writes
assert train_lm.STEPS == 6000 and 6000 * 64 == 384_000
assert sentence.__defaults__ == (0.25,)  # one sentence in four is a short pattern

# @listing unknown
try:
    encode("When Alice and John went to the store")
except KeyError as missing:
    print("no id for", missing)
# @end

# @listing onehot
import torch
import torch.nn.functional as F

t = torch.tensor(ids)
print(t.shape, t.dtype)
onehot = F.one_hot(t, num_classes=55)
print(onehot.shape, onehot.sum(dim=1))
print(onehot.argmax(dim=1))
# @end

try:  # one_hot (and the loss) insist on int64; plain indexing does not
    F.one_hot(t.int(), num_classes=55)
    raise AssertionError("one_hot accepted int32")
except RuntimeError:
    pass

# @listing gpt2
import tiktoken

enc = tiktoken.get_encoding("gpt2")
print(enc.n_vocab)
big = enc.encode(text)
print(len(big))
print(big)
print("|".join(enc.decode([i]) for i in big))
# @end

assert enc.n_vocab == 256 + 50_000 + 1 and enc.decode([50256]) == "<|endoftext|>"
assert enc.encode("Mary") == [24119] and enc.encode(" Mary") == [5335]

assert big == [2215, 5335, 290, 1757, 1816, 284, 262, 3650, 11, 1757, 2921, 257, 4144, 284]

# @listing pieces
for s in ("Mary", " Mary", " mary", " strawberries", "strawberries", " tokenization"):
    print(f"{s!r:18}{[enc.decode([i]) for i in enc.encode(s)]}")
# @end

# @listing pairs
inputs, targets = ids[:-1], ids[1:]
for i, o in list(zip(inputs, targets))[:5]:
    print(f"{VOCAB[i]:6}-> {VOCAB[o]}")
print(len(inputs))
# @end

# @listing batch
other = encode("After Lily and Omar arrived at the park, Lily handed the key to")
batch = torch.tensor([ids, other])
print(len(other), batch.shape, batch.dtype)
# @end

# @listing preview
from gpt import GPT

model = GPT(vocab=55, width=16, layers=2, heads=2, context=16)
model.load_state_dict(torch.load("weights/lm.pt"))
model.eval()
with torch.no_grad():
    logits = model(batch)
print(logits.shape)
p = torch.softmax(logits[0, -1], dim=0)
print(VOCAB[p.argmax()], p.max())
print(VOCAB[logits[1, -1].argmax()])
# @end

assert abs(p.max().item() - 0.9940) < 1e-3
assert sum(w.numel() for w in model.parameters()) == 7728

# ---- Change it and predict: the answers' listings ----

# @listing ans-encode
print(encode("The key was in the garden when Rosa arrived."))
print(decode([18, 31, 51, 36, 49, 48, 54, 12, 25, 1]))
# @end

# @listing ans-count
print(len(VOCAB) ** 14)
print(f"{len(VOCAB) ** 14:.1e} {50257 ** 14:.1e}")
# @end

# @listing ans-length
passage = ("A neural network never receives a picture. It receives the numbers a "
           "picture is stored as, and everything it does afterward is arithmetic on "
           "them.")
n = len(enc.encode(passage))
print(len(passage), len(passage.split()), n, f"{len(passage) / n:.1f}")
# @end

# Every one of the passage's 25 words is a single token; the other three are its punctuation.
assert n == 28 and all(len(enc.encode(" " + w.strip(".,"))) == 1 for w in passage.split()[1:])
assert len(enc.encode("A")) == 1 and sum(passage.count(c) for c in ".,") == 3
