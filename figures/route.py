"""The route maps: the book's three trips drawn as strips of boxes.

    python figures/route.py

writes route-all.png (the three strips with chapter numbers and tensor shapes, set after
the preface) and route-chNN.png for every chapter (the strip that chapter is on, with the
stops already covered in gray and the chapter's own stops in the accent color). The build
places route-chNN.png at the top of Chapter NN.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from style import ACCENT, INK, MUTED, RULE, TEAL, WIDTH, save

DONE_FILL, DONE_TEXT = "#e9ecef", "#5d6973"

# Each stop: (label, tensor shape, chapters that cover it).
DIGIT = [
    ("pixels", "[1, 1, 28, 28]", "1, 2"),
    ("conv 1", "[1, 8, 26, 26]", "5, 6, 7"),
    ("ReLU", "", "8"),
    ("pool", "[1, 8, 13, 13]", "8"),
    ("conv 2", "[1, 16, 11, 11]", "7"),
    ("ReLU", "", "8"),
    ("pool", "[1, 16, 5, 5]", "8"),
    ("flatten", "[1, 400]", "10"),
    ("linear", "[1, 10]", "3, 10"),
    ("softmax", "[1, 10]", "4"),
    ("answer", "7", "10"),
]
SENTENCE = [
    ("text", "", "16"),
    ("token ids", "[14]", "16"),
    ("vectors", "[14, 16]", "17"),
    ("attention", "[14, 16]", "18, 19"),
    ("MLP", "[14, 16]", "20"),
    ("attention", "[14, 16]", "18, 19"),
    ("MLP", "[14, 16]", "20"),
    ("norm", "[14, 16]", "21"),
    ("unembed", "[14, 55]", "21"),
    ("softmax", "[14, 55]", "21"),
    ("next word", "Mary", "21"),
]
P, C1, R1, O1, C2, R2, O2, FL, LI, SM, AN = range(11)
TX, ID, VE, A0, M0, A1, M1, NO, UN, SO, NW = range(11)

# For each chapter: (strip, current stops, stops done before it, backward arrow, note).
# The backward arrow is None, "dashed" (measured for one weight) or "solid" (traced).
ALL_D, ALL_S = set(range(11)), set(range(11))
CHAPTERS = {
    1: ("digit", {P}, set(), None, ""),
    2: ("digit", {P}, {P}, None, ""),
    3: ("digit", {LI}, {P}, None, "a first classifier: the pixels straight into one linear layer"),
    4: ("digit", {SM, AN}, {P, LI}, None, ""),
    5: ("digit", {C1}, {P, LI, SM, AN}, None, ""),
    6: ("digit", {C1}, {P, C1, LI, SM, AN}, None, ""),
    7: ("digit", {C1, C2}, {P, C1, LI, SM, AN}, None, ""),
    8: ("digit", {R1, O1, R2, O2}, {P, C1, C2, LI, SM, AN}, None, ""),
    9: ("digit", {C1, R1, O1, C2, R2, O2}, ALL_D - {FL}, None, "what one value after the last pool covers"),
    10: ("digit", ALL_D, ALL_D - {FL}, None, ""),
    11: ("grad", {11}, ALL_D, None, ""),
    12: ("grad", {11, C1}, ALL_D | {11}, "dashed", "one weight of conv 1, measured"),
    13: ("grad", ALL_D - {AN, P} | {11}, ALL_D | {11}, "solid", "the same derivative, link by link"),
    14: ("grad", ALL_D - {AN} | {11}, ALL_D | {11}, "solid", "forward, backward, update: 7,504 times"),
    15: ("grad", {AN}, ALL_D | {11}, None, "the trained network, tested"),
    16: ("sentence", {TX, ID}, set(), None, ""),
    17: ("sentence", {VE}, {TX, ID}, None, ""),
    18: ("sentence", {A0}, {TX, ID, VE}, None, ""),
    19: ("sentence", {A0, A1}, {TX, ID, VE, A0}, None, ""),
    20: ("sentence", {M0, M1}, {TX, ID, VE, A0, A1}, None, ""),
    21: ("sentence", {NO, UN, SO, NW}, ALL_S - {NO, UN, SO, NW}, None, ""),
    22: ("digit", ALL_D, ALL_D, None, "the same stops in ResNet-18: 20 convolutions, 11.7 million weights"),
    23: ("sentence", ALL_S, ALL_S, None, "the same stops in GPT-2: 12 blocks, 124 million weights"),
}

BOX_H, GAP = 0.26, 0.085


def strip(ax, stops, y, current=(), done=(), loss=False, full=False):
    """Draw one row of boxes with arrows between them. Returns each box's center x."""
    n = len(stops) + (1 if loss else 0)
    w = (WIDTH - 0.04 - GAP * (n - 1)) / n
    xs = []
    for i in range(n):
        x = 0.02 + i * (w + GAP)
        xs.append(x + w / 2)
        is_loss = i == len(stops)
        name = "loss" if is_loss else stops[i][0]
        if i in current:
            fill, edge, text, weight = ACCENT, ACCENT, "white", "bold"
        elif i in done or full:
            fill, edge, text, weight = (DONE_FILL, DONE_FILL, DONE_TEXT, "normal") if not full else ("white", MUTED, INK, "normal")
        else:
            fill, edge, text, weight = "white", "#b4bcc4", "#737e88", "normal"
        ax.add_patch(FancyBboxPatch((x, y - BOX_H / 2), w, BOX_H, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=fill, ec=edge, lw=0.6))
        ax.text(x + w / 2, y, name, ha="center", va="center", fontsize=5.6, color=text, fontweight=weight)
        if i:
            ax.add_patch(FancyArrowPatch((x - GAP + 0.008, y), (x - 0.008, y), arrowstyle="-|>", mutation_scale=4,
                                         color=MUTED, lw=0.5, shrinkA=0, shrinkB=0))
    return xs, w


def backward(ax, xs, y, style, to=1):
    """The red arrow under the boxes, from the loss back to stop `to`."""
    ax.add_patch(FancyArrowPatch((xs[-1], y), (xs[to], y), arrowstyle="-|>", mutation_scale=6, color=ACCENT,
                                 lw=0.9, ls="--" if style == "dashed" else "-", shrinkA=0, shrinkB=0))


def blocks(ax, xs, w, y):
    """Brackets over the two attention + MLP pairs of the sentence strip."""
    for k, (a, b) in enumerate(((A0, M0), (A1, M1))):
        x0, x1 = xs[a] - w / 2, xs[b] + w / 2
        ax.plot([x0, x0, x1, x1], [y - 0.03, y, y, y - 0.03], color=MUTED, lw=0.5)
        ax.text((x0 + x1) / 2, y + 0.025, f"block {k}", ha="center", va="bottom", fontsize=5.2, color=MUTED)


def canvas(h):
    fig = plt.figure(figsize=(WIDTH, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def chapter(n):
    kind, current, done, arrow, note = CHAPTERS[n]
    sentence, grad = kind == "sentence", kind == "grad"
    top = 0.12 if sentence else 0.0
    bottom = (0.16 if arrow else 0.0) + (0.14 if note else 0.0)
    h = BOX_H + 0.06 + top + bottom
    fig, ax = canvas(h)
    y = h - top - 0.03 - BOX_H / 2
    xs, w = strip(ax, SENTENCE if sentence else DIGIT, y, current, done, loss=grad)
    if sentence:
        blocks(ax, xs, w, y + BOX_H / 2 + 0.035)
    yb = y - BOX_H / 2 - 0.08
    if arrow:
        backward(ax, xs, yb, arrow)
        yb -= 0.13
    else:
        yb -= 0.02
    if note:
        ax.text(WIDTH / 2, yb, note, ha="center", va="center", fontsize=5.8, color=MUTED, style="italic")
    save(fig, f"route-ch{n:02d}.png")


def everything():
    """The three strips on one figure, with chapters above each stop and shapes below."""
    h = 4.45
    fig, ax = canvas(h)

    def titled(y, title, sub):
        ax.text(0.02, y, title, fontsize=7.6, fontweight="bold", color=INK, va="bottom")
        ax.text(0.02, y - 0.04, sub, fontsize=6.4, color=MUTED, va="top")

    def labels(xs, stops, y):
        for x, (_, shape, chs) in zip(xs, stops):
            ax.text(x, y + BOX_H / 2 + 0.05, chs, ha="center", va="bottom", fontsize=5.4, color=ACCENT, fontweight="bold")
            ax.text(x, y - BOX_H / 2 - 0.05, shape.replace(", ", ","), ha="center", va="top", fontsize=5.0, color=MUTED, family="monospace")

    # 1. the digit, forward
    titled(4.22, "A digit, forward", "Parts I and II. Chapter numbers are above each stop, and the shape of the tensor that leaves it is below.")
    y = 3.62
    xs, w = strip(ax, DIGIT, y, full=True)
    labels(xs, DIGIT, y)

    # 2. the gradient, backward
    titled(2.92, "A gradient, backward", "Part III. The same network, a loss on the end, and the trip back to one weight.")
    y = 2.36
    xs, w = strip(ax, DIGIT, y, done=ALL_D, loss=True, current={11})
    ax.text(xs[-1], y + BOX_H / 2 + 0.05, "11", ha="center", va="bottom", fontsize=5.4, color=ACCENT, fontweight="bold")
    backward(ax, xs, y - BOX_H / 2 - 0.1, "solid")
    mid = (xs[1] + xs[-1]) / 2
    ax.text(mid, y - BOX_H / 2 - 0.16, "12 measures it for one weight · 13 traces it link by link · 14 repeats it 7,504 times · 15 tests the result",
            ha="center", va="top", fontsize=5.6, color=ACCENT)

    # 3. the sentence
    titled(1.42, "A sentence, forward", "Part IV. Part V runs the first and third trips again at full size: ResNet-18 in Chapter 22, GPT-2 in Chapter 23.")
    y = 0.62
    xs, w = strip(ax, SENTENCE, y, full=True)
    labels(xs, SENTENCE, y)
    blocks(ax, xs, w, y + BOX_H / 2 + 0.2)
    save(fig, "route-all.png")


if __name__ == "__main__":
    for n in CHAPTERS:
        chapter(n)
    everything()
