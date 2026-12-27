"""Regenerate the README's worked example with python -m docs.draw_method."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from dapc.selection import scores, select_method, spans

INK = "#152D45"
TEAL = "#007766"
BLUE = "#336DA2"
SLATE = "#52677E"
ORANGE = "#B9530E"
WHITE = "#FFFFFF"

# Synthetic values illustrate a common peak at the first word and the punctuation.
words = "The new bridge cost six million dollars in total .".split()
positive = [.57, .11, .33, .55, .32, .43, .69, .10, .08, .48]
negative = [.55, .09, .27, .08, .09, .07, .11, .05, .04, .46]
profiles = scores(positive, {"N": negative})
kept_tokens = select_method(profiles, "tokN", 3)
kept_span = select_method(profiles, "NN", 3)
assert kept_tokens == [3, 5, 6] and kept_span == [4, 5, 6]

width, height = 1200, 505
fig = plt.figure(figsize=(width / 72, height / 72), facecolor=WHITE)
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
ax.axis("off")


def label(x, y, text, size=20, color=INK, bold=False, center=False):
    ax.text(x, y, text, va="center", ha="center" if center else "left", fontsize=size,
            color=color, weight="bold" if bold else "normal", family="DejaVu Sans")


def box(x, y, w, h, fill, radius=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                               linewidth=0, facecolor=fill))


def column(i):
    return 242 + 94 * i


def phrase(indices):
    return " ".join(words[i] for i in indices)


box(0, 0, width, height, "#F2F6FA", 18)
box(0, 0, width, 77, INK, 18)
box(0, 50, width, 27, INK)
label(29, 39, "How much did the bridge cost?", 29, WHITE, True)
label(816, 40, "Illustrative scores   /   3-token budget", 19, "#C8DBEA")

label(29, 113, "Source", 20, INK, True)
for i, word in enumerate(words):
    label(column(i) + 44, 113, word, 20, INK, True, True)
for y, title, color, values in [(139, "Question", BLUE, positive),
                                (197, "Background", SLATE, negative),
                                (255, "Difference   (CAD)", TEAL, profiles["N"])]:
    label(29, y + 23, title, 20, color, True)
    for i, value in enumerate(values):
        x = column(i)
        box(x, y, 88, 50, WHITE, 6)
        label(x + 44, y + 20, f"{value:.2f}", 19, color, True, True)
        box(x + 8, y + 37, 72, 6, "#E5EDF2", 3)
        box(x + 8, y + 37, 72 * value / .7, 6, color, 3)

label(29, 347, "Anchor2Span", 20, TEAL, True)
last = 0
for start, end in spans(profiles["N"]):
    mean = np.mean(profiles["N"][start:end])
    selected = list(range(start, end)) == kept_span
    color = TEAL if selected else "#DDE7F0"
    x, w = column(start), (end-start)*94 - 6
    box(x, 321, w, 52, color, 6)
    label(x + w / 2, 347, f"{phrase(range(start, end))}  ·  {mean:.2f}", 17,
          WHITE if selected else INK, True, True)
    ax.plot([x + w - 8], [313], marker="v", color=TEAL, ms=10, mec="none")
    last = end
label(column(last) + 135, 347, "Unclosed tail", 18, SLATE, False, True)

box(26, 396, 1148, 86, WHITE, 10)
box(26, 396, 7, 86, "#D97327", 3)
box(598, 396, 7, 86, TEAL, 3)
label(51, 421, "Top 3 individual tokens", 17, ORANGE, True)
label(51, 456, phrase(kept_tokens), 26, INK, True)
label(622, 421, "Highest mean score among spans that fit", 17, TEAL, True)
label(622, 456, phrase(kept_span), 26, TEAL, True)
fig.savefig(Path(__file__).with_name("method.png"), dpi=144)
