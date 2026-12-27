"""Build the README figure from unrounded QA scores and 2K-only request times."""
import math

ORDER = ("POSITIVE", "NN", "NQ", "QQ", "P1", "NA")
LABELS = ("Attn-QA", "DAPC · NN", "NQ", "QQ", "P1", "N/A")
DESCRIPTIONS = ("Token scores", "Original", "New ranking", "Three references",
                "Date question", "Placeholder")
NAVY, GRAY = "#142F46", "#456079"
COLORS = ("#93A8BC", "#426D96", "#298F91", "#007563", "#BC702C", "#DE914D")


def draw(dest, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle

    values = {r["method"]: r for r in rows}
    f1 = [values[name]["f1"] for name in ORDER]
    timed = "first_ms" in rows[0]
    width, height = 1320, 662 if timed else 550
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    def text(x, y, s, size, color=NAVY, weight="normal", align="center"):
        ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, family="DejaVu Sans",
                ha=align, va="center")

    text(26, 34, "Which reference helps at 2,000 tokens?", 30, NAVY, "bold", "left")
    text(1296, 34, "Six LongBench QA tasks   /   Qwen2.5-7B-Instruct", 19, GRAY, "normal", "right")
    text(26, 96, "F1 (%)", 19, NAVY, "bold", "left")
    xs = [212, 397, 593, 789, 1012, 1200]
    baseline = 456
    ceiling = max(50, math.ceil(max(f1)/10)*10)
    def y(score):
        return baseline - 302 * score / ceiling

    for tick in range(0, ceiling+1, 10):
        ax.plot([130, 1295], [y(tick)] * 2, color="#DCE6EB", lw=1, zorder=0)
        text(108, y(tick), str(tick), 18, GRAY, align="right")
    ax.plot([902, 902], [93, height-18], color="#A8BAC6", lw=1.3, ls=(0, (4, 5)))
    text(1106, 115, "One matched reference", 19, "#934B14", "bold")
    for x, val, name, desc, col in zip(xs, f1, LABELS, DESCRIPTIONS, COLORS):
        ax.add_patch(Rectangle((x-53, y(val)), 106, baseline-y(val), color=col, lw=0))
        text(x, y(val)-19, f"{val:.2f}", 24, NAVY, "bold")
        text(x, 483, name, 23, NAVY, "bold")
        text(x, 513, desc, 17, GRAY)

    for i, label in ((1, "Ranking"), (2, "Endpoints")):
        x1, x2 = xs[i], xs[i+1]
        color = "#006A60"
        arrow = FancyArrowPatch((x1, 132), (x2, 132), arrowstyle="-|>", color=color,
                                mutation_scale=19, lw=2.6, shrinkA=6, shrinkB=6)
        ax.add_patch(arrow)
        text((x1+x2)/2, 106, f"{label} {f1[i+1]-f1[i]:+.2f}", 18, color, "bold")

    if timed:
        ax.add_patch(Rectangle((19, 545), 1280, 99, color="#F0F5F8", lw=0))
        for pos, title, key in [(572, "First (ms)", "first_ms"), (617, "Reuse (ms)", "kv_ms")]:
            text(30, pos, title, 17, GRAY, "bold", "left")
            for x, arm in zip(xs, ORDER):
                text(x, pos, f"{values[arm][key]:.0f}", 20, NAVY, "bold")
    fig.savefig(dest / "comparison_2k.png", dpi=144)
    fig.savefig(dest / "comparison_2k.pdf", metadata={"CreationDate": None})
    plt.close(fig)
