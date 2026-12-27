"""Plot only audited tables. Stack lengths are linear in percentage points."""
from __future__ import annotations


def draw(folder, positions, failures, archive):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink = "#172D43"
    legend = {"Vanilla": (ink, "D", "--"), "Attn": ("#4875A4", "^", "-."),
              "Attn-QA": ("#D17324", "o", "-"), "CAD": ("#037767", "s", "-"),
              "Entry": ("#725A91", "X", "--"), "Attn-1024": ("#8296AF", "v", ":")}
    groups = ["Correct", "Missing", "Truncated", "Extra"]
    colors = ["#037767", "#344C69", "#D17324", "#8D859F"]
    with plt.rc_context({"font.size": 9, "font.family": "DejaVu Sans", "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                         "axes.edgecolor": ink, "pdf.fonttype": 42}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.15),
                                         gridspec_kw={"width_ratios": [1, 1.13]})
        fig.subplots_adjust(left=.065, right=.99, bottom=.23, top=.79, wspace=.22)
        fig.suptitle("DenseNeedle     /     "+("Archived results" if archive else "New evaluation"),
                     ha="left", x=.065, y=.975, weight="bold", size=13)
        left.set_title("(a)  Retrieval by target position", loc="left", fontweight="bold", pad=11)
        left.set(xlim=(0, 1), ylim=(-2, 105), xlabel="Relative position of queried record", ylabel="EM (%)")
        left.set_axisbelow(True)
        left.grid(axis="y", color="#DBE4EA", linewidth=.6)
        left.spines[["top", "right"]].set_visible(False)
        for name, (color, marker, style) in legend.items():
            subset = [r for r in positions if r["method"] == name]
            if not subset:
                continue
            x = [r["midpoint"] for r in subset]
            y = [r["accuracy_pct"] if r["n"] else float("nan") for r in subset]
            e = [r["halfwidth_pp"] or 0 for r in subset]
            left.fill_between(x, [a-b for a,b in zip(y,e)], [a+b for a,b in zip(y,e)], alpha=.11, color=color)
            left.plot(x, y, ls=style, marker=marker, color=color, markersize=5, linewidth=1.7,
                      markeredgewidth=.55, markeredgecolor="white", label=name)
        fig.legend(*left.get_legend_handles_labels(), loc="upper right", ncol=6, frameon=False,
                   bbox_to_anchor=(.988, .978), handlelength=2.1, columnspacing=1.1, fontsize=8)
        right.set_title("(b)  Share of all answers (%)", loc="left", fontweight="bold", pad=11)
        right.axis("off")
        right.set(xlim=(-46, 242), ylim=(-.68, len(failures) + .45))
        columns = [117, 151, 188, 223]
        for i, (category, color) in enumerate(zip(groups, colors)):
            right.text(columns[i], len(failures), category, ha="center", fontsize=7.8, weight="bold", color=color)
        for y, row in enumerate(reversed(failures)):
            right.text(-3, y, row["method"], va="center", ha="right", fontsize=8.6)
            start = 0
            for i, (category, color) in enumerate(zip(groups, colors)):
                val = row[category.lower()+"_pct"]
                right.barh(y, val, height=.54, left=start, color=color)
                start += val
                right.text(columns[i], y, f"{val:.1f}", ha="center", va="center", fontsize=8.6)
        note = ("Panel (a) uses the archived EM outcomes. CAD is the token-level curve labeled DAPC. "
                "Panel (b) uses the published rounded percentages." if archive else
                "Correct takes precedence. For errors, Missing, Truncated and Extra mean zero, partial and complete retention of the answer tokens.")
        fig.text(.065, .047, note, fontsize=8)
        for ext in ("png", "pdf"):
            fig.savefig(folder / ("observation."+ext), dpi=180)
        plt.close(fig)
