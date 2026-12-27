"""Paper-style area plot. Both panels use the total variance as denominator."""
import numpy as np


def draw(dest, curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    # The blues and red match Figure 1c. Orange splits the order-dependent response.
    colors = ["#08519C", "#6BAED6", "#C0504D", "#F4B561"]
    names = ["S  Order", "I  Token", "R  Query", "D  Query × order"]
    x = np.arange(len(curve))
    s, i, r, d = curve[:, [1, 0, 2, 3]].T
    q = r+d
    peak = int(q.argmax())
    with plt.rc_context({"font.family": "DejaVu Sans", "font.weight": "bold",
                         "axes.labelweight": "bold", "axes.edgecolor": "#333333",
                         "axes.linewidth": 1.5, "font.size": 15, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.45))
        fig.subplots_adjust(top=.78, bottom=.17, left=.085, right=.985, wspace=.21)
        for j, (ax, lines) in enumerate(zip(axes, ([s, i, r, d], [r, d]))):
            ax.stackplot(x, *lines, colors=colors[2*j:], alpha=.9,
                         edgecolor="#222222", linewidth=.8)
            ax.set_xlim(0, len(curve)-1)
            ax.set_xticks([0, 5, 10, 15, 20, 25, 27])
            ax.set_xlabel("Layer", fontsize=17)
            ax.set_title(["(a) All four components", "(b) Query components, enlarged"][j],
                         fontsize=16, fontweight="bold", pad=11)
            ax.tick_params(width=1.3, length=5)
        axes[0].set_ylim(0, 100)
        axes[0].set_yticks([0, 25, 50, 75, 100])
        axes[0].set_ylabel("Share of total variance (%)", fontsize=16)
        axes[0].text(.025, .04, "7B", color="white", transform=axes[0].transAxes)
        axes[1].set_ylim(0, q.max()*1.15)
        axes[1].yaxis.set_major_locator(MaxNLocator(nbins=5))
        axes[1].plot(peak, q[peak], "o", ms=5, color="#242424")
        axes[1].annotate(f"L{peak}   {q[peak]:.2f}%", xy=(peak, q[peak]),
                         xytext=(.26 if peak>13 else .6, .82), textcoords="axes fraction",
                         fontsize=14, arrowprops=dict(arrowstyle="->", color="#242424", lw=1.5))
        legend = [Patch(facecolor=c, alpha=.9, edgecolor="#222222", label=n)
                  for c, n in zip(colors, names)]
        fig.legend(handles=legend, loc="upper center", ncol=4, fontsize=15, frameon=False,
                   borderpad=0, bbox_to_anchor=(.52, .997), columnspacing=2.2, handlelength=1.55)
        for ext in ("png", "pdf"):
            fig.savefig(dest / f"pooled_layers.{ext}", dpi=210, facecolor="white",
                        metadata={"CreationDate": None} if ext == "pdf" else {})
        plt.close(fig)


def compare(dest, curve):
    """The two panels are two groupings of exactly the same measurements."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#08519C", "#6BAED6", "#C0504D", "#F4B561"]
    x = np.arange(len(curve))
    i, s, r, d = curve.T
    style = {"font.family": "DejaVu Sans", "font.weight": "bold", "font.size": 15,
             "axes.labelweight": "bold", "axes.edgecolor": "#333333",
             "axes.linewidth": 1.5, "axes.titleweight": "bold", "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
        fig.subplots_adjust(top=.875, bottom=.165, left=.086, right=.98, wspace=.095)
        axes[0].set_ylabel("Share of total variance (%)", fontsize=16)
        for j, (ax, series) in enumerate(zip(axes, ([s, i, r+d], [s, i, r, d]))):
            stacks = ax.stackplot(x, *series, colors=colors, alpha=.9,
                                  edgecolor="#222222", linewidth=.8)
            ax.set(xlim=(0, len(x)-1), ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
            ax.set_xticks([0, 5, 10, 15, 20, 25, 27])
            ax.set_xlabel("Layer", fontsize=17)
            ax.set_title(["(a) Three components", "(b) Four components"][j], fontsize=17, pad=12)
            ax.tick_params(width=1.3, length=5)
            ax.text(.025, .035, "7B", transform=ax.transAxes, color="white")
            labels = ["S   Position / order", "I    Token identity"]
            labels += ["R   Query across orders", "D   Query × order"] if j else ["Q   Query-context"]
            ax.legend(stacks, labels, loc="lower right", fontsize=13, framealpha=.96,
                      edgecolor="#666666", borderpad=.55, labelspacing=.36, handlelength=1.55)
        for ext in ("png", "pdf"):
            fig.savefig(dest / f"four_components.{ext}", dpi=210, facecolor="white",
                        metadata={"CreationDate": None} if ext == "pdf" else {})
        plt.close(fig)


def readouts(dest, paired, prefix):
    """Visualize a matched change of readout. All axes show R+D over total variance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = ["#20609C", "#C0504D"]
    names = {"macro": "Six tasks", "2wikimqa": "2WikiMQA", "hotpotqa": "HotpotQA",
             "multifieldqa_en": "MultiFieldQA", "musique": "MuSiQue",
             "narrativeqa": "NarrativeQA", "qasper": "Qasper"}
    style = {"font.family": "DejaVu Sans", "font.weight": "bold", "font.size": 13,
             "axes.labelweight": "bold", "axes.edgecolor": "#333333",
             "axes.linewidth": 1.25, "axes.titleweight": "bold", "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5), width_ratios=(.96, 1.12))
        fig.subplots_adjust(top=.86, bottom=.16, left=.075, right=.983, wspace=.44)
        left.set_title("(a) Task template", fontsize=16, pad=12)
        right.set_title("(b) Pooled heads", fontsize=16, pad=12)
        left.set_ylim(0, 32)
        left.set_ylabel("Query share of total variance (%)", fontsize=14)
        left.set_xticks([0, 1], ["Last row", "All rows"])
        heights = paired[1].mean(-2)[..., 2:].sum(-1)
        for j in range(2):
            locs = np.arange(2) + (j-.5)*.345
            bars = left.bar(locs, heights[:, j], .31, color=colors[j], edgecolor="#222222", lw=.7)
            left.bar_label(bars, fmt="%.2f", padding=4, fontsize=13)
        left.legend([Patch(color=c) for c in colors], ["Per head", "Pooled"],
                    fontsize=12, loc="upper right", edgecolor="0.7", handlelength=1.1)
        right.set_ylim(-.8, 7.7)
        right.set_xlim(-3.1, 26)
        right.set_xticks(range(0, 26, 5))
        right.set_xlabel("Query share of total variance (%)", fontsize=14)
        right.set_yticks(np.arange(6, -1, -1), list(names.values()))
        right.axhspan(5.52, 6.46, color="#EDF3F9")
        for y, t in zip(np.arange(6, -1, -1), names):
            values = prefix[t].mean(1)[:, 2:].sum(-1)[[0, 2]]
            right.plot(values, [y, y], color="0.55", lw=1.7, zorder=1)
            for j, label in enumerate(["All rows", "After shared prefix"]):
                x = values[j]
                right.plot(x, y, "o", color=colors[j], ms=9, zorder=2, label=label if y == 6 else None)
                right.text(x+(.73 if j else -.73), y, f"{x:.2f}", ha="left" if j else "right",
                           va="center", color=colors[j], fontsize=11)
        right.legend(loc="upper center", ncol=2, fontsize=11.5, edgecolor="0.7",
                     borderpad=.5, handlelength=1.1, columnspacing=1.2)
        for ax in (left, right):
            ax.set_axisbelow(True)
            ax.grid(axis="x" if ax is right else "y", color="#E0E6EC", linewidth=.7)
        for ext in ("png", "pdf"):
            fig.savefig(dest / f"readouts.{ext}", dpi=190, facecolor="white",
                        metadata={"CreationDate": None} if ext == "pdf" else {})
        plt.close(fig)
