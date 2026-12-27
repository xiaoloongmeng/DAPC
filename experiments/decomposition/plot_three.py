"""Figure 1c and the two scoring rules. Only the left panel plots variance."""
import numpy as np


def draw(dest, curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ink, muted, line = "#172936", "#425664", "#C4D0D9"
    blue, light, red = "#08519C", "#6BAED6", "#C0504D"
    colors = [light, blue, red]
    style = {"font.family": "DejaVu Sans", "font.weight": "bold", "font.size": 15,
             "axes.labelweight": "bold", "axes.edgecolor": "#333333",
             "axes.linewidth": 1.5, "axes.titleweight": "bold", "pdf.fonttype": 42,
             "mathtext.fontset": "dejavusans"}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(14.6, 5.95), facecolor="white")
        ax = fig.add_axes([.075, .155, .398, .703])
        x = np.arange(len(curve))
        i, s, q = curve.T
        ax.stackplot(x, s, i, q, colors=[blue, light, red], alpha=.9,
                     edgecolor="#202020", linewidth=.8)
        ax.set(xlim=(0, 27), ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        ax.set_xlabel("Layer", fontsize=17, labelpad=5)
        ax.set_ylabel("Share of total variance (%)", fontsize=16, labelpad=5)
        ax.tick_params(width=1.3, length=5)
        ax.text(.028, .045, "7B", transform=ax.transAxes, color="white")
        ax.add_patch(Rectangle((.272, .037), .704, .329, transform=ax.transAxes,
                               facecolor="white", alpha=.96, edgecolor="#485766", lw=1))
        for j, (label, color, val) in enumerate(zip(
                ("I    Token identity", "S   Position / order", "Q   Query-context"),
                colors, curve.mean(0))):
            y = .299 - .098*j
            ax.add_patch(Rectangle((.297, y-.024), .055, .048, transform=ax.transAxes,
                                   facecolor=color, alpha=.9, edgecolor="#222222", lw=.8))
            ax.text(.375, y, label, va="center", transform=ax.transAxes, fontsize=13.4)
            ax.text(.952, y, f"{val:.1f}%", ha="right", va="center",
                    transform=ax.transAxes, fontsize=13.4)
        fig.text(.274, .938, "(a)  Variance by layer  ·  Fig. 1c", ha="center",
                 va="center", fontsize=17, color=ink)
        fig.text(.749, .938, "(b)  Two scores for the same token", ha="center",
                 va="center", fontsize=17, color=ink)

        right = fig.add_axes([.527, .073, .45, .79], xlim=(0, 1), ylim=(0, 1))
        right.axis("off")
        def put(x, y, text, size, color=ink, bold=False, align="left"):
            right.text(x, y, text, ha=align, va="center", fontsize=size,
                       color=color, weight="bold" if bold else "normal")

        put(.012, .923, "A", 23, ink, True)
        put(.092, .923, "=", 22, ink)
        for xpos, value, col in [(.19, "I", "#33799F"), (.29, "+", muted), (.39, "S", blue),
                                 (.49, "+", muted), (.59, "Q", red)]:
            put(xpos, .923, value, 22, col, True, "center")
        put(.682, .923, "Target question", 14, ink, True)
        right.plot([.16, .16, .42, .42], [.867, .845, .845, .867], color=blue, lw=1.6)
        right.plot([.56, .56, .62, .62], [.867, .845, .845, .867], color=red, lw=1.6)
        put(.29, .776, "Background B", 13.5, blue, True, "center")
        put(.59, .776, "Query residual", 13.5, red, True, "center")
        for y in (.692, .373):
            right.axhline(y, 0, .99, color=line, lw=1.3)
        put(.012, .594, "Original CAD", 15, blue, True)
        put(.012, .466, r"$N = A - L$", 22)
        put(.43, .594, "One negative prompt", 14.5, ink, True)
        put(.43, .466, r"$L$   Score under the negative prompt", 13.2, muted)
        put(.012, .281, "Three-reference score", 15, red, True)
        put(.012, .13, r"$Q = A - (I+S) = A - \dfrac{A + 3F}{4} = \dfrac{3}{4}(A-F)$", 20.5)
        put(.012, -.018, r"$F$   Mean score under three substitute questions", 13.2, muted)
        for ext in ("png", "pdf"):
            fig.savefig(dest / f"three_components.{ext}", dpi=190, facecolor="white",
                        metadata={"CreationDate": None} if ext == "pdf" else {})
        plt.close(fig)
