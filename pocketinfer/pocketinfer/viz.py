"""One visual language for every notebook: same colours for the same ideas, thin marks, labels on the lines.

    from pocketinfer import viz
    viz.style()                          # call once
    viz.curves(ax, {"int4": (x, y)})     # lines labelled at the right end (mean + band if several runs)
    viz.waterfall(ax, names, tok_s)      # the optimization ladder, with the gain of every rung
"""
from __future__ import annotations

import numpy as np

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRIDC, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
NEG, MID, POS = "#ec4647", "#efefef", "#257de0"


def style():
    import matplotlib as mpl
    from cycler import cycler
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": INK2, "axes.edgecolor": "#bbbbbb", "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False,
        "axes.prop_cycle": cycler(color=PALETTE), "animation.embed_limit": 40,
    })


def color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def cmap(kind: str = "diverging"):
    from matplotlib.colors import LinearSegmentedColormap
    if kind == "sequential":
        return LinearSegmentedColormap.from_list("seq", BLUE_RAMP)
    return LinearSegmentedColormap.from_list("div", [NEG, MID, POS])


# ------------------------------------------------------------------------------------------- lines
def smooth(y, w: int = 25):
    """Trailing moving average (the first points average what exists so far): no edge artefacts."""
    y = np.asarray(y, dtype=float)
    c = np.cumsum(np.insert(y, 0, 0.0))
    idx = np.arange(1, len(y) + 1)
    lo = np.maximum(idx - w, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def band(xs_list, ys_list):
    """Seeds -> (x, mean, low, high). Curves may differ in length; trims to the shortest."""
    n = min(len(y) for y in ys_list)
    Y = np.array([y[:n] for y in ys_list], dtype=float)
    return np.asarray(xs_list[0][:n]), Y.mean(0), Y.min(0), Y.max(0)


def label_ends(ax, items, pad: float = 0.02, fmt=None):
    """Write each series' name at the right end of its line, nudged apart so labels never overlap.
    items: [(name, x_last, y_last, color)]."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.055
    items = sorted(items, key=lambda t: t[2])
    ys = [t[2] for t in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (name, x, y, c), yl in zip(items, ys):
        txt = name if fmt is None else f"{name}  {fmt(y)}"
        ax.annotate(txt, (x, y), xytext=(6, (yl - y) / (hi - lo) * ax.bbox.height * 0.85), textcoords="offset points",
                    va="center", fontsize=9, color=INK, annotation_clip=False)
        ax.plot([x], [y], "o", ms=4, color=c, clip_on=False)
    ax.margins(x=0.02)


def curves(ax, series: dict, colors: dict = None, labels: bool = True, fmt=None, lw: float = 2):
    """series: {name: (x, y)} or {name: (xs_list, ys_list)} for several seeds (drawn as mean + min/max band)."""
    ends = []
    for i, (name, (x, y)) in enumerate(series.items()):
        c = (colors or {}).get(name, color(i))
        if len(y) and np.ndim(y[0]) == 1:
            x, m, lo, hi = band(x, y)
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
        else:
            x, m = np.asarray(x), np.asarray(y, dtype=float)
        ax.plot(x, m, color=c, lw=lw, label=name)
        ends.append((name, x[-1], m[-1], c))
    if labels:
        label_ends(ax, ends, fmt=fmt)
    return ends


def hbars(ax, names, values, colors=None, fmt="{:.2f}", highlight=None):
    """Horizontal bars, best on top, value printed at the end of each bar."""
    order = np.argsort(values)
    names, values = [names[i] for i in order], [values[i] for i in order]
    cols = [(colors or {}).get(n, PALETTE[0] if n != highlight else PALETTE[1]) for n in names]
    ax.barh(range(len(names)), values, color=cols, height=0.62)
    ax.set_yticks(range(len(names)), names)
    for i, v in enumerate(values):
        ax.text(v, i, " " + fmt.format(v), va="center", fontsize=9, color=INK)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.12)



def waterfall(ax, names, values, unit="tok/s", base_color=INK2):
    """The optimization ladder: one bar per rung, each labelled with its value and its gain over the previous."""
    x = np.arange(len(names))
    cols = [base_color] + [PALETTE[0]] * (len(names) - 1)
    ax.bar(x, values, color=cols, width=0.66)
    for i, v in enumerate(values):
        gain = "" if i == 0 else f"\n×{v / values[i - 1]:.2f}"
        ax.text(i, v, f"{v:.1f}{gain}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, names, rotation=28, ha="right")
    ax.set_ylabel(unit)
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.18)


def plain_log(ax, x: bool = True, y: bool = False, xticks=None, yticks=None):
    """Log axes with plain numbers (64, 128, 1.5) instead of 6×10¹, and no minor-tick clutter."""
    from matplotlib.ticker import FuncFormatter, NullLocator
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    for on, axis, ticks in ((x, ax.xaxis, xticks), (y, ax.yaxis, yticks)):
        if not on:
            continue
        if ticks is not None:
            axis.set_ticks(ticks)
        axis.set_major_formatter(fmt)
        axis.set_minor_locator(NullLocator())
