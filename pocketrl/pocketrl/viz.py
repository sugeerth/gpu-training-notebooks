"""One visual language for every notebook: same colours for the same ideas, thin marks, labels on the lines.

    from pocketrl import viz
    viz.style()                          # call once
    viz.curves(ax, {"GRPO": (x, runs)})  # mean line + band over seeds, labelled at the right end
    viz.grid(ax, env, values=V, policy=pi, path=path)
    viz.q_triangles(ax, env, Q)          # every state split into 4 triangles, one per action
    viz.animate(fig, update, frames)     # an inline animation (Colab, Jupyter)
"""
from __future__ import annotations

import numpy as np

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRIDC, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
NEG, MID, POS = "#ec4647", "#efefef", "#257de0"
CELL = {"#": "#3a3a3a", "G": "#00b894", "L": "#ec4647", "C": "#ec4647", "K": "#f2a600", "D": "#8a6d3b"}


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


# ------------------------------------------------------------------------------------------- grid worlds
def grid(ax, env, values=None, policy=None, path=None, vmin=None, vmax=None, show_values: bool = True,
         key_layer: int = 0, title: str = None, cm=None, fontsize: float = 8, value_fmt: str = "{:.2f}"):
    """Draw a GridWorld: walls/goal/lava, optional state values as colours, policy arrows, and a path."""
    from matplotlib.patches import Rectangle
    H, W = env.H, env.W
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
    ax.set_aspect("equal"); ax.axis("off")
    cm = cm or cmap("diverging")
    if values is not None:
        vals = [values[env.index(r, c, key_layer)] for r in range(H) for c in range(W)
                if env.cell(r, c) not in "#GLC"]
        lim = max(abs(min(vals)), abs(max(vals)), 1e-9) if vals else 1
        vmin = -lim if vmin is None else vmin
        vmax = lim if vmax is None else vmax
    for r in range(H):
        for c in range(W):
            ch = env.cell(r, c)
            s = env.index(r, c, key_layer)
            if ch in CELL:
                fc = CELL[ch]
            elif values is not None:
                fc = cm((values[s] - vmin) / (vmax - vmin + 1e-12))
            else:
                fc = "#f7f7f7"
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc=fc, ec="white", lw=2))
            mark = {"G": "★", "L": "≈", "K": "K", "D": "D", "C": "", "S": ""}.get(ch, "")
            if ch == "S":
                mark = "S"
            if mark:
                ax.text(c, r, mark, ha="center", va="center", fontsize=fontsize + 4,
                        color="white" if ch in "GLC" else INK)
            if values is not None and show_values and ch not in "#GLC":
                ax.text(c, r + 0.32, value_fmt.format(values[s]), ha="center", va="center", fontsize=fontsize - 1.5,
                        color=INK2)
            if policy is not None and ch not in "#GLCD" and not env.terminal(s):
                dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][int(policy[s])]
                ax.annotate("", (c + dc * 0.3, r + dr * 0.3), (c - dc * 0.2, r - dr * 0.2),
                            arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, mutation_scale=11))
    if path:
        ys, xs = zip(*path)
        ax.plot(xs, ys, color=PALETTE[1], lw=3, alpha=0.85, solid_capstyle="round")
        ax.plot(xs[-1], ys[-1], "o", color=PALETTE[1], ms=8)
    if title:
        ax.set_title(title)


def q_triangles(ax, env, Q, key_layer: int = 0, title: str = None, lim: float = None):
    """Each cell becomes 4 triangles (up, right, down, left) coloured by Q(s, a): you can SEE which way looks good."""
    from matplotlib.patches import Polygon, Rectangle
    H, W = env.H, env.W
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
    ax.set_aspect("equal"); ax.axis("off")
    cm = cmap("diverging")
    lim = lim or max(np.abs(Q).max(), 1e-9)
    for r in range(H):
        for c in range(W):
            ch = env.cell(r, c)
            if ch in CELL:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc=CELL[ch], ec="white", lw=1.5))
                continue
            s = env.index(r, c, key_layer)
            corners = {"tl": (c - .5, r - .5), "tr": (c + .5, r - .5), "br": (c + .5, r + .5), "bl": (c - .5, r + .5)}
            tri = [("tl", "tr"), ("tr", "br"), ("br", "bl"), ("bl", "tl")]
            for a, (p1, p2) in enumerate(tri):
                ax.add_patch(Polygon([corners[p1], corners[p2], (c, r)], closed=True,
                                     fc=cm(0.5 + Q[s, a] / (2 * lim)), ec="white", lw=0.6))
            best = int(Q[s].argmax())
            if Q[s].max() != Q[s].min():
                dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][best]
                ax.plot(c + dc * 0.3, r + dr * 0.3, "o", color=INK, ms=3)
    if title:
        ax.set_title(title)


# ------------------------------------------------------------------------------------------- cartpole
def cartpole(ax, state, title: str = None):
    """Draw one CartPole state [x, x_dot, theta, theta_dot]."""
    from matplotlib.patches import FancyBboxPatch
    x, _, th, _ = state
    ax.clear()
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-0.4, 1.4); ax.set_aspect("equal"); ax.axis("off")
    ax.plot([-2.4, 2.4], [0, 0], color="#bbbbbb", lw=2)
    ax.add_patch(FancyBboxPatch((x - 0.25, -0.08), 0.5, 0.16, boxstyle="round,pad=0.02", fc=PALETTE[0], ec="none"))
    L = 1.0
    ax.plot([x, x + L * np.sin(th)], [0.08, 0.08 + L * np.cos(th)], color=PALETTE[1], lw=6,
            solid_capstyle="round")
    ax.plot([x], [0.08], "o", color=INK, ms=5)
    if title:
        ax.set_title(title, fontsize=10)


# ------------------------------------------------------------------------------------------- animation
def animate(fig, update, frames, interval: int = 120):
    """Return an inline HTML animation (works in Colab/Jupyter). `update(i)` redraws frame i."""
    import os
    import matplotlib.pyplot as plt
    from matplotlib import animation
    if os.environ.get("POCKETRL_STATIC"):          # CI / docs: show the last frame as a plain image
        frames = list(frames)
        update(frames[-1])
        plt.show()
        return None
    anim = animation.FuncAnimation(fig, update, frames=frames, interval=interval)
    plt.close(fig)
    try:
        from IPython.display import HTML
        return HTML(anim.to_jshtml(default_mode="once"))
    except Exception:
        return anim


# ------------------------------------------------------------------------------------------- family tree
FAMILY_ORDER = ["foundations", "value-based", "policy gradient", "LLM: preferences", "LLM: critic-free",
                "LLM: fixing GRPO", "LLM: exploration", "LLM: rewards", "LLM: agents", "LLM: distillation",
                "LLM: off-policy", "LLM: systems"]


def family_tree(ax, cards, since: str = "2022-01", implemented=None):
    """A timeline: each method a dot in its family's lane, a thin line to the method it changed."""
    from datetime import date
    def when(c):
        y, m = map(int, c["date"].split("-"))
        return date(y, m, 15)
    keep = [c for c in cards if c["date"] >= since]
    lanes = [f for f in FAMILY_ORDER if any(c["family"] == f for c in keep)]
    ypos = {f: i for i, f in enumerate(lanes)}
    pos = {c["key"]: (when(c), ypos[c["family"]]) for c in keep}
    for c in keep:
        p = c["parent"]
        if p in pos:
            (x0, y0), (x1, y1) = pos[p], pos[c["key"]]
            ax.plot([x0, x1], [y0, y1], color="#cccccc", lw=0.9, zorder=1)
    xs = [pos[c["key"]][0] for c in keep]
    span = max((max(xs) - min(xs)).days, 365)
    w_in = ax.figure.get_size_inches()[0] * 0.85
    per_char = span / (w_in * 72 / 4.6)              # days covered by one 7.5pt character
    ends = {}                                        # (lane, level) -> where the last label there ends
    for c in sorted(keep, key=lambda c: c["date"]):
        x, y = pos[c["key"]]
        impl = implemented is None or c["key"] in implemented
        ax.plot([x], [y], "o", ms=8, color=PALETTE[0] if impl else "#ffffff",
                mec=PALETTE[0], mew=1.6, zorder=3)
        name = c["name"].split(" (")[0]
        half = len(name) * per_char / 2 + 6
        t = x.toordinal()
        level = next((lv for lv in range(4) if ends.get((c["family"], lv), -1e9) < t - half), 0)
        ends[(c["family"], level)] = t + half
        dy = [8, -15, 19, -26][level]
        ax.annotate(name, (x, y), xytext=(0, dy), textcoords="offset points", ha="center",
                    fontsize=7.5, color=INK, zorder=4)
    ax.set_yticks(range(len(lanes)), lanes)
    ax.set_ylim(-0.6, len(lanes) - 0.4)
    ax.grid(axis="y", visible=False)
