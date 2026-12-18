"""Unified static-figure style (paper figures, light surface, PDF + PNG).

Palette: the validated reference palette of the dataviz method (categorical slots in fixed order,
single-hue blue sequential ramp, blue<->red diverging with gray midpoint). Roles are fixed across
all figures so a method keeps its color everywhere.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CONTROL = "#9c9c9c"
ROLE = {"native": SLOTS[0], "direct": SLOTS[1], "aligned": SLOTS[2], "full_patch": SLOTS[3], "control": CONTROL}
SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
       "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff"] + SEQ)
DIV_CMAP = LinearSegmentedColormap.from_list("div_blue_red", ["#0e3d7e", "#338ced", "#efefef", "#f07070", "#b01e1f"])

LOOP_LABEL = {"it1_post": "L1 post", "it2_post": "L2 post", "it3_post": "L3 post", "it4_post": "L4 post",
              "it1_L12": "L1·l12", "it2_L12": "L2·l12", "it3_L12": "L3·l12", "it4_L12": "L4·l12"}


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlecolor": INK, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "savefig.dpi": 220,
        "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def heatmap(ax, M, rows, cols, title="", vmin=0, vmax=100, cmap=None, fmt="{:.0f}", diverging=False,
            xlabel="test / applied at", ylabel="trained at"):
    cmap = cmap or (DIV_CMAP if diverging else SEQ_CMAP)
    M = np.asarray(M, float)
    im = ax.imshow(M, vmin=vmin, vmax=vmax, cmap=cmap, aspect="equal")
    for (r, c), v in np.ndenumerate(M):
        if np.isnan(v):
            ax.text(c, r, "–", ha="center", va="center", color=INK2, fontsize=6.5)
            continue
        frac = (v - vmin) / (vmax - vmin + 1e-12)
        dark = (abs(frac - 0.5) > 0.3) if diverging else frac > 0.55
        ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=6.5, color="white" if dark else INK)
    ax.set_xticks(range(len(cols)), [LOOP_LABEL.get(c, c) for c in cols], rotation=0)
    ax.set_yticks(range(len(rows)), [LOOP_LABEL.get(r, r) for r in rows])
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return im


def save(fig, path_stem):
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path_stem.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
