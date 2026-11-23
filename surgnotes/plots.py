"""Shared plot style and helpers (rounded bars, heatmap cells, colour ramp)"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch, Rectangle

INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SURFACE = "#ffffff"
BLUE, BLUE_LIGHT, BLUE_DARK = "#257de0", "#84b9f3", "#1757ac"
RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
        "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]   # one hue, light to dark
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
RADIUS_PT = 3   # rounded data-end
GAP_PT = 1.5    # white gap between touching marks


def style():
    plt.rcParams.update({
        "font.family": "Helvetica Neue", "font.size": 11, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.linewidth": 0.8,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42,
    })


def pt_to_px(fig, pt):
    return pt / 72 * fig.dpi


def units_per_px(ax):
    """Data units per pixel in x and y (call after the limits are set)"""
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    return 1 / abs(x1 - x0), 1 / abs(y1 - y0)


def rounded_box(ax, x, y, w, h, color, radius_px):
    """Rectangle with corners that look round on screen"""
    ux, uy = units_per_px(ax)
    r_px = min(radius_px, w / ux / 2, h / uy / 2)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r_px * ux}",
                                mutation_aspect=uy / ux, facecolor=color, edgecolor="none"))
    return r_px * ux


def hbar(ax, y, length, height, color, x0=0.0):
    """Horizontal bar, rounded at the data end"""
    if length <= 0:
        return
    r = rounded_box(ax, x0, y - height / 2, length, height, color, pt_to_px(ax.figure, RADIUS_PT))
    ax.add_patch(Rectangle((x0, y - height / 2), min(r, length), height, facecolor=color, edgecolor="none"))


def cell(ax, x, y, w, h, color):
    """Heatmap cell with a white gap around it and slightly rounded corners"""
    ux, uy = units_per_px(ax)
    g = pt_to_px(ax.figure, GAP_PT) / 2
    rounded_box(ax, x + g * ux, y + g * uy, w - 2 * g * ux, h - 2 * g * uy, color, pt_to_px(ax.figure, RADIUS_PT))


def ramp_color(v):
    """0..1 -> blue ramp, light to dark"""
    v = float(np.clip(v, 0, 1)) * (len(RAMP) - 1)
    i = min(int(v), len(RAMP) - 2)
    a, b = np.array(to_rgb(RAMP[i])), np.array(to_rgb(RAMP[i + 1]))
    return tuple(a + (b - a) * (v - i))


def luminance(c):
    ch = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in to_rgb(c)]
    return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]


def text_on(c):
    """White or near-black text, whichever contrasts more with the fill"""
    lum = luminance(c)
    return "#ffffff" if 1.05 / (lum + 0.05) >= (lum + 0.05) / (luminance("#0b0b0b") + 0.05) else "#0b0b0b"


def hgrid(ax, ticks):
    """Hairline vertical gridlines behind horizontal bars"""
    for t in ticks:
        ax.axvline(t, color=GRID, lw=0.8, zorder=0)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
