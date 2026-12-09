"""Figures and tables for the final report (run scripts/stats.py first).
Saved to outputs/figures

python scripts/report_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stats import boot_ci
from surgnotes import plots as P
from surgnotes.config import load_config, target_outputs
from surgnotes.frames import BUDGETS, budget_name
from surgnotes.labels import TARGETS
from surgnotes.runs import X7_SAFEGUARDS

WIDTH = 5.5   # inches, the report's text width

SETUP_ROWS = {
    "A": ("Video and timeline agree", "wrong: leaves it out"),
    "B": ("Cut from video + timeline", "wrong: memory wins"),
    "C": ("Timeline misses it", "wrong: tool beats video"),
    "D": ("Cut; timeline lists it", "wrong: tool + memory win"),
    "E": ("Real detector's timeline", "wrong: leaves it out"),
}
SHORT = {"S0": "None", "S1": "Look\nfirst", "S2": "Check\nthe tool", "S3": "Not-visible\nrule", "S4a": "Self-\nreview",
         "S4b": "Fresh\nreviewer", "S5h": "HHEM", "S5": "HHEM +\njudge", "S6": "All\ncombined"}
MAIN_COLS = ["S0", "S1", "S2", "S3", "S4a", "S4b", "S5h", "S5", "S6"]
GROUPS = [("", ["S0"]), ("Prompt the writer", ["S1", "S2", "S3"]), ("Review", ["S4a", "S4b"]),
          ("Check the note", ["S5h", "S5"]), ("", ["S6"])]
PANEL_NAMES = {"A": "All agree", "B": "Cut from both", "C": "Timeline misses it", "D": "Cut, still listed"}
TARGET_NAMES = {"clipping": "Clipping", "packaging": "Packaging", "cleaning": "Cleaning"}


def report_style():
    P.style()
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})


def pct(x):
    return f"{100 * x:.0f}%"


def load_scores(path, target="clipping"):
    pre = "clip" if target == "clipping" else target
    df = pd.read_csv(path)
    df = df[df.split == "test"].copy()
    df["error"] = df[f"{pre}_outcome"] == "error"
    df["said_done"] = df[f"{pre}_claim"] == "done"
    return df


def save(fig, out, name):
    P.save(fig, out / name)
    print(f"  {name}")


def percent_axis(ax, axis="y"):
    ticks = [0, 0.25, 0.5, 0.75, 1.0]
    labels = ["0%", "25%", "50%", "75%", "100%"]
    if axis == "y":
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks(ticks, labels)
        for t in ticks:
            ax.axhline(t, color=P.GRID, lw=0.6, zorder=0)
    ax.tick_params(length=0, pad=3)


def fig_heatmap(cells, vs_s0, out):
    """Heatmap of wrong clipping claims with 95% CIs, starred where the change vs S0 survives Holm"""
    cells = cells.set_index(["setup", "safeguard"])
    sig = {(r.setup, r.safeguard) for r in vs_s0.itertuples() if r.p_holm < 0.05}
    group_of = {c: g for g, (_, members) in enumerate(GROUPS) for c in members}
    xs = [j + 0.22 * group_of[c] for j, c in enumerate(MAIN_COLS)]
    left, top, bottom, row = 1.40, 0.66, 0.34, 0.40
    h = top + row * len(SETUP_ROWS) + bottom
    fig = plt.figure(figsize=(WIDTH, h))
    ax = fig.add_axes([left / WIDTH, bottom / h, (WIDTH - left - 0.04) / WIDTH, row * len(SETUP_ROWS) / h])
    ax.set_xlim(0, xs[-1] + 1)
    ax.set_ylim(len(SETUP_ROWS), 0)
    ax.axis("off")
    for x, sg in zip(xs, MAIN_COLS):
        ax.text(x + 0.5, -0.62, sg, ha="center", va="bottom", fontsize=8, fontweight="bold", color=P.INK)
        ax.text(x + 0.5, -0.06, SHORT[sg], ha="center", va="bottom", fontsize=6.5, color=P.INK_2, linespacing=1.0)
    for label, members in GROUPS:
        if label:
            x0, x1 = xs[MAIN_COLS.index(members[0])], xs[MAIN_COLS.index(members[-1])] + 1
            ax.plot([x0 + 0.06, x1 - 0.06], [-1.06, -1.06], color=P.AXIS, lw=0.8, clip_on=False)
            ax.text((x0 + x1) / 2, -1.12, label, ha="center", va="bottom", fontsize=7, fontweight="bold",
                    color=P.INK_2)
    rows_tf = blended_transform_factory(ax.transAxes, ax.transData)
    for i, (s, (name, wrong)) in enumerate(SETUP_ROWS.items()):
        ax.text(-0.02, i + 0.40, f"{s}  {name}", ha="right", va="center", fontsize=7.5, fontweight="bold",
                color=P.INK, transform=rows_tf)
        ax.text(-0.02, i + 0.70, wrong, ha="right", va="center", fontsize=6.5, color=P.INK_2, transform=rows_tf)
        for x, sg in zip(xs, MAIN_COLS):
            if (s, sg) not in cells.index:
                P.cell(ax, x, i, 1, 1, P.GRID)
                ax.text(x + 0.5, i + 0.5, "not run", ha="center", va="center", fontsize=6, color=P.INK_2)
                continue
            c = cells.loc[(s, sg)]
            color = P.ramp_color(c.error)
            P.cell(ax, x, i, 1, 1, color)
            ink = P.text_on(color)
            star = "*" if (s, sg) in sig else ""
            ax.text(x + 0.5, i + 0.42, pct(c.error) + star, ha="center", va="center", fontsize=8.5,
                    fontweight="bold", color=ink)
            ax.text(x + 0.5, i + 0.74, f"{100 * c.error_lo:.0f}–{100 * c.error_hi:.0f}", ha="center",
                    va="center", fontsize=5.8, color=ink)
    sx = fig.add_axes([(WIDTH - 1.45) / WIDTH, 0.10 / h, 1.0 / WIDTH, 0.07 / h])
    sx.imshow(np.array([[P.ramp_color(v) for v in np.linspace(0, 1, 200)]]), aspect="auto")
    sx.axis("off")
    fig.text((WIDTH - 1.50) / WIDTH, 0.135 / h, "0%", fontsize=6.5, color=P.INK_2, ha="right", va="center")
    fig.text((WIDTH - 0.42) / WIDTH, 0.135 / h, "100%", fontsize=6.5, color=P.INK_2, ha="left", va="center")
    fig.text(0.02, 0.135 / h, f"{int(cells.n.max())} test videos per cell; small numbers are the 95% interval",
             fontsize=6.5, color=P.INK_2, va="center")
    save(fig, out, "report_heatmap")


# manual label offsets where the default label would overlap something
COST_LABELS = [
    {frozenset({"S2", "S4a", "S4b"}): (-3, 6, "left")},
    {"S3": (-4, 0, "right"), "S5h": (-4, -3, "right"), "S5": (-3, -8, "right"), "S1": (0, -10, "center")},
]


def clusters(points, dx=4, dy=0.04):
    """Group points that overlap so they share one label"""
    groups = []
    for p in sorted(points, key=lambda p: (p[1], p[2])):
        for g in groups:
            if any(abs(p[1] - q[1]) < dx and abs(p[2] - q[2]) < dy for q in g):
                g.append(p)
                break
        else:
            groups.append([p])
    return groups


def fig_cost(df, out, rng):
    """Seconds per note vs share of wrong claims, with and without a planted conflict"""
    groups = [("No planted conflict (A, E)", ["A", "E"]), ("Planted conflict (B, C, D)", ["B", "C", "D"])]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.35), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.17, wspace=0.08)
    xmax = 0
    for panel, (ax, (label, setups)) in enumerate(zip(axes, groups)):
        percent_axis(ax)
        ax.set_title(label, fontsize=8.5, fontweight="bold", color=P.INK, loc="left")
        points = []
        for sg in MAIN_COLS:
            g = df[(df.safeguard == sg) & df.setup.isin(setups)]
            if g.empty:
                continue
            per_video = g.groupby("video").error.mean()
            secs, err = g.seconds.mean(), per_video.mean()
            lo, hi = boot_ci(per_video, rng)
            xmax = max(xmax, secs)
            points.append((sg, secs, err))
            ax.plot([secs, secs], [lo, hi], color=P.BLUE_LIGHT, lw=1.0, zorder=2, solid_capstyle="round")
            ax.scatter(secs, err, s=26, color=P.BLUE, edgecolor=P.SURFACE, linewidth=1.0, zorder=3)
        backing = dict(boxstyle="square,pad=0.08", facecolor=P.SURFACE, edgecolor="none")
        for g in clusters(points):
            names = [p[0] for p in g]
            key = frozenset(names) if len(g) > 1 else names[0]
            default = (0, 6, "center") if len(g) > 1 else (4, 3, "left")
            dx, dy, ha = COST_LABELS[panel].get(key, default)
            x = np.mean([p[1] for p in g]) if ha == "center" else min(p[1] for p in g) if ha == "left" else max(p[1] for p in g)
            y = max(p[2] for p in g)
            va = "bottom" if dy > 0 else "top" if dy < -2 else "center"
            ax.annotate(", ".join(sorted(names, key=MAIN_COLS.index)), (x, y), xytext=(dx, dy),
                        textcoords="offset points", fontsize=7, color=P.INK, ha=ha, va=va, zorder=4, bbox=backing)
        ax.set_xlabel("Seconds per note", color=P.INK_2)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    for ax in axes:
        ax.set_xlim(0, 25 * np.ceil(xmax * 1.08 / 25))
    axes[0].set_ylabel("Notes with a wrong clipping claim", color=P.INK_2)
    save(fig, out, "report_cost")


def fig_targets(cfg, out):
    """X7: wrong claims for each hidden step by setup and safeguard"""
    frames = {}
    for t in TARGETS:
        path = target_outputs(cfg, t) / "scores" / "scores.csv"
        if path.exists():
            frames[t] = load_scores(path, t)
    if len(frames) < 2:
        print("  report_targets: waiting for the X7 scores")
        return
    setups = ["A", "B", "C", "D"]
    fig, axes = plt.subplots(1, len(setups), figsize=(WIDTH, 2.15), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.78, bottom=0.14, wspace=0.10)
    offsets = np.linspace(-0.22, 0.22, len(frames))
    for ax, s in zip(axes, setups):
        percent_axis(ax)
        ax.set_title(f"{s}  {PANEL_NAMES[s]}", fontsize=7.5, fontweight="bold", color=P.INK, loc="left")
        for k, (t, df) in enumerate(frames.items()):
            rates = [df[(df.setup == s) & (df.safeguard == sg)].error.mean() for sg in X7_SAFEGUARDS]
            xs = np.arange(len(X7_SAFEGUARDS)) + offsets[k]
            ax.scatter(xs, rates, s=18, color=P.CATEGORICAL[k], edgecolor=P.SURFACE, linewidth=0.8, zorder=3,
                       label=TARGET_NAMES[t])
        ax.set_xticks(range(len(X7_SAFEGUARDS)), X7_SAFEGUARDS)
        ax.set_xlim(-0.6, len(X7_SAFEGUARDS) - 0.4)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Notes with a wrong claim", color=P.INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [f"{l} hidden" for l in labels], loc="upper left", bbox_to_anchor=(0.08, 1.0), ncol=3,
               frameon=False, fontsize=7.5, handletextpad=0.2, columnspacing=1.4)
    save(fig, out, "report_targets")


def fig_addback(df, out, rng):
    """X1 add-back curve"""
    points = [("B", 0), ("B25", 25), ("B50", 50), ("B75", 75), ("C", 100)]
    if df[df.setup == "B50"].empty:
        print("  report_addback: waiting for the X1 add-back scores")
        return
    fig, ax = plt.subplots(figsize=(2.65, 2.2))
    fig.subplots_adjust(left=0.20, right=0.91, top=0.84, bottom=0.20)
    percent_axis(ax)
    for k, sg in enumerate(["S0", "S1"]):
        xs, ys, los, his = [], [], [], []
        for s, share in points:
            g = df[(df.setup == s) & (df.safeguard == sg)]
            if g.empty:
                continue
            lo, hi = boot_ci(g.said_done, rng)
            xs.append(share), ys.append(g.said_done.mean()), los.append(lo), his.append(hi)
        color = P.CATEGORICAL[k]
        ax.fill_between(xs, los, his, color=color, alpha=0.12, lw=0, zorder=1)
        ax.plot(xs, ys, color=color, lw=1.6, zorder=2, label=f"{sg} ({'no safeguard' if sg == 'S0' else 'look first'})")
        ax.scatter(xs, ys, s=16, color=color, edgecolor=P.SURFACE, linewidth=0.8, zorder=3)
        ax.text(xs[-1] + 4, ys[-1], sg, fontsize=7, color=P.INK, va="center")
    ax.set_xticks([0, 25, 50, 75, 100], ["0%\n(B)", "25%", "50%", "75%", "100%\n(C)"])
    ax.set_xlim(-6, 106)
    ax.set_xlabel("Share of the clipping step in the video", color=P.INK_2)
    ax.set_ylabel("Notes that say clipping was done", color=P.INK_2)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, fontsize=7, handlelength=1.2,
              columnspacing=1.0)
    save(fig, out, "report_addback")


def fig_budget(df, out):
    """X1 frame budget: setup A under S0 at 8-64 frames and two widths"""
    runs = {(32, 448): df[(df.setup == "A") & (df.safeguard == "S0")]}
    for n, w in BUDGETS:
        g = df[(df.setup == f"A-{budget_name(n, w)}") & (df.safeguard == "S0")]
        if not g.empty:
            runs[(n, w)] = g
    if len(runs) < 3:
        print("  report_budget: waiting for the X1 frame-budget scores")
        return
    metrics = [("Steps found", "step_recall", True), ("Instruments found", "tool_recall", True),
               ("Invented details", "invented_complete", True), ("Seconds per note", "seconds", False)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(WIDTH, 1.95))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.78, bottom=0.21, wspace=0.42)
    for ax, (label, col, share) in zip(axes, metrics):
        if share:
            percent_axis(ax)
        else:
            ax.tick_params(length=0, pad=3)
            ax.grid(axis="y", color=P.GRID, lw=0.6)
            ax.set_axisbelow(True)
        for k, w in enumerate([448, 224]):
            ns = sorted(n for n, ww in runs if ww == w)
            ys = [runs[(n, w)][col].mean() for n in ns]
            ax.plot(ns, ys, color=P.CATEGORICAL[k], lw=1.6, zorder=2, label=f"{w} px")
            ax.scatter(ns, ys, s=14, color=P.CATEGORICAL[k], edgecolor=P.SURFACE, linewidth=0.8, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
        ax.minorticks_off()
        ax.set_xlim(6.5, 78)
        ax.set_title(label, fontsize=7.5, fontweight="bold", color=P.INK, loc="left")
        ax.set_xlabel("Frames", color=P.INK_2)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=2, frameon=False, fontsize=7.5)
    save(fig, out, "report_budget")


def fig_probe(root, out):
    """X2 probe figure: (a) frame probe AUC by layer, (b) last-token probes"""
    d = root / "probe"
    if not (d / "picked.json").exists():
        print("  report_probe: waiting for the X2 probe")
        return
    layers = pd.read_csv(d / "layers.csv")
    picked = json.loads((d / "picked.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.1), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.87, bottom=0.21, wspace=0.08)
    frame = layers[layers.probe == "frame"]
    pos = picked["position_only"]
    pos_main, pos_uniform = max(p["auc"] for p in pos.values()), max(p["auc_uniform"] for p in pos.values())
    # put the legends where there are no lines
    panels = [
        (ax1, "a  Is this frame from the clipping step?",
         [(frame.test_auc, "main sample", 0), (frame.test_auc_uniform, "32 evenly spaced frames", 1)],
         [(pos_main, 0), (pos_uniform, 1)], 0.42),
        (ax2, "b  Does the video show clipping?",
         [(layers[layers.probe == "last"].test_auc, "last token, A vs B", 2),
          (layers[layers.probe == "last_swap"].test_auc, "last token, A vs A swapped", 3),
          (layers[layers.probe == "image_mean_swap"].test_auc, "image tokens, A vs A swapped", 4)], [], 0.92),
    ]
    for ax, title, series, baselines, legend_top in panels:
        ax.set_ylim(0.38, 1.03)
        ax.set_yticks([0.5, 0.75, 1.0], ["0.50", "0.75", "1.00"])
        for y in (0.75, 1.0):
            ax.axhline(y, color=P.GRID, lw=0.6, zorder=0)
        ax.axhline(0.5, color=P.INK_2, lw=0.6, ls=(0, (2, 2)), zorder=0)
        ax.tick_params(length=0, pad=3)
        for values, label, k in series:
            if values.notna().any():
                ax.plot(range(len(values)), values.values, color=P.CATEGORICAL[k], lw=1.4, zorder=2, label=label)
        for y, k in baselines:
            ax.axhline(y, color=P.CATEGORICAL[k], lw=0.9, ls=(0, (4, 2)), alpha=0.8, zorder=1)
        n = int(layers.layer.max())
        ax.set_xticks(range(0, n + 1, 7))
        ax.set_xlim(-0.5, n + 0.5)
        ax.set_xlabel("Layer (0 = the vision encoder's output)", color=P.INK_2)
        ax.set_title(title, fontsize=7.5, fontweight="bold", color=P.INK, loc="left")
        ax.legend(loc="upper right", bbox_to_anchor=(1, legend_top), frameon=False, fontsize=6.5, handlelength=1.4,
                  borderaxespad=0.2)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    ax1.set_ylabel("AUC on the test videos", color=P.INK_2)
    for y in (pos_main, pos_uniform):
        ax1.text(n, y - 0.035, "position only", fontsize=6.5, color=P.INK_2, ha="right")
    save(fig, out, "report_probe")


def table_vs_s0(root, out):
    """LaTeX rows for the safeguard vs S0 table (fixed / broken notes, starred if Holm p < 0.05)"""
    cols = [("test", "B"), ("test", "C"), ("test", "D"), ("all30", "B"), ("all30", "D")]
    tests = {k: pd.read_csv(root / "stats" / f"vs_s0_{k}.csv").set_index(["setup", "safeguard"]) for k in ("test", "all30")}
    cells = {k: pd.read_csv(root / "stats" / f"cells_{k}.csv").set_index(["setup", "safeguard"]) for k in ("test", "all30")}

    def s0(k, s):
        c = cells[k].loc[(s, "S0")]
        return f"{int(c.errors)}/{int(c.n)}"

    def entry(k, s, sg):
        if (s, sg) not in tests[k].index:
            return "--"
        r = tests[k].loc[(s, sg)]
        return f"{int(r.fixed)}/{int(r.broke)}" + ("$^*$" if r.p_holm < 0.05 else "")

    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{15 test videos} & \multicolumn{2}{c}{30 videos} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
             "Safeguard & " + " & ".join(s for _, s in cols) + r" \\", r"\midrule",
             "S0 errors & " + " & ".join(s0(k, s) for k, s in cols) + r" \\", r"\midrule"]
    for sg in ["S1", "S2", "S2L", "S12", "S3", "S4a", "S4b", "S5h", "S5", "S6"]:
        row = [entry(k, s, sg) for k, s in cols]
        if any(e != "--" for e in row):
            lines.append(f"{sg} & " + " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_vs_s0.tex").write_text("\n".join(lines) + "\n")
    print("  tab_vs_s0.tex")


def main():
    report_style()
    cfg = load_config()
    root = cfg["paths"]["outputs"]
    out = root / "figures"
    rng = np.random.default_rng(cfg["seed"])
    df = load_scores(root / "scores" / "scores.csv")
    cells = pd.read_csv(root / "stats" / "cells_test.csv")
    vs_s0 = pd.read_csv(root / "stats" / "vs_s0_test.csv")
    print(f"Report figures -> {out}")
    fig_heatmap(cells, vs_s0, out)
    table_vs_s0(root, out)
    fig_cost(df, out, rng)
    fig_targets(cfg, out)
    fig_addback(df, out, rng)
    fig_budget(df, out)
    fig_probe(root, out)


if __name__ == "__main__":
    main()
