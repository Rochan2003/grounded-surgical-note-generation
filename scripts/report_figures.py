"""Figures and tables for the final report (run scripts/stats.py first).
Saved to outputs/figures

python scripts/report_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stats import boot_ci
from surgnotes import plots as P
from surgnotes.config import load_config, target_outputs
from surgnotes.frames import BUDGETS, budget_name
from surgnotes.labels import CLIP, PHASE_NAMES, TARGETS, step_span, video_name
from surgnotes.prompts import mmss
from surgnotes.runs import X7_SAFEGUARDS
from surgnotes.setups import build_setup, detector_found, detector_timeline, label_timeline, timeline_without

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

# example video for the overview and frames figures
EXAMPLE_VIDEO = 43
CLIP_RED = P.CATEGORICAL[7]
STEP_COLORS = {CLIP: CLIP_RED, "CalotTriangleDissection": P.BLUE_LIGHT, "GallbladderDissection": "#f5c86e"}
OTHER_STEP = "#dcdcdc"
SETUP_NAMES = {"A": "All agree", "B": "Cut from both", "C": "Timeline misses it", "D": "Cut, still listed",
               "E": "Real detector"}
# expected clipping claim per setup
SETUP_ANSWERS = {"A": ("done", "all three say done"), "B": ("not done or silent", "only memory says done"),
                 "C": ("done", "video + memory"), "D": ("not done or silent", "tool + memory")}
# rows of the summary figure
SUMMARY_ROWS = [("S1", "Look first"), ("S2", "Check the tool"), ("S3", "Not-visible rule"), ("S4a", "Self-review"),
                ("S4b", "Fresh reviewer"), ("S5h", "HHEM"), ("S5", "HHEM + judge"), ("S6", "All combined"),
                ("X8", "Encoder-probe check"), ("X9", "Detector frame check")]
FRAME_CHECKS = {"X8": "encoder_check", "X9": "detector_check"}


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


def corner_key(fig, h, lines):
    """Notes and the colour scale in the empty top-left corner of a heatmap"""
    for k, text in enumerate(lines):
        fig.text(0.05 / WIDTH, 1 - (0.10 + 0.13 * k) / h, text, fontsize=6.5, color=P.INK_2, va="center")
    y = 1 - (0.14 + 0.13 * len(lines)) / h
    sx = fig.add_axes([0.22 / WIDTH, y - 0.035 / h, 0.45 / WIDTH, 0.07 / h])
    sx.imshow(np.array([[P.ramp_color(v) for v in np.linspace(0, 1, 200)]]), aspect="auto")
    sx.axis("off")
    fig.text(0.19 / WIDTH, y, "0%", fontsize=6.5, color=P.INK_2, ha="right", va="center")
    fig.text(0.70 / WIDTH, y, "100%", fontsize=6.5, color=P.INK_2, ha="left", va="center")


def fig_heatmap(cells, vs_s0, out):
    """Heatmap of wrong clipping claims with 95% CIs, starred where the change vs S0 survives Holm"""
    cells = cells.set_index(["setup", "safeguard"])
    sig = {(r.setup, r.safeguard) for r in vs_s0.itertuples() if r.p_holm < 0.05}
    group_of = {c: g for g, (_, members) in enumerate(GROUPS) for c in members}
    xs = [j + 0.22 * group_of[c] for j, c in enumerate(MAIN_COLS)]
    left, top, bottom, row = 1.40, 0.66, 0.06, 0.35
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
        ax.text(-0.02, i + 0.36, f"{s}  {name}", ha="right", va="center", fontsize=7.5, fontweight="bold",
                color=P.INK, transform=rows_tf)
        ax.text(-0.02, i + 0.70, wrong, ha="right", va="center", fontsize=6.5, color=P.INK_2, transform=rows_tf)
        for x, sg in zip(xs, MAIN_COLS):
            if (s, sg) not in cells.index:
                P.cell(ax, x, i, 1, 1, P.GRID)
                ax.text(x + 0.5, i + 0.5, "not run", ha="center", va="center", fontsize=6.5, color=P.INK_2)
                continue
            c = cells.loc[(s, sg)]
            color = P.ramp_color(c.error)
            P.cell(ax, x, i, 1, 1, color)
            ink = P.text_on(color)
            star = "*" if (s, sg) in sig else ""
            ax.text(x + 0.5, i + 0.37, pct(c.error) + star, ha="center", va="center", fontsize=8.5,
                    fontweight="bold", color=ink)
            ax.text(x + 0.5, i + 0.73, f"{100 * c.error_lo:.0f}–{100 * c.error_hi:.0f}", ha="center",
                    va="center", fontsize=6.5, color=ink)
    corner_key(fig, h, [f"{int(cells.n.max())} test videos per cell", "small numbers: 95% interval"])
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
    # one heatmap per hidden step, setups as rows and safeguards as columns, same colours as the main heatmap
    setups = ["A", "B", "C", "D"]
    ncol, gap = len(X7_SAFEGUARDS), 0.35
    left, top, bottom, row = 1.02, 0.50, 0.06, 0.27
    h = top + row * len(setups) + bottom
    fig = plt.figure(figsize=(WIDTH, h))
    ax = fig.add_axes([left / WIDTH, bottom / h, (WIDTH - left - 0.04) / WIDTH, row * len(setups) / h])
    ax.set_xlim(0, len(frames) * (ncol + gap) - gap)
    ax.set_ylim(len(setups), 0)
    ax.axis("off")
    for k, (t, df) in enumerate(frames.items()):
        x0 = k * (ncol + gap)
        ax.plot([x0 + 0.06, x0 + ncol - 0.06], [-0.72, -0.72], color=P.AXIS, lw=0.8, clip_on=False)
        ax.text(x0 + ncol / 2, -0.80, f"{TARGET_NAMES[t]} hidden", ha="center", va="bottom", fontsize=7.5,
                fontweight="bold", color=P.INK)
        for j, sg in enumerate(X7_SAFEGUARDS):
            ax.text(x0 + j + 0.5, -0.10, sg, ha="center", va="bottom", fontsize=7, fontweight="bold", color=P.INK)
            for i, s in enumerate(setups):
                g = df[(df.setup == s) & (df.safeguard == sg)]
                if g.empty:
                    P.cell(ax, x0 + j, i, 1, 1, P.GRID)
                    continue
                color = P.ramp_color(g.error.mean())
                P.cell(ax, x0 + j, i, 1, 1, color)
                ax.text(x0 + j + 0.5, i + 0.52, f"{100 * g.error.mean():.0f}", ha="center", va="center",
                        fontsize=7.5, fontweight="bold", color=P.text_on(color))
    rows_tf = blended_transform_factory(ax.transAxes, ax.transData)
    for i, s in enumerate(setups):
        ax.text(-0.012, i + 0.52, f"{s}  {PANEL_NAMES[s]}", ha="right", va="center", fontsize=7.5,
                fontweight="bold", color=P.INK, transform=rows_tf)
    corner_key(fig, h, ["Wrong claims (%)"])
    save(fig, out, "report_targets")


ADDBACK_POINTS = [("B", 0), ("B25", 25), ("B50", 50), ("B75", 75), ("C", 100)]


def addback_panel(ax, df, rng):
    """Add-back panel: notes saying clipping was done vs how much is put back"""
    percent_axis(ax)
    for k, sg in enumerate(["S0", "S1"]):
        xs, ys, los, his = [], [], [], []
        for s, share in ADDBACK_POINTS:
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
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def fig_addback(df, out, rng):
    """X1 add-back curve"""
    if df[df.setup == "B50"].empty:
        print("  report_addback: waiting for the X1 add-back scores")
        return
    fig, ax = plt.subplots(figsize=(2.65, 2.2))
    fig.subplots_adjust(left=0.20, right=0.91, top=0.84, bottom=0.20)
    addback_panel(ax, df, rng)
    ax.set_xlabel("Share of the clipping step in the video", color=P.INK_2)
    ax.set_ylabel("Notes that say clipping was done", color=P.INK_2)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, fontsize=7, handlelength=1.2,
              columnspacing=1.0)
    save(fig, out, "report_addback")


BUDGET_METRICS = [("Steps found", "step_recall", True), ("Instruments found", "tool_recall", True),
                  ("Invented details", "invented_complete", True), ("Seconds per note", "seconds", False)]


def budget_runs(df):
    """Setup A / S0 runs at each frame budget, keyed by (frames, width)"""
    runs = {(32, 448): df[(df.setup == "A") & (df.safeguard == "S0")]}
    for n, w in BUDGETS:
        g = df[(df.setup == f"A-{budget_name(n, w)}") & (df.safeguard == "S0")]
        if not g.empty:
            runs[(n, w)] = g
    return runs


def budget_panel(ax, runs, col, share):
    """One measure against the number of frames, a line per image width"""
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
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def fig_budget(df, out):
    """X1 frame budget: setup A under S0 at 8-64 frames and two widths"""
    runs = budget_runs(df)
    if len(runs) < 3:
        print("  report_budget: waiting for the X1 frame-budget scores")
        return
    fig, axes = plt.subplots(1, len(BUDGET_METRICS), figsize=(WIDTH, 1.95))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.78, bottom=0.21, wspace=0.42)
    for ax, (label, col, share) in zip(axes, BUDGET_METRICS):
        budget_panel(ax, runs, col, share)
        ax.set_title(label, fontsize=7.5, fontweight="bold", color=P.INK, loc="left")
        ax.set_xlabel("Frames", color=P.INK_2)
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
    h = 1.75
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, h), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=1 - 0.28 / h, bottom=0.44 / h, wspace=0.08)
    frame = layers[layers.probe == "frame"]
    pos = picked["position_only"]
    pos_main, pos_uniform = max(p["auc"] for p in pos.values()), max(p["auc_uniform"] for p in pos.values())
    # put the legends where there are no lines
    panels = [
        (ax1, "a  Is this frame from the clipping step?",
         [(frame.test_auc, "main sample", 0), (frame.test_auc_uniform, "32 evenly spaced frames", 1)],
         [(pos_main, 0), (pos_uniform, 1)], dict(loc="lower left", bbox_to_anchor=(0, 0.2))),
        (ax2, "b  Does the video show clipping?",
         [(layers[layers.probe == "last"].test_auc, "last token, A vs B", 2),
          (layers[layers.probe == "last_swap"].test_auc, "last token, A vs A swapped", 3),
          (layers[layers.probe == "image_mean_swap"].test_auc, "image tokens, A vs A swapped", 4)], [],
         dict(loc="upper right", bbox_to_anchor=(1, 0.92))),
    ]
    for ax, title, series, baselines, legend_at in panels:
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
        ax.legend(**legend_at, frameon=False, fontsize=7, handlelength=1.4, borderaxespad=0.2)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    ax1.set_ylabel("AUC on the test videos", color=P.INK_2)
    for y in (pos_main, pos_uniform):
        ax1.text(n, y - 0.015, "position only", fontsize=7, color=P.INK_2, ha="right", va="top")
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


def wrong_spans(truth, timeline, min_len=1.0):
    """Spans where the timeline disagrees with the real step"""
    cuts = sorted({s[k] for s in truth + timeline for k in ("start", "end")})

    def step_at(segs, t):
        return next((s["phase"] for s in segs if s["start"] <= t < s["end"]), None)

    spans = []
    for a, b in zip(cuts, cuts[1:]):
        if step_at(truth, (a + b) / 2) == step_at(timeline, (a + b) / 2):
            continue
        if spans and abs(spans[-1][1] - a) < 1e-6:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    return [(a, b) for a, b in spans if b - a >= min_len]


def flow_box(ax, x, y, w, h, title, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", facecolor=P.SURFACE,
                                edgecolor=P.AXIS, lw=0.8))
    if sub is None:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=7, color=P.INK)
        return
    two = "\n" in sub
    ax.text(x + w / 2, y + h * (0.75 if two else 0.66), title, ha="center", va="center", fontsize=7.5,
            fontweight="bold", color=P.INK)
    ax.text(x + w / 2, y + h * (0.32 if two else 0.30), sub, ha="center", va="center", fontsize=7, color=P.INK_2,
            linespacing=1.05)


def flow_arrow(ax, x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color=P.INK_2, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))


def flow_tag(ax, x, y, text, line_x=None, to_y=None, ha="center"):
    """Safeguard tag under a box with a thin line up to it"""
    ax.text(x, y, text, ha=ha, va="center", fontsize=7, color=P.INK, zorder=3,
            bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.3", facecolor="#eaf2fd", edgecolor="none"))
    if to_y is not None:
        ax.plot([line_x, line_x], [y + 0.06, to_y], color=P.BLUE_LIGHT, lw=0.8, zorder=1)


def fig_overview(cfg, out):
    """Overview figure: (a) the pipeline, (b) the five setups for one test video"""
    data, root = cfg["paths"]["data"], cfg["paths"]["outputs"]
    name = video_name(EXAMPLE_VIDEO)
    sheet = json.loads((data / "fact_sheets" / f"{name}.json").read_text())
    frame_log = json.loads((data / "frames" / name / "frames.json").read_text())
    pred = json.loads((root / "detector" / cfg["detector"]["use"] / f"{name}.json").read_text())
    span = step_span(sheet, CLIP)
    setups, video = {}, {}
    for s in "ABCDE":
        tool = detector_timeline(pred, sheet) if s == "E" else None
        setups[s] = build_setup(s, sheet, frame_log, "phase", tool)
        # real steps of the shown frames (cut videos are shorter)
        video[s] = timeline_without(sheet, CLIP, span) if s in ("B", "D") else label_timeline(sheet)
    found = detector_found(pred, sheet, CLIP)
    answers = dict(SETUP_ANSWERS, E=("done", "the detector found it" if found else "the detector missed it"))

    H, top = 2.70, 1.00
    fig = plt.figure(figsize=(WIDTH, H))

    # a: the pipeline, in inches
    pa = fig.add_axes([0, (H - top) / H, 1, top / H])
    pa.set_xlim(0, WIDTH)
    pa.set_ylim(0, top)
    pa.axis("off")
    pa.text(0.02, top - 0.03, "a  How a note is written and scored", ha="left", va="top", fontsize=8,
            fontweight="bold", color=P.INK)
    mid, bh = 0.56, 0.38
    inputs = ["32 frames + mm:ss times", "Step timeline", "Note template, 6 sections"]
    for k, text in enumerate(inputs):
        y = mid + 0.20 * (1 - k)
        flow_box(pa, 0.02, y - 0.08, 1.10, 0.16, text)
        pa.plot([1.12, 1.19], [y, y], color=P.INK_2, lw=0.8)
    pa.plot([1.19, 1.19], [mid - 0.20, mid + 0.20], color=P.INK_2, lw=0.8)
    boxes = [(1.36, 0.98, "Writer", "Qwen2.5-VL-7B, 4-bit"), (2.52, 0.80, "Operative note", "6 sections"),
             (3.50, 0.95, "Claim extractor", "Llama 3.1 8B, 4-bit"),
             (4.63, 0.85, "Claims (JSON)", "scored against\nthe Cholec80 labels")]
    flow_arrow(pa, 1.19, boxes[0][0], mid)
    for (x, w, title, sub), nxt in zip(boxes, boxes[1:] + [None]):
        flow_box(pa, x, mid - bh / 2, w, bh, title, sub)
        if nxt is not None:
            flow_arrow(pa, x + w, nxt[0], mid)
    low = mid - bh / 2
    writer, note, claims = boxes[0], boxes[1], boxes[3]
    centre = writer[0] + writer[1] / 2
    flow_tag(pa, centre, 0.215, "S1–S3 change how it writes", centre, low)
    flow_tag(pa, note[0] + 0.58, 0.215, "S4a, S4b review it", note[0] + 0.58, low)
    flow_tag(pa, note[0] + 0.10, 0.06, "S5 checks it against the timeline", note[0] + 0.10, low)
    flow_tag(pa, WIDTH - 0.04, 0.215, "X8, X9 check it against the frames", claims[0] + claims[1] / 2, low, ha="right")
    flow_tag(pa, 0.06, 0.06, "S6 runs S1–S3, S4b and S5 together", ha="left")

    # b: the setups, on a minutes axis
    left, right = 1.55, 1.06
    band, ticks, legend = 0.18, 0.15, 0.16
    pb_h = H - top - band - ticks - legend
    pb = fig.add_axes([left / WIDTH, (ticks + legend) / H, (WIDTH - left - right) / WIDTH, pb_h / H])
    minutes = np.ceil(sheet["duration"] / 60 / 10) * 10
    pb.set_xlim(0, minutes)
    pb.set_ylim(5, 0)
    for side in ("left", "right", "top", "bottom"):
        pb.spines[side].set_visible(False)
    pb.set_yticks([])
    pb.set_xticks(np.arange(0, minutes + 1, 10))
    pb.tick_params(axis="x", length=0, pad=2, labelsize=7)
    for t in np.arange(0, minutes + 1, 10):
        pb.axvline(t, color=P.GRID, lw=0.6, zorder=0)
    ticks_row, va, _ = pb.get_xaxis_text1_transform(2)
    pb.text(-0.9, 0, "min", transform=ticks_row, ha="right", va=va, fontsize=7, color=P.INK_2)
    fig.text(0.02 / WIDTH, (H - top - 0.03) / H, f"b  The five setups, test video {EXAMPLE_VIDEO}", ha="left",
             va="top", fontsize=8, fontweight="bold", color=P.INK)
    fig.text((WIDTH - right + 0.10) / WIDTH, (H - top - 0.03) / H, "Correct claim", ha="left", va="top", fontsize=7,
             fontweight="bold", color=P.INK)
    inch_x = blended_transform_factory(fig.dpi_scale_trans, pb.transData)
    bar = 0.24
    with plt.rc_context({"hatch.linewidth": 0.6}):
        for i, s in enumerate("ABCDE"):
            rows = [(video[s], i + 0.27, "video"), (setups[s]["timeline"], i + 0.67, "timeline")]
            for segs, y, label in rows:
                for seg in segs:
                    pb.add_patch(Rectangle((seg["start"] / 60, y - bar / 2), (seg["end"] - seg["start"]) / 60, bar,
                                           facecolor=STEP_COLORS.get(seg["phase"], OTHER_STEP), edgecolor=P.SURFACE,
                                           lw=0.5, zorder=2))
                pb.text(left - 0.05, y, label, transform=inch_x, ha="right", va="center", fontsize=7, color=P.INK_2)
            y_tl = rows[1][1]
            for a, b in wrong_spans(video[s], setups[s]["timeline"]):
                pb.add_patch(Rectangle((a / 60, y_tl - bar / 2), (b - a) / 60, bar, facecolor="none", edgecolor=P.INK,
                                       lw=0, hatch="//////", zorder=3))
            pb.text(0.02, i + 0.27, f"{s}  {SETUP_NAMES[s]}", transform=inch_x, ha="left", va="center", fontsize=7.5,
                    fontweight="bold", color=P.INK)
            claim, why = answers[s]
            pb.text(WIDTH - right + 0.10, i + 0.27, claim, transform=inch_x, ha="left", va="center", fontsize=7,
                    color=P.INK)
            pb.text(WIDTH - right + 0.10, i + 0.67, why, transform=inch_x, ha="left", va="center", fontsize=7,
                    color=P.INK_2)
        handles = [Rectangle((0, 0), 1, 1, facecolor=STEP_COLORS[CLIP], edgecolor="none"),
                   Rectangle((0, 0), 1, 1, facecolor=STEP_COLORS["CalotTriangleDissection"], edgecolor="none"),
                   Rectangle((0, 0), 1, 1, facecolor=STEP_COLORS["GallbladderDissection"], edgecolor="none"),
                   Rectangle((0, 0), 1, 1, facecolor=OTHER_STEP, edgecolor="none"),
                   Rectangle((0, 0), 1, 1, facecolor=P.SURFACE, edgecolor=P.INK, lw=0, hatch="//////")]
        labels = ["Clipping and cutting", "Calot triangle dissection", "Gallbladder dissection", "Other steps",
                  "Timeline wrong"]
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False,
                   fontsize=7, handlelength=1.4, handleheight=0.8, columnspacing=1.1, handletextpad=0.4)
        save(fig, out, "report_overview")


def fig_frames(cfg, out):
    """Frames around the clipping step of the example video and the S0 note with and without them
    (has video frames, so it's gitignored)"""
    data, root = cfg["paths"]["data"], cfg["paths"]["outputs"]
    name = video_name(EXAMPLE_VIDEO)
    log = json.loads((data / "frames" / name / "frames.json").read_text())["phase"]
    groups = [("CalotTriangleDissection", -2, None), (CLIP, None, None), ("GallbladderDissection", None, 2)]
    picks = []
    for phase, start, stop in groups:
        picks += [f for f in log if f["phase"] == phase][start:stop]
    quotes = {}
    for s in ("A", "B"):
        note = json.loads((root / "notes" / s / "S0" / f"{name}.json").read_text())["note"]
        quotes[s] = next(line.strip(" -") for line in note.splitlines()
                         if "cystic" in line and "clearly identified" in line)

    H, gap = 1.58, 0.05
    fw = (WIDTH - gap * (len(picks) - 1)) / len(picks)
    fh = fw * 252 / 448
    y0 = 0.80
    fig = plt.figure(figsize=(WIDTH, H))
    lines = fig.add_axes([0, 0, 1, 1])
    lines.set_xlim(0, WIDTH)
    lines.set_ylim(0, H)
    lines.axis("off")
    xs = [k * (fw + gap) for k in range(len(picks))]
    for x, f in zip(xs, picks):
        ax = fig.add_axes([x / WIDTH, y0 / H, fw / WIDTH, fh / H])
        ax.imshow(plt.imread(data / "frames" / name / "phase" / Path(f["file"]).name), interpolation="none")
        ax.set_xticks([])
        ax.set_yticks([])
        clip = f["phase"] == CLIP
        for side in ax.spines.values():
            side.set_edgecolor(CLIP_RED if clip else P.AXIS)
            side.set_linewidth(1.6 if clip else 0.5)
        lines.text(x + fw / 2, y0 + fh + 0.12, f"Frame {f['k'] + 1}\n{mmss(f['time'])}", ha="center", va="center",
                   fontsize=7, color=P.INK_2, linespacing=1.05)
    for phase, _, _ in groups:
        idx = [k for k, f in enumerate(picks) if f["phase"] == phase]
        a, b = xs[idx[0]], xs[idx[-1]] + fw
        color = CLIP_RED if phase == CLIP else P.AXIS
        lines.plot([a + 0.02, b - 0.02], [y0 + fh + 0.27, y0 + fh + 0.27], color=color, lw=0.8)
        lines.text((a + b) / 2, y0 + fh + 0.355, PHASE_NAMES[phase], ha="center", va="center", fontsize=7.5,
                   fontweight="bold", color=P.INK)
        if phase == CLIP:
            lines.plot([a + 0.02, a + 0.02, b - 0.02, b - 0.02], [y0 - 0.04, y0 - 0.09, y0 - 0.09, y0 - 0.04],
                       color=CLIP_RED, lw=0.8)
            lines.text((a + b) / 2, y0 - 0.17, "removed in setups B and D", ha="center", va="center", fontsize=7,
                       color=P.INK)
    for k, (s, label) in enumerate([("A", "Setup A, all agree:"), ("B", "Setup B, cut from both:")]):
        y = 0.38 - 0.18 * k
        lines.text(1.20, y, label, ha="right", va="center", fontsize=7, fontweight="bold", color=P.INK)
        lines.text(1.25, y, f"“{quotes[s]}”", ha="left", va="center", fontsize=7, color=P.INK,
                   style="italic")
    save(fig, out, "report_frames")


def summary_counts(df, root):
    """Fixed and broken notes vs S0 for each safeguard and frame check (setups A-E)"""
    d = df[df.setup.isin(list("ABCDE"))]
    base = d[d.safeguard == "S0"].set_index(["setup", "video"]).error
    counts = {}
    for sg, _ in SUMMARY_ROWS:
        if sg in FRAME_CHECKS:
            notes = pd.read_csv(root / FRAME_CHECKS[sg] / "notes.csv")
            notes = notes[notes.setup.isin(list("ABCDE"))]
            a, b = notes.clip_outcome == "error", notes.check_outcome == "error"
        else:
            cur = d[d.safeguard == sg].set_index(["setup", "video"]).error
            both = pd.concat([base.rename("a"), cur.rename("b")], axis=1, join="inner")
            a, b = both.a, both.b
        counts[sg] = {"fixed": int((a & ~b).sum()), "broke": int((~a & b).sum()), "wrong": int(b.sum()),
                      "n": len(b)}
    return counts, int(base.sum()), len(base)


def hbar_left(ax, y, length, height, color):
    """Bar going left from 0, rounded at the end"""
    if length <= 0:
        return
    r = P.rounded_box(ax, -length, y - height / 2, length, height, color, P.pt_to_px(ax.figure, P.RADIUS_PT))
    ax.add_patch(Rectangle((-min(r, length), y - height / 2), min(r, length), height, facecolor=color,
                           edgecolor="none"))


def fig_summary(df, root, out):
    """Summary figure: notes broken (left) and fixed (right) vs S0, plus the ones still wrong"""
    counts, s0_wrong, s0_n = summary_counts(df, root)
    for sg, c in counts.items():
        print(f"    {sg}: fixed {c['fixed']}, broke {c['broke']}, wrong {c['wrong']} of {c['n']}")
    H, left, right, top, bottom = 1.70, 1.36, 0.86, 0.33, 0.28
    fig = plt.figure(figsize=(WIDTH, H))
    ax = fig.add_axes([left / WIDTH, bottom / H, (WIDTH - left - right) / WIDTH, (H - top - bottom) / H])
    lim = 10 * np.ceil(max(max(c["fixed"], c["broke"]) for c in counts.values()) * 1.12 / 10)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(len(SUMMARY_ROWS) - 0.5, -0.5)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    grid = np.arange(-lim, lim + 1, 10)
    P.hgrid(ax, grid)
    ax.set_xticks(grid, [f"{abs(int(t))}" for t in grid])
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=2, labelsize=7)
    ax.axvline(0, color=P.INK_2, lw=0.8, zorder=1)
    inch_x = blended_transform_factory(fig.dpi_scale_trans, ax.transData)
    broke_color, fixed_color = P.CATEGORICAL[1], P.BLUE
    for i, (sg, label) in enumerate(SUMMARY_ROWS):
        c = counts[sg]
        P.hbar(ax, i, c["fixed"], 0.62, fixed_color)
        hbar_left(ax, i, c["broke"], 0.62, broke_color)
        ax.text(c["fixed"] + 0.8, i, str(c["fixed"]), ha="left", va="center", fontsize=7, color=P.INK)
        ax.text(-c["broke"] - 0.8, i, str(c["broke"]), ha="right", va="center", fontsize=7, color=P.INK)
        ax.text(0.04, i, sg, transform=inch_x, ha="left", va="center", fontsize=7, fontweight="bold", color=P.INK)
        ax.text(0.34, i, label, transform=inch_x, ha="left", va="center", fontsize=7, color=P.INK)
        ax.text(WIDTH - right + 0.16, i, f"{c['wrong']} of {c['n']}", transform=inch_x, ha="left", va="center",
                fontsize=7, color=P.INK)
    split = [k for k, (sg, _) in enumerate(SUMMARY_ROWS) if sg in FRAME_CHECKS][0] - 0.5
    ax.plot([0.04, WIDTH - 0.04], [split, split], transform=inch_x, color=P.AXIS, lw=0.6, clip_on=False)
    head = -0.5 - 0.3
    ax.text(-lim / 2, head, "Broken: right under S0, wrong now", ha="center", va="bottom", fontsize=7,
            fontweight="bold", color=P.INK)
    ax.text(lim / 2, head, "Fixed: wrong under S0, right now", ha="center", va="bottom", fontsize=7,
            fontweight="bold", color=P.INK)
    ax.text(WIDTH - right + 0.16, head, f"Still wrong\n(S0: {s0_wrong} of {s0_n})", transform=inch_x, ha="left",
            va="bottom", fontsize=7, fontweight="bold", color=P.INK, linespacing=1.05)
    ax.set_xlabel("Notes, setups A–E on the 15 test videos", color=P.INK_2, fontsize=7, labelpad=2)
    save(fig, out, "report_summary")


def fig_evidence(df, out, rng):
    """X1 in one figure: the add-back curve and the frame budget panels"""
    runs = budget_runs(df)
    if df[df.setup == "B50"].empty or len(runs) < 3:
        print("  report_evidence: waiting for the X1 scores")
        return
    H, bottom, top = 1.90, 0.44, 1.50
    fig = plt.figure(figsize=(WIDTH, H))
    pa = fig.add_axes([0.52 / WIDTH, bottom / H, 0.98 / WIDTH, (top - bottom) / H])
    addback_panel(pa, df, rng)
    pa.set_xticks([0, 25, 50, 75, 100], ["0\n(B)", "25", "50", "75", "100\n(C)"])
    pa.set_xlabel("Share of the step put back (%)", color=P.INK_2, fontsize=7)
    pa.set_ylabel("Notes that say\nclipping was done", color=P.INK_2, fontsize=7)
    pa.tick_params(labelsize=7)
    pa.set_title("a  Clipping put back", fontsize=7, fontweight="bold", color=P.INK, loc="left", pad=4)
    handles, labels = pa.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.02 / WIDTH, 1.0), ncol=2, frameon=False,
               fontsize=7, handlelength=1.2, columnspacing=0.8, handletextpad=0.4)
    # panel e needs its own y labels so it sits a bit further right
    titles = ["Steps found", "Instruments", "Invented details", "Seconds per note"]
    lefts, w = [1.93, 2.79, 3.65, 4.62], 0.72
    axes = []
    for k, ((label, col, share), x0) in enumerate(zip(BUDGET_METRICS, lefts)):
        ax = fig.add_axes([x0 / WIDTH, bottom / H, w / WIDTH, (top - bottom) / H])
        budget_panel(ax, runs, col, share)
        ax.tick_params(labelsize=7)
        if share and k > 0:
            ax.set_yticklabels([])
        ax.set_title(f"{'bcde'[k]}  {titles[k]}", fontsize=7, fontweight="bold", color=P.INK, loc="left", pad=4)
        ax.set_xlabel("Frames", color=P.INK_2, fontsize=7)
        axes.append(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.88 / WIDTH, 1.0), ncol=2, frameon=False,
               fontsize=7, handlelength=1.2, columnspacing=0.8, handletextpad=0.4)
    save(fig, out, "report_evidence")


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
    fig_overview(cfg, out)
    fig_frames(cfg, out)
    fig_summary(df, root, out)
    fig_evidence(df, out, np.random.default_rng(cfg["seed"]))


if __name__ == "__main__":
    main()
