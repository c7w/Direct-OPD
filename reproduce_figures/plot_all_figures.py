#!/usr/bin/env python3
"""Reproduce paper figures from exported SwanLab CSV logs (and offline diagnostic CSVs)."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT_PREVIEW = HERE / "out"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_both(fig: plt.Figure, pdf_path: Path, preview_name: str, pad_inches: float = 0.025) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    OUT_PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(OUT_PREVIEW / preview_name, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    print(f"Saved {pdf_path.name:44s} & preview {preview_name}")


def load_xy(path: Path, xcol: str, ycol: str) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or xcol not in reader.fieldnames or ycol not in reader.fieldnames:
            raise KeyError(f"Missing column {xcol!r} or {ycol!r} in {path}")
        for row in reader:
            raw = row[ycol]
            if raw != "":
                xs.append(float(row[xcol]))
                ys.append(float(raw))
    return xs, ys


def moving_average(values: list[float], radius: int = 5) -> list[float]:
    out = []
    n = len(values)
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        out.append(sum(values[lo:hi]) / (hi - lo))
    return out


# =============================================================================
# Fig. 1: Intro Direct-OPD vs Endpoint OPD + Weak-to-Strong Bar Chart
# =============================================================================
def plot_fig1(results_dir: Path) -> None:
    BLUE_DARK = "#2F6FB5"
    RED = "#D56A63"
    RED_DARK = "#B94B45"
    GRAY_DARK = "#646B75"
    GRID = "#DDE2E8"
    TEACHER_REF = 28.5
    TEACHER_RL = 51.3

    def style_ax(ax, grid_axis="both"):
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.5, color=GRID, alpha=0.85)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["left", "bottom"]:
            ax.spines[s].set_linewidth(0.8)
            ax.spines[s].set_color("#222222")
        ax.tick_params(axis="both", labelsize=7.4, width=0.75, length=2.8, color="#222222")

    def rounded_bar(ax, center, val, width, bottom, color, edgecolor):
        ax.add_patch(
            FancyBboxPatch(
                (center - width / 2, bottom),
                width,
                val - bottom,
                boxstyle="round,pad=0,rounding_size=0.055",
                linewidth=0.7,
                edgecolor=edgecolor,
                facecolor=color,
                mutation_aspect=0.55,
            )
        )

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.45), dpi=270, gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel (a) - steps 0..280 (matching Fig. 1(a) in the paper)
    ax = axes[0]
    ds, dv = load_xy(DATA / "main_justrl_r1_7b_aime.csv", "step", "aime24_acc_mean32")
    os_, ov = load_xy(DATA / "fig1_endpoint_opd_r1_7b_aime24.csv", "step", "aime24_acc")
    dp = [(s, 100 * v) for s, v in zip(ds, dv) if s <= 280]
    op = [(s, 100 * v) for s, v in zip(os_, ov) if s <= 280]
    ds, dv = [p[0] for p in dp], [p[1] for p in dp]
    os_, ov = [p[0] for p in op], [p[1] for p in op]
    initial = dv[0]

    ax.axhline(initial, color=GRAY_DARK, linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
    ax.axhline(TEACHER_RL, color=RED, linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
    ax.plot(os_, ov, color=RED, linewidth=1.45, marker="o", markersize=2.7, markerfacecolor="white", markeredgewidth=1.0, zorder=3)
    ax.plot(ds, dv, color=BLUE_DARK, linewidth=1.65, marker="o", markersize=2.8, markeredgewidth=0, zorder=4)
    best_i = max(range(len(dv)), key=dv.__getitem__)
    ax.scatter([ds[best_i]], [dv[best_i]], s=33, color=BLUE_DARK, edgecolor="white", linewidth=0.7, zorder=5)
    ax.text(302, dv[-1], "Direct-OPD", color=BLUE_DARK, fontsize=7.2, va="center")
    ax.text(302, ov[-1], "OPD", color=RED_DARK, fontsize=7.2, va="center")
    lbox = dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.35)
    ax.text(-3.0, initial + 0.4, "Initial", color=GRAY_DARK, fontsize=6.8, va="bottom", ha="left", bbox=lbox)
    ax.text(-3.0, TEACHER_RL + 0.4, "Teacher", color=RED_DARK, fontsize=6.8, va="bottom", ha="left", bbox=lbox)
    ax.annotate(
        f"Teacher ref {TEACHER_REF:.1f}",
        xy=(-1.5, 49.58), xytext=(-1.5, 50.48),
        ha="left", va="bottom", fontsize=6.3, color=GRAY_DARK,
        arrowprops=dict(arrowstyle="-|>", color=GRAY_DARK, linewidth=0.5, shrinkA=1.2, shrinkB=1.2),
        bbox=lbox,
    )
    ax.set_title("(a) Direct-OPD vs. OPD", fontsize=8.4, fontweight="semibold", pad=4)
    ax.set_xlabel("Training step", fontsize=7.8)
    ax.set_ylabel("AIME 24 Accuracy", fontsize=7.8)
    ax.set_xlim(-5, 372)
    ax.set_ylim(49.5, 64.0)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_yticks([50, 54, 58, 62])
    style_ax(ax)

    # Panel (b) - computed directly from the exact raw CSVs!
    ax = axes[1]
    csvs_b = [
        ("Qwen3\n1.7B", DATA / "main_justrl_qwen3_1p7b_aime.csv"),
        ("Qwen3\n4B", DATA / "main_justrl_qwen3_4b_aime.csv"),
        ("R1-Distill\n7B", DATA / "main_justrl_r1_7b_aime.csv"),
    ]
    labels_b, init_b, best_b = [], [], []
    for lbl, p in csvs_b:
        _, vals = load_xy(p, "step", "aime24_acc_mean32")
        labels_b.append(lbl)
        init_b.append(round(100 * vals[0], 1))
        best_b.append(round(100 * max(vals), 1))

    x = np.arange(len(labels_b))
    w, bottom = 0.30, 40
    for i in range(len(labels_b)):
        rounded_bar(ax, x[i] - w / 2, init_b[i], w, bottom, RED, RED_DARK)
        rounded_bar(ax, x[i] + w / 2, best_b[i], w, bottom, BLUE_DARK, BLUE_DARK)
        gain = best_b[i] - init_b[i]
        ax.text(x[i] + w / 2, best_b[i] + 0.9, f"+{gain:.1f}", ha="center", va="bottom", fontsize=7.3, color=BLUE_DARK, fontweight="semibold")

    ax.axhline(TEACHER_RL, color=RED, linestyle=(0, (4, 3)), linewidth=0.95)
    ax.text(-0.48, TEACHER_RL + 1.4, "Teacher", color=RED_DARK, fontsize=6.9, ha="left", va="bottom", bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.25))
    ax.annotate(
        f"Teacher ref {TEACHER_REF:.1f}",
        xy=(-0.47, 40.15), xytext=(-0.47, 43.0),
        ha="left", va="bottom", fontsize=6.5, color=GRAY_DARK,
        arrowprops=dict(arrowstyle="-|>", color=GRAY_DARK, linewidth=0.55, shrinkA=1.5, shrinkB=1.5),
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.2),
    )
    ax.set_title("(b) Weak-to-Strong Generalization", fontsize=8.4, fontweight="semibold", pad=4)
    ax.set_ylabel("AIME 24 ave@32", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(40, 82.5)
    ax.set_yticks([40, 50, 60, 70, 80])
    style_ax(ax, grid_axis="y")
    handles = [
        FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.12", facecolor=RED, edgecolor=RED_DARK),
        FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.12", facecolor=BLUE_DARK, edgecolor=BLUE_DARK),
    ]
    ax.legend(handles, ["Initial", "Direct-OPD"], loc="upper left", frameon=False, fontsize=7.0, handlelength=1.1, labelspacing=0.25)

    fig.tight_layout(pad=0.65, w_pad=1.0)
    save_both(fig, results_dir / "4.1/intro_opd_vs_direct_and_transfer.pdf", "fig1_intro.png")


# =============================================================================
# Fig. 2: JustRL Transfer Grid (left) + QuestA AIME24 Vertical (right)
# =============================================================================
def plot_fig2(results_dir: Path) -> None:
    REF_SCORES = {"aime24": {"JustRL-1.5B": 0.5125}, "aime25": {"JustRL-1.5B": 0.375}}
    RUNS_SPEC = [
        {
            "title": "R1-Distill-7B", "label": "JustRL-1.5B $\\rightarrow$ R1-Distill-7B",
            "path": DATA / "main_justrl_r1_7b_aime.csv", "color": "#512DA8",
            "ylim24": (0.555, 0.637), "yticks24": [0.56, 0.58, 0.60, 0.62],
            "ylim25": (0.398, 0.495), "yticks25": [0.40, 0.425, 0.45, 0.475],
        },
        {
            "title": "Qwen3-1.7B", "label": "JustRL-1.5B $\\rightarrow$ Qwen3-1.7B",
            "path": DATA / "main_justrl_qwen3_1p7b_aime.csv", "color": "#D86F8F",
            "ylim24": (0.485, 0.605), "yticks24": [0.50, 0.55, 0.60],
            "ylim25": (0.370, 0.455), "yticks25": [0.38, 0.40, 0.42, 0.44],
        },
        {
            "title": "Qwen3-4B", "label": "JustRL-1.5B $\\rightarrow$ Qwen3-4B",
            "path": DATA / "main_justrl_qwen3_4b_aime.csv", "color": "#C64A43",
            "ylim24": (0.720, 0.781), "yticks24": [0.72, 0.74, 0.76, 0.78],
            "ylim25": (0.650, 0.692), "yticks25": [0.650, 0.6625, 0.675, 0.6875],
        },
    ]

    def style_ax(ax, labelsize=7.5):
        ax.grid(True, which="major", linestyle="--", linewidth=0.42, color="#d9d9d9", alpha=0.75)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_linewidth(0.7); sp.set_color("black")
        ax.tick_params(axis="both", labelsize=labelsize, width=0.7, length=2.8)

    def mark_ref(ax, ref_val, map_y, label_offset=0.012):
        y = map_y(ref_val)
        ax.axhline(y, color="#111111", linestyle=":", linewidth=0.75, alpha=0.85)
        ax.text(297, y + label_offset, f"JustRL {ref_val:.3f}", ha="right", va="bottom", fontsize=5.8, color="#111111",
                bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.72})

    def draw_c(ax, steps, vals, color, ylim, yticks, label, ref_val, compressed=True):
        if not compressed:
            lo = min(min(vals), ref_val, ylim[0]) - 0.01
            hi = max(max(vals), ref_val, ylim[1]) + 0.005
            ax.plot(steps, vals, color=color, marker="o", markersize=2.4, markeredgewidth=0, linewidth=1.05, label=label)
            ax.axhline(vals[0], color="#595959", linestyle="--", linewidth=0.7, label="Initial Student" if label else None)
            ax.set_xlim(0, 300); ax.set_ylim(lo, hi); ax.set_xticks([0, 60, 120, 180, 240, 300])
            tv = sorted({*yticks, *([ref_val] if lo <= ref_val <= hi else [])})
            ax.set_yticks(tv); ax.set_yticklabels([f"{v:.3g}" for v in tv])
            mark_ref(ax, ref_val, lambda v: v, label_offset=0.004)
            style_ax(ax)
            return
        mmin, mmax = ylim
        lmin, cfrac = ref_val - 0.01, 0.18
        def map_y(v):
            return cfrac * (v - lmin) / (mmin - lmin) if v < mmin else cfrac + (1 - cfrac) * (v - mmin) / (mmax - mmin)
        ax.plot(steps, [map_y(v) for v in vals], color=color, marker="o", markersize=2.4, markeredgewidth=0, linewidth=1.05, label=label)
        ax.axhline(map_y(vals[0]), color="#595959", linestyle="--", linewidth=0.7, label="Initial Student" if label else None)
        ax.set_xlim(0, 300); ax.set_ylim(0, 1); ax.set_xticks([0, 60, 120, 180, 240, 300])
        tv = sorted(([ref_val] if ref_val < mmin else []) + yticks)
        ax.set_yticks([map_y(v) for v in tv]); ax.set_yticklabels([f"{v:.3g}" for v in tv])
        mark_ref(ax, ref_val, map_y)
        ax.axhline(cfrac, color="#b8b8b8", linewidth=0.65)
        kw = dict(transform=ax.transAxes, color="black", clip_on=False, linewidth=0.7)
        ax.plot((-0.018, 0.018), (cfrac - 0.012, cfrac + 0.012), **kw)
        ax.plot((0.982, 1.018), (cfrac - 0.012, cfrac + 0.012), **kw)
        ax.axhspan(0, cfrac, color="#f7f7f7", zorder=-2)
        style_ax(ax)

    fig, axes = plt.subplots(2, 3, figsize=(6.95, 3.9), dpi=240)
    lh, ll = [], []
    for col, run in enumerate(RUNS_SPEC):
        s24, a24 = load_xy(run["path"], "step", "aime24_acc_mean32")
        s25, a25 = load_xy(run["path"], "step", "aime25_acc_mean32")
        axes[0, col].set_title(run["title"], fontsize=9.5, fontweight="semibold", pad=5)
        draw_c(axes[0, col], s24, a24, run["color"], run["ylim24"], run["yticks24"], run["label"], REF_SCORES["aime24"]["JustRL-1.5B"], compressed=(col >= 2))
        draw_c(axes[1, col], s25, a25, run["color"], run["ylim25"], run["yticks25"], None, REF_SCORES["aime25"]["JustRL-1.5B"], compressed=(col != 1))
        h, l = axes[0, col].get_legend_handles_labels()
        lh.extend(h[:1]); ll.extend(l[:1])
    lh.append(axes[0, 0].get_legend_handles_labels()[0][1]); ll.append("Initial Student")
    axes[0, 0].set_ylabel("AIME 2024\nAccuracy (ave@32)", fontsize=8.5)
    axes[1, 0].set_ylabel("AIME 2025\nAccuracy (ave@32)", fontsize=8.5)
    for ax in axes[1, :]: ax.set_xlabel("Training Step", fontsize=8.5)
    for ax in axes[0, :]: ax.tick_params(labelbottom=False)
    fig.legend(lh, ll, loc="upper center", bbox_to_anchor=(0.5, 1.035), ncol=4, frameon=True, fontsize=7.4, handlelength=1.8, borderpad=0.32, columnspacing=0.95)
    fig.tight_layout(pad=0.55, rect=(0, 0, 1, 0.94), h_pad=0.65, w_pad=0.85)
    save_both(fig, results_dir / "4.1/justrl_transfer_grid.pdf", "fig2_left_justrl_grid.png")

    # Right panel: QuestA AIME24 vertical
    r1s, r1v = load_xy(DATA / "main_questa_r1_7b_aime.csv", "step", "aime24_acc_mean32")
    qs, qv = load_xy(DATA / "main_questa_qwen3_1p7b_aime.csv", "step", "aime24_acc_mean32")
    fig, axes = plt.subplots(2, 1, figsize=(2.32, 3.9), dpi=240, sharex=True)
    for ax, st, va, ti, yl, yt, col in [
        (axes[0], r1s, r1v, "QuestA $\\rightarrow$ R1-7B", (0.55, 0.62), [0.56, 0.58, 0.60, 0.62], "#D86F8F"),
        (axes[1], qs, qv, "QuestA $\\rightarrow$ Qwen3-1.7B", (0.485, 0.605), [0.50, 0.55, 0.60], "#B55CC9"),
    ]:
        ax.plot(st, va, color=col, marker="o", markersize=2.2, markeredgewidth=0, linewidth=1.0)
        ax.axhline(va[0], color="#595959", linestyle="--", linewidth=0.7)
        ax.set_title(ti, fontsize=8.2, fontweight="semibold", pad=4)
        ax.set_ylabel("AIME 2024\nAccuracy (ave@32)", fontsize=7.4)
        ax.set_xlim(0, 300); ax.set_xticks([0, 100, 200, 300])
        ax.set_ylim(*yl); ax.set_yticks(yt)
        style_ax(ax, labelsize=7.0)
    axes[1].set_xlabel("Training Step", fontsize=7.6)
    fig.tight_layout(pad=0.45, h_pad=0.8)
    save_both(fig, results_dir / "5.1/questa_transfer_aime24_vertical.pdf", "fig2_right_questa_vert.png")


# =============================================================================
# Fig. 3: Weak-to-strong beats RL (3 panels)
# =============================================================================
def plot_fig3(results_dir: Path) -> None:
    POINT_COLORS = {300: "#9BA3A6", 600: "#4F8E5A", 900: "#5578D9", 1200: "#D65AC5", 1500: "#D56A32"}
    MARKERS = {"T300": "o", "T600": "s", "T900": "^", "T1200": "D", "T1500": "o"}
    DIRECT_HOURS = 320.0
    SMALL_HOURS = 160.0
    DOPD_HOURS = 4.0
    QWEN4B_RL = 0.6350

    def style_ax(ax):
        ax.grid(True, which="major", linestyle="--", linewidth=0.45, color="#d9d9d9", alpha=0.75)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_linewidth(0.75); sp.set_color("black")
        ax.tick_params(axis="both", labelsize=8.2, width=0.75, length=3)

    d_steps, d_vals = load_xy(DATA / "fig3_direct_rl_r1_baseline.csv", "step", "r1_7b_aime25_acc_mean32")
    curves = defaultdict(list)
    with (DATA / "fig3_stepteacher_r1_7b_aime.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["aime25_acc_mean32"]:
                curves[row["teacher_checkpoint"]].append((float(row["step"]), float(row["aime25_acc_mean32"])))
    st_curves = {k: ([x for x, _ in sorted(v)], [y for _, y in sorted(v)]) for k, v in curves.items()}
    st_points = [(int(k[1:]), st_curves[k][1][-1]) for k in ["T300", "T600", "T900", "T1200", "T1500"]]
    qs, qv = load_xy(DATA / "fig3_nonthinking_qwen3_4b_aime.csv", "step", "aime25_acc_mean32")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), dpi=240)
    # Left
    ax = axes[0]
    ax.plot([s / 1500.0 * DIRECT_HOURS for s in d_steps], d_vals, color="#E8B28D", marker="o", markersize=2.0, markeredgewidth=0, linewidth=1.1, label="R1-7B direct RL")
    for st, val in st_points:
        hr = st / 1500.0 * SMALL_HOURS + DOPD_HOURS
        ax.scatter([hr], [val], color=POINT_COLORS[st], edgecolor="white", linewidth=0.45, s=30, zorder=4)
        ax.annotate(f"T{st}", (hr, val), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6.9, color="#7A3E22")
    ax.set_title("Wall-clock-matched AIME 2025", fontsize=9.8, fontweight="semibold", pad=5)
    ax.set_xlim(0, 330); ax.set_xticks([0, 80, 160, 240, 320])
    ax.set_ylim(0.375, 0.478); ax.set_yticks([0.38, 0.41, 0.44, 0.47])
    ax.set_xlabel("Wall-clock time (hours)", fontsize=8.8); ax.set_ylabel("AIME 2025 Accuracy (ave@32)", fontsize=8.8)
    style_ax(ax)

    # Middle
    ax = axes[1]
    for ckpt in ["T300", "T600", "T900", "T1200", "T1500"]:
        st, va = st_curves[ckpt]
        ax.plot(st, va, color=POINT_COLORS[int(ckpt[1:])], marker=MARKERS[ckpt], markersize=2.3, markeredgewidth=0, linewidth=1.05, alpha=0.95, label=ckpt)
    ax.set_title("Transfer to R1-Distill-7B", fontsize=9.8, fontweight="semibold", pad=5)
    ax.set_xlim(0, 300); ax.set_xticks([0, 60, 120, 180, 240, 300])
    ax.set_ylim(0.395, 0.475); ax.set_yticks([0.40, 0.425, 0.45, 0.475])
    ax.set_xlabel("Transfer Training Step", fontsize=8.8); ax.set_ylabel("AIME 2025 Accuracy (ave@32)", fontsize=8.8)
    style_ax(ax)

    # Right
    ax = axes[2]
    ax.plot(qs, qv, color="#D55E00", marker="o", markersize=2.8, linewidth=1.25, zorder=3)
    ax.axhline(QWEN4B_RL, color="#0072B2", linewidth=1.1, linestyle="--", zorder=2)
    ax.set_title("Qwen3 nonthinking: AIME 2025", fontsize=9.0, fontweight="semibold", pad=5)
    ax.set_xlim(0, 245); ax.set_xticks([0, 60, 120, 180, 240])
    ax.set_ylim(0.18, 0.70); ax.set_yticks([0.20, 0.35, 0.50, 0.65])
    ax.set_xlabel("Training Step", fontsize=8.8); ax.set_ylabel("Accuracy", fontsize=8.8)
    style_ax(ax)
    ax.text(108, 0.415, "1.7B RL (T100)\n$\\rightarrow$ Qwen3-4B", fontsize=6.2, color="#A64D00", ha="left", va="center")
    ax.text(8, QWEN4B_RL + 0.012, "Qwen3-4B RL", fontsize=6.2, color="#0072B2", ha="left", va="bottom")
    ax.text(226, QWEN4B_RL - 0.010, "0.635", ha="center", va="top", fontsize=7.0, color="#555555")

    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=6, frameon=True, fontsize=6.9, handlelength=1.55, borderpad=0.32, columnspacing=0.75)
    fig.tight_layout(pad=0.65, rect=(0, 0, 1, 0.94), w_pad=0.9)
    save_both(fig, results_dir / "4.2/weak_to_strong_figure3.pdf", "fig3_weak_to_strong.png")


# =============================================================================
# Fig. 4: Sequential composition (JustRL then QuestA on Qwen3-1.7B)
# =============================================================================
def plot_fig4(results_dir: Path) -> None:
    s1_24_x, s1_24 = load_xy(DATA / "main_justrl_qwen3_1p7b_aime.csv", "step", "aime24_acc_mean32")
    s1_25_x, s1_25 = load_xy(DATA / "main_justrl_qwen3_1p7b_aime.csv", "step", "aime25_acc_mean32")
    s2_24_loc, s2_24 = load_xy(DATA / "fig4_seq_stage2_questa_qwen3_1p7b_aime.csv", "step", "aime24_acc_mean32")
    s2_25_loc, s2_25 = load_xy(DATA / "fig4_seq_stage2_questa_qwen3_1p7b_aime.csv", "step", "aime25_acc_mean32")
    s2_24_x = [x + 300.0 for x in s2_24_loc]
    s2_25_x = [x + 300.0 for x in s2_25_loc]

    fig, ax = plt.subplots(figsize=(7.2, 2.65), dpi=240)
    orange, blue = "#D55E00", "#0072B2"
    ax.plot(s1_24_x, s1_24, color=orange, marker="o", markersize=3.2, linewidth=1.65)
    ax.plot(s1_25_x, s1_25, color=blue, marker="o", markersize=3.2, linewidth=1.65)
    ax.plot(s2_24_x, s2_24, color=orange, marker="o", markersize=3.2, linewidth=1.65, linestyle="--")
    ax.plot(s2_25_x, s2_25, color=blue, marker="o", markersize=3.2, linewidth=1.65, linestyle="--")
    ax.axvline(300, color="#666666", linestyle=":", linewidth=1.2, alpha=0.95)
    ax.annotate("Switch to QuestA", (300, 0.625), xytext=(10, 0), textcoords="offset points", fontsize=8.4, color="#555555", ha="left", va="center")
    ax.set_title("Qwen3-1.7B: JustRL then QuestA policy-shift transfer", fontsize=11.6, fontweight="semibold", pad=7)
    ax.set_xlim(0, 600); ax.set_xticks([0, 100, 200, 300, 400, 500, 600])
    ax.set_ylim(0.36, 0.65); ax.set_yticks([0.36, 0.42, 0.48, 0.54, 0.60])
    ax.set_xlabel("Global Training Step", fontsize=10.0); ax.set_ylabel("Accuracy (ave@32)", fontsize=10.0)
    ax.grid(True, which="major", linestyle="--", linewidth=0.45, color="#d9d9d9", alpha=0.75)
    ax.set_axisbelow(True)
    for sp in ax.spines.values(): sp.set_linewidth(0.75); sp.set_color("black")
    ax.tick_params(axis="both", labelsize=8.8, width=0.75, length=3)
    handles = [
        Line2D([0], [0], color=orange, marker="o", markersize=3.4, linewidth=1.65, label="AIME24: JustRL stage"),
        Line2D([0], [0], color=orange, marker="o", markersize=3.4, linewidth=1.65, linestyle="--", label="AIME24: QuestA stage"),
        Line2D([0], [0], color=blue, marker="o", markersize=3.4, linewidth=1.65, label="AIME25: JustRL stage"),
        Line2D([0], [0], color=blue, marker="o", markersize=3.4, linewidth=1.65, linestyle="--", label="AIME25: QuestA stage"),
    ]
    ax.legend(handles, [h.get_label() for h in handles], loc="lower right", ncol=2, frameon=True, fontsize=8.0, handlelength=2.6, borderpad=0.35, columnspacing=1.25)
    fig.tight_layout(pad=0.75)
    save_both(fig, results_dir / "4.5/justrl_then_questa_qwen3_1p7b_curves.pdf", "fig4_sequential.png", pad_inches=0.04)


# =============================================================================
# Fig. 5: Teacher-student top-k overlap (300 raw SwanLab steps, aligned main runs)
# =============================================================================
def plot_fig5(results_dir: Path) -> None:
    def draw_one(csv_path, title, r1_lbl, q_lbl, r1_col, q_col, out_rel, preview, ylim, yticks, annotate_fall=False):
        steps, r1_t, r1_r, q_t, q_r = [], [], [], [], []
        with csv_path.open(newline="") as f:
            for row in csv.DictReader(f):
                steps.append(float(row["step"]))
                r1_t.append(float(row["r1_7b_teacher_overlap"]))
                r1_r.append(float(row["r1_7b_ref_overlap"]))
                q_t.append(float(row["qwen3_1p7b_teacher_overlap"]))
                q_r.append(float(row["qwen3_1p7b_ref_overlap"]))

        fig, ax = plt.subplots(figsize=(6.95, 3.05), dpi=240)
        if ylim[1] >= 0.70:
            ax.axhspan(0.695, 0.755, color="#D9A12B", alpha=0.055, zorder=-3)
            ax.text(8, 0.746, "higher-overlap region", fontsize=7.0, color="#8a6a19", va="center")
        ax.axhspan(max(0.625, ylim[0]), min(0.652, ylim[1]), color="#8E979B", alpha=0.07, zorder=-3)
        if ylim[0] <= 0.648 <= ylim[1]:
            ax.text(8, 0.648, "low-overlap region", fontsize=7.0, color="#5f6669", va="center")

        for col, t_raw, r_raw in [(r1_col, r1_t, r1_r), (q_col, q_t, q_r)]:
            t_ma = moving_average(t_raw, radius=5)
            r_ma = moving_average(r_raw, radius=5)
            ax.plot(steps, t_raw, color=col, linewidth=0.5, alpha=0.18, zorder=1)
            ax.plot(steps, r_raw, color=col, linewidth=0.5, alpha=0.15, zorder=1)
            ax.plot(steps, t_ma, color=col, linestyle="-", linewidth=1.3, alpha=0.98, zorder=3)
            ax.plot(steps, r_ma, color=col, linestyle="--", linewidth=1.1, alpha=0.90, zorder=3)
            ax.plot([steps[-1]], [t_ma[-1]], color=col, marker="o", markersize=3.3, markeredgewidth=0, zorder=4)
            ax.plot([steps[-1]], [r_ma[-1]], color=col, marker="x", markersize=3.6, markeredgewidth=0.8, zorder=4)

        run_h = [Line2D([0], [0], color=r1_col, linewidth=1.3, label=r1_lbl), Line2D([0], [0], color=q_col, linewidth=1.3, label=q_lbl)]
        st_h = [Line2D([0], [0], color="#222222", linewidth=1.3, linestyle="-", label="post-RL teacher"),
                Line2D([0], [0], color="#222222", linewidth=1.1, linestyle="--", label="teacher reference")]
        leg1 = ax.legend(handles=run_h, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=True, fontsize=6.9, handlelength=2.0, borderpad=0.32, columnspacing=0.82)
        ax.add_artist(leg1)
        ax.legend(handles=st_h, loc="lower right", frameon=True, fontsize=6.9, handlelength=2.0, borderpad=0.32)

        if annotate_fall:
            ax.annotate("reference overlap falls", xy=(220, 0.646), xytext=(150, 0.610),
                        arrowprops={"arrowstyle": "->", "linewidth": 0.7, "color": "#5f6669"}, fontsize=7.0, color="#5f6669")
        ax.set_title(title, fontsize=9.8, fontweight="semibold", pad=6)
        ax.set_xlabel("Training Step", fontsize=8.5)
        ax.set_ylabel("Student top-$k$\noverlap ratio", fontsize=8.5)
        ax.grid(True, which="major", linestyle="--", linewidth=0.42, color="#d9d9d9", alpha=0.75)
        ax.set_axisbelow(True)
        for sp in ax.spines.values(): sp.set_linewidth(0.7); sp.set_color("black")
        ax.tick_params(axis="both", labelsize=7.5, width=0.7, length=2.8)
        ax.set_xlim(0, 300); ax.set_xticks([0, 60, 120, 180, 240, 300])
        ax.set_ylim(*ylim); ax.set_yticks(yticks)
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.16, top=0.82)
        save_both(fig, results_dir / out_rel, preview)

    draw_one(DATA / "fig5_justrl_overlap_raw.csv", "JustRL overlap dynamics",
             "JustRL $\\rightarrow$ R1-7B", "JustRL $\\rightarrow$ Qwen3-1.7B", "#D9A12B", "#77BFB2",
             "5.1/justrl_overlap_ratio_cross_pattern.pdf", "fig5_left_justrl_overlap.png",
             (0.59, 0.755), [0.60, 0.625, 0.65, 0.675, 0.70, 0.725, 0.75], annotate_fall=True)
    draw_one(DATA / "fig5_questa_overlap_raw.csv", "QuestA-Nemotron overlap dynamics",
             "QuestA-Nem. $\\rightarrow$ R1-7B", "QuestA-Nem. $\\rightarrow$ Qwen3-1.7B", "#C95E2E", "#8E979B",
             "5.1/questa_overlap_ratio_cross_pattern.pdf", "fig5_right_questa_overlap.png",
             (0.620, 0.655), [0.620, 0.630, 0.640, 0.650], annotate_fall=False)


# =============================================================================
# Fig. 6 & Fig. 10: Entropy diagnostics (300-step SwanLab logs from main runs)
# =============================================================================
def plot_fig6_and_fig10(results_dir: Path) -> None:
    def load_ent(fname):
        s, a, t, r, d = [], [], [], [], []
        with (DATA / fname).open(newline="") as f:
            for row in csv.DictReader(f):
                s.append(float(row["step"]))
                a.append(float(row["actor_entropy"]))
                t.append(float(row["teacher_entropy"]))
                r.append(float(row["teacher_ref_entropy"]))
                d.append(float(row["teacher_entropy_minus_ref"]))
        return s, a, t, r, d

    def draw_ent(ax, steps, vals, title, color, ylim, yticks):
        ax.plot(steps, vals, color=color, linewidth=0.9, alpha=0.98)
        ax.plot([steps[-1]], [vals[-1]], color=color, marker="o", markersize=2.8, markeredgewidth=0.0)
        ax.set_title(title, fontsize=7.8, fontweight="semibold", pad=4)
        ax.grid(True, which="major", linestyle="--", linewidth=0.42, color="#d9d9d9", alpha=0.75)
        ax.set_axisbelow(True)
        for sp in ax.spines.values(): sp.set_linewidth(0.7); sp.set_color("black")
        ax.tick_params(axis="both", labelsize=6.7, width=0.7, length=2.5)
        ax.set_xlim(0, 300); ax.set_xticks([0, 60, 120, 180, 240, 300])
        ax.set_ylim(*ylim); ax.set_yticks(yticks)

    # Fig. 6: JustRL -> Qwen3-1.7B (AdaptiveKL) & JustRL -> R1-Distill-7B (AdaptiveKL)
    s_q, aq, tq, rq, dq = load_ent("fig6_justrl_qwen3_1p7b_entropy_raw.csv")
    s_r, ar, tr, rr, dr = load_ent("fig6_justrl_r1_7b_entropy_raw.csv")
    fig, axes = plt.subplots(2, 4, figsize=(6.95, 3.45), dpi=240, sharex=True)
    draw_ent(axes[0, 0], s_q, aq, "Qwen3-1.7B", "#D36B35", (0.230, 0.455), [0.25, 0.30, 0.35, 0.40, 0.45])
    draw_ent(axes[0, 1], s_q, tq, "JustRL teacher", "#D36B35", (0.60, 0.75), [0.60, 0.65, 0.70, 0.75])
    draw_ent(axes[0, 2], s_q, rq, "JustRL teacher ref", "#C95E2E", (0.47, 0.72), [0.50, 0.60, 0.70])
    draw_ent(axes[0, 3], s_q, dq, "JustRL delta", "#B65F35", (0.00, 0.165), [0.00, 0.05, 0.10, 0.15])

    draw_ent(axes[1, 0], s_r, ar, "R1-Distill-7B", "#E3AA2E", (0.64, 0.91), [0.65, 0.75, 0.85])
    draw_ent(axes[1, 1], s_r, tr, "JustRL teacher", "#E3AA2E", (0.69, 0.84), [0.70, 0.75, 0.80])
    draw_ent(axes[1, 2], s_r, rr, "JustRL teacher ref", "#E3AA2E", (0.58, 0.81), [0.60, 0.675, 0.75])
    draw_ent(axes[1, 3], s_r, dr, "JustRL delta", "#E3AA2E", (0.01, 0.16), [0.02, 0.06, 0.10, 0.14])

    for ax in axes[0, :]: ax.tick_params(labelbottom=False)
    for ax in axes[1, :]: ax.set_xlabel("Training Step", fontsize=7.2)
    fig.suptitle("JustRL entropy diagnostics", fontsize=9.8, fontweight="semibold", y=1.01)
    fig.tight_layout(pad=0.45, h_pad=0.65, w_pad=0.55)
    save_both(fig, results_dir / "5.1/qwen3_1p7b_entropy_grid.pdf", "fig6_justrl_entropy.png")

    # Fig. 10: QuestA -> Qwen3-1.7B (KL=0.8, matching main Table 1b & Fig. 2)
    s_qa, aqa, tqa, rqa, dqa = load_ent("fig10_questa_qwen3_1p7b_entropy_raw.csv")
    fig, axes = plt.subplots(1, 4, figsize=(6.95, 1.9), dpi=240, sharex=True)
    draw_ent(axes[0], s_qa, aqa, "Qwen3-1.7B", "#B55CC9", (0.240, 0.320), [0.24, 0.27, 0.30])
    draw_ent(axes[1], s_qa, tqa, "QuestA teacher", "#B55CC9", (0.365, 0.460), [0.375, 0.400, 0.425, 0.450])
    draw_ent(axes[2], s_qa, rqa, "QuestA teacher ref", "#B55CC9", (0.390, 0.510), [0.40, 0.45, 0.50])
    draw_ent(axes[3], s_qa, dqa, "QuestA delta", "#B55CC9", (-0.055, -0.020), [-0.05, -0.035, -0.02])
    for ax in axes: ax.set_xlabel("Training Step", fontsize=7.2)
    fig.suptitle("QuestA entropy diagnostics", fontsize=9.8, fontweight="semibold", y=1.03)
    fig.tight_layout(pad=0.45, w_pad=0.55)
    save_both(fig, results_dir / "5.1/questa_qwen3_1p7b_entropy_appendix.pdf", "fig10_questa_entropy.png")


# =============================================================================
# Fig. 7: Response-length sweep (KL=1, 512 / 2k / 4k)
# =============================================================================
def plot_fig7(results_dir: Path) -> None:
    SERIES = [
        ("len512_aime_avg", "Length 512", "#C95E2E", "o"),
        ("len2k_aime_avg", "Length 2k", "#77BFB2", "s"),
        ("len4k_aime_avg", "Length 4k", "#2F7F74", "^"),
    ]
    def draw_p(ax, title, csv_path):
        for col, lbl, clr, mk in SERIES:
            st, va = load_xy(csv_path, "step", col)
            ax.plot(st, va, color=clr, marker=mk, markersize=2.5, markeredgewidth=0, linewidth=1.15, alpha=0.98, label=lbl)
        _, va0 = load_xy(csv_path, "step", "len2k_aime_avg")
        ax.axhline(va0[0], color="#595959", linestyle="--", linewidth=0.7, label="Initial")
        ax.set_title(title, fontsize=9.5, fontweight="semibold", pad=5)
        ax.set_xlabel("Training Step", fontsize=8.5)
        ax.set_ylabel("AIME 2024/2025\navg. accuracy (ave@32)", fontsize=8.5)
        ax.grid(True, which="major", linestyle="--", linewidth=0.42, color="#d9d9d9", alpha=0.75)
        ax.set_axisbelow(True)
        for sp in ax.spines.values(): sp.set_linewidth(0.7); sp.set_color("black")
        ax.tick_params(axis="both", labelsize=7.5, width=0.7, length=2.8)
        ax.set_xlim(0, 300); ax.set_xticks([0, 60, 120, 180, 240, 300])
        ax.set_ylim(0.425, 0.555); ax.set_yticks([0.43, 0.45, 0.47, 0.49, 0.51, 0.53, 0.55])

    fig, axes = plt.subplots(1, 2, figsize=(6.95, 2.75), dpi=240, sharex=True, sharey=True)
    draw_p(axes[0], "Qwen3-1.7B", DATA / "fig7_length_sweep_qwen3_1p7b.csv")
    draw_p(axes[1], "R1-Distill-7B", DATA / "fig7_length_sweep_r1_7b.csv")
    axes[1].set_ylabel("")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=4, frameon=True, fontsize=7.2, handlelength=1.8, borderpad=0.32, columnspacing=0.85)
    fig.tight_layout(pad=0.55, rect=(0, 0, 1, 0.90), w_pad=0.85)
    save_both(fig, results_dir / "5.3/justrl_length_sweep_grid.pdf", "fig7_length_sweep.png")


# =============================================================================
# Fig. 9: KL sweep (AIME avg + 300-step raw critic dense token reward)
# =============================================================================
def plot_fig9(results_dir: Path) -> None:
    ADAPTIVE = ("adaptive", "Adaptive KL", "black", "D")
    STUDENTS = [
        {
            "title": "R1-Distill-7B", "prefix": "fig9_kl_sweep_r1_7b",
            "runs": [("kl1", "KL 1", "#0072B2", "o"), ("kl1p5", "KL 1.5", "#E69F00", "s"), ("kl2", "KL 2", "#009E73", "^"), ADAPTIVE],
            "aime_ylim": (0.480, 0.566), "aime_yticks": [0.48, 0.51, 0.54, 0.56],
            "crit_ylim": (-0.26, 0.22), "crit_yticks": [-0.20, 0.0, 0.20],
        },
        {
            "title": "Qwen3-1.7B", "prefix": "fig9_kl_sweep_qwen3_1p7b",
            "runs": [("kl1", "KL 1", "#0072B2", "o"), ("kl1p5", "KL 1.5", "#E69F00", "s"), ("kl2", "KL 2", "#009E73", "^"), ADAPTIVE],
            "aime_ylim": (0.435, 0.545), "aime_yticks": [0.45, 0.475, 0.50, 0.525, 0.54],
            "crit_ylim": (-0.23, 0.14), "crit_yticks": [-0.20, -0.10, 0.0, 0.10],
        },
        {
            "title": "QuestA $\\rightarrow$ Qwen3-1.7B", "prefix": "fig9_kl_sweep_questa_qwen3_1p7b",
            "runs": [("kl0p8", "KL 0.8", "#CC79A7", "o"), ("kl1", "KL 1", "#0072B2", "s"), ("kl1p5", "KL 1.5", "#E69F00", "^"), ADAPTIVE],
            "aime_ylim": (0.395, 0.520), "aime_yticks": [0.40, 0.45, 0.50],
            "crit_ylim": (-0.082, 0.015), "crit_yticks": [-0.075, -0.050, -0.025, 0.0],
        },
    ]

    def style_ax(ax):
        ax.grid(True, which="major", linestyle="--", linewidth=0.45, color="#d9d9d9", alpha=0.75)
        ax.set_axisbelow(True)
        for sp in ax.spines.values(): sp.set_linewidth(0.75); sp.set_color("black")
        ax.tick_params(axis="both", labelsize=7.5, width=0.75, length=2.8)

    fig, axes = plt.subplots(2, 3, figsize=(6.95, 4.35), dpi=240)
    for col, stu in enumerate(STUDENTS):
        # Top: AIME avg (each run keeps its own recorded initial value!)
        ax = axes[0, col]
        p_aime = DATA / f"{stu['prefix']}_aime_avg.csv"
        for cname, lbl, clr, mk in stu["runs"]:
            st, va = load_xy(p_aime, "step", cname)
            ax.plot(st, va, color=clr, marker=mk, markersize=2.3, markeredgewidth=0, linewidth=1.05, zorder=3, label=lbl)
        ax.set_title(stu["title"], fontsize=9.5, fontweight="semibold", pad=5)
        ax.set_xlim(0, 300); ax.set_xticks([0, 60, 120, 180, 240, 300])
        ax.set_ylim(*stu["aime_ylim"]); ax.set_yticks(stu["aime_yticks"])
        ax.tick_params(labelbottom=False)
        if col == 0: ax.set_ylabel("AIME 2024/2025\navg. accuracy (ave@32)", fontsize=8.5)
        style_ax(ax)

        # Bottom: 300-step critic dense token reward (7-step centered MA + faint raw)
        ax = axes[1, col]
        p_crit = DATA / f"{stu['prefix']}_critic_raw.csv"
        for cname, lbl, clr, mk in stu["runs"]:
            st, va = load_xy(p_crit, "step", cname)
            va_ma = moving_average(va, radius=3)
            ax.plot(st, va, color=clr, linewidth=0.45, alpha=0.18, zorder=1)
            ax.plot(st, va_ma, color=clr, marker=mk, markevery=[-1], markersize=3.2, markeredgewidth=0, linewidth=1.1, alpha=0.97, zorder=3, label=lbl)
        ax.axhspan(0, stu["crit_ylim"][1], color="#D9A12B", alpha=0.06, zorder=-3)
        ax.axhspan(stu["crit_ylim"][0], 0, color="#8E979B", alpha=0.06, zorder=-3)
        ax.axhline(0, color="#9a9a9a", linestyle=":", linewidth=0.75, alpha=0.9)
        ax.set_xlim(0, 300); ax.set_xticks([0, 60, 120, 180, 240, 300])
        ax.set_ylim(*stu["crit_ylim"]); ax.set_yticks(stu["crit_yticks"])
        ax.set_xlabel("Training Step", fontsize=8.5)
        if col == 0: ax.set_ylabel("Dense token reward", fontsize=8.5)
        style_ax(ax)

    for col in range(3):
        axes[0, col].legend(loc="upper center", bbox_to_anchor=(0.5, 1.34), ncol=4, frameon=True,
                            fontsize=5.8, handlelength=1.4, borderpad=0.25, columnspacing=0.4)
    fig.tight_layout(pad=0.45, rect=(0, 0, 1, 0.95), h_pad=0.58, w_pad=0.55)
    save_both(fig, results_dir / "5.4/justrl_kl_sweep_score_critic_grid.pdf", "fig9_kl_sweep.png")


# =============================================================================
# Fig. 11: QuestA transfer on AIME 2025 (Appendix)
# =============================================================================
def plot_fig11(results_dir: Path) -> None:
    r1s, r1v = load_xy(DATA / "main_questa_r1_7b_aime.csv", "step", "aime25_acc_mean32")
    qs, qv = load_xy(DATA / "main_questa_qwen3_1p7b_aime.csv", "step", "aime25_acc_mean32")
    fig, axes = plt.subplots(1, 2, figsize=(6.95, 2.35), dpi=240, sharex=True)
    for ax, st, va, ti, lbl, clr, yl, yt in [
        (axes[0], r1s, r1v, "R1-Distill-7B", "QuestA $\\rightarrow$ R1-7B", "#D86F8F", (0.38, 0.45), [0.38, 0.40, 0.42, 0.44]),
        (axes[1], qs, qv, "Qwen3-1.7B", "QuestA $\\rightarrow$ Qwen3-1.7B", "#B55CC9", (0.37, 0.45), [0.38, 0.40, 0.42, 0.44]),
    ]:
        ax.plot(st, va, color=clr, marker="o", markersize=2.4, markeredgewidth=0, linewidth=1.05, label=lbl)
        ax.axhline(va[0], color="#595959", linestyle="--", linewidth=0.7, label="Initial Student")
        ax.set_title(ti, fontsize=9.5, fontweight="semibold", pad=5)
        ax.set_xlabel("Training Step", fontsize=8.5)
        ax.set_ylabel("AIME 2025\nAccuracy (ave@32)", fontsize=8.2)
        ax.set_xlim(0, 300); ax.set_xticks([0, 60, 120, 180, 240, 300])
        ax.set_ylim(*yl); ax.set_yticks(yt)
        ax.grid(True, which="major", linestyle="--", linewidth=0.42, color="#d9d9d9", alpha=0.75)
        ax.set_axisbelow(True)
        for sp in ax.spines.values(): sp.set_linewidth(0.7); sp.set_color("black")
        ax.tick_params(axis="both", labelsize=7.5, width=0.7, length=2.8)
    axes[1].set_ylabel("")
    hs, ls = [], []
    for ax in axes:
        ah, al = ax.get_legend_handles_labels()
        hs.extend(ah); ls.extend(al)
    by_l = dict(zip(ls, hs))
    fig.legend(by_l.values(), by_l.keys(), loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, fontsize=7.4, handlelength=1.8, borderpad=0.32, columnspacing=0.95)
    fig.suptitle("AIME 2025", fontsize=9.2, fontweight="semibold", y=1.10)
    fig.tight_layout(pad=0.55, rect=(0, 0, 1, 0.94), w_pad=0.85)
    save_both(fig, results_dir / "5.1/questa_transfer_aime25.pdf", "fig11_questa_aime25.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=HERE / "out_pdfs")
    args = parser.parse_args()
    configure_style()
    plot_fig1(args.results_dir)
    plot_fig2(args.results_dir)
    plot_fig3(args.results_dir)
    plot_fig4(args.results_dir)
    plot_fig5(args.results_dir)
    plot_fig6_and_fig10(args.results_dir)
    plot_fig7(args.results_dir)
    plot_fig9(args.results_dir)
    plot_fig11(args.results_dir)
    print(f"Saved paper figures to {args.results_dir}")


if __name__ == "__main__":
    main()
