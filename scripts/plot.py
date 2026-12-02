#!/usr/bin/env python3
"""
Draw the report's plots from the measurements in results/*.csv (made by scripts/bench.py).

    python3 scripts/plot.py                      # PNG files in results/plots/
    python3 scripts/plot.py --formats png,pdf    # also PDF, for the report

For each experiment that has been run:
    graphs_time_<phase>      time of one phase against n and against the number of edges, every graph
    leaf_time_<phase>        time of one phase against the leaf capacity, coPapersDBLP
    threads_time_<phase>     time of one phase against the number of threads p, coPapersDBLP
    <experiment>_time_all    every phase at once (small multiples), for slides
    <experiment>_errors      the four errors against the reference (graphs, leaf, threads)
    threads_speedup          speedup of every phase against p
    subsets_repulsion        Barnes-Hut against the direct sum on the first n nodes of k49_norm_10NN, and break-even n

Every point is the median of the repeated runs; the shaded band spans the fastest to the slowest run. The medians are
also written to results/summary_<experiment>.csv (the numbers behind every plot, in a table).

Needs numpy and matplotlib.
"""

import argparse
import csv
import math
import os
import re
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import ticker  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Colors: the three parallel builds take the first three categorical slots of a palette validated for color-vision
# deficiencies; the sequential build is the gray dashed reference. Every build also has its own marker, so identity
# never rests on color alone.
TEXT, TEXT_2, GRID, SPINE = "#191919", "#666666", "#e6e6e6", "#bdbdbd"
BUILDS = ["seq", "omp", "pthreads", "cilk"]
STYLE = {
    "seq": dict(label="sequential", color="#666666", linestyle=(0, (4, 2)), marker="o", markerfacecolor="white"),
    "omp": dict(label="OpenMP", color="#257de0", linestyle="-", marker="s"),
    "pthreads": dict(label="Pthreads", color="#f47230", linestyle="-", marker="^"),
    "cilk": dict(label="OpenCilk", color="#00b894", linestyle="-", marker="D"),
}
PHASES = [
    ("P", "time_P", "P (affinities)"),
    ("Fattr", "time_Fattr", "Attraction $F^{attr}$"),
    ("quadtree", "time_quadtree", "Quadtree construction"),
    ("centersofmass", "time_centersofmass", "Centers of mass"),
    ("walk", "time_walk", "Barnes-Hut walk"),
    ("barneshut", "time_barneshut", "Repulsion total (tree + centers + walk)"),
    ("gradient", "time_gradient", "Gradient assembly"),
    ("total", "time_total", "Whole gradient (all phases)"),
]
ERRORS = [
    ("error_beta", r"$\beta$: max absolute error", 1e-4),
    ("error_Fattr", r"$F^{attr}$: max absolute error", 1e-4),
    ("error_Frep", r"$F^{rep}$: max error / max $|F^{rep}_{ref}|$", 1e-2),
    ("error_Z", r"$Z$: relative error", 1e-2),
]
SHORT = {"k49_norm_10NN": "k49", "com-Amazon": "Amazon", "coPapersDBLP": "DBLP"}
GRAPHS_IN_ORDER = list(SHORT)
NUMERIC = {"n", "nnz", "edges", "leaf_capacity", "theta", "threads_requested", "threads", "subset", "repetition",
           "tree_nodes"}

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlecolor": TEXT,
    "axes.labelcolor": TEXT_2,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.labelcolor": TEXT_2,
    "ytick.labelcolor": TEXT_2,
    "legend.frameon": False,
    "legend.labelcolor": TEXT,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "lines.linewidth": 1.8,
    "lines.markersize": 6,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
})


# ----- reading and summarizing -----

def load(path):
    """Rows of a results CSV, with numbers as floats (missing values: nan) and the derived whole-gradient time."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for raw in csv.DictReader(f):
            row = {}
            for key, value in raw.items():
                if key in NUMERIC or key.startswith(("time_", "error_")):
                    row[key] = float(value) if value not in ("", None) else math.nan
                else:
                    row[key] = value
            if "threads_requested" not in row or math.isnan(row["threads_requested"]):
                row["threads_requested"] = row["threads"]
            row["time_total"] = row["time_P"] + row["time_Fattr"] + row["time_barneshut"] + row["time_gradient"]
            rows.append(row)
    return rows


def summarize(rows, x_key, y_key):
    """{build: (x, median, min, max, runs)} as arrays sorted by x, ignoring missing values."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        y = row.get(y_key, math.nan)
        if not math.isnan(y):
            groups[row["build"]][row[x_key]].append(y)
    out = {}
    for build, by_x in groups.items():
        xs = sorted(by_x)
        values = [by_x[x] for x in xs]
        out[build] = (np.array(xs), np.array([np.median(v) for v in values]), np.array([min(v) for v in values]),
                      np.array([max(v) for v in values]), np.array([len(v) for v in values]))
    return out


def machine_note(results):
    """A short description of the machine, from results/machine.txt."""
    path = os.path.join(results, "machine.txt")
    if not os.path.exists(path):
        return ""
    text = open(path).read()
    model = re.search(r"Model name:\s*(.+)", text)
    cores = re.search(r"Cores available to the benchmark: (\d+)", text)
    parts = [model.group(1).strip() if model else None, f"{cores.group(1)} hardware threads" if cores else None]
    return ", ".join(p for p in parts if p)


def count_label(x):
    if x >= 1e6:
        return f"{x / 1e6:.3g}M"
    if x >= 1e3:
        return f"{x / 1e3:.3g}K"
    return f"{x:.0f}"


# ----- drawing -----

def sci_label(v, _=None):
    """10^-4, 2×10^-4, ... for error axes."""
    if v <= 0:
        return ""
    exponent = math.floor(math.log10(v) + 1e-9)
    mantissa = v / 10 ** exponent
    if abs(mantissa - 1) < 1e-6:
        return f"$10^{{{exponent}}}$"
    return f"${mantissa:.2g}\\times10^{{{exponent}}}$"


def log_y_ticks(ax, formatter):
    """Log y axis whose labelled ticks suit its range: decades over a wide range, 1-2-5 steps over a few decades, and
    finer steps within one, so that every panel has a few labels. Call it after drawing."""
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    decades = math.log10(hi / lo) if lo > 0 and hi > lo else 1
    numticks = 40
    if decades > 2.5:
        subs, numticks = (1.0,), 7  # at most about 7 labelled decades: every second or third one on a wide range
    elif decades > 0.8:
        subs = (1.0, 2.0, 5.0)
    else:
        subs = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=subs, numticks=numticks))
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_major_formatter(formatter)


def time_axis(ax):
    log_y_ticks(ax, ticker.EngFormatter(unit="s", places=None, sep=" "))


def set_x_ticks(ax, values, labels=None, log_base=10):
    ax.set_xscale("log", base=log_base)
    ax.xaxis.set_major_locator(ticker.FixedLocator(values))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.xaxis.set_major_formatter(ticker.FixedFormatter(labels if labels else [count_label(v) for v in values]))
    # Limits from every x of the experiment, not just the points drawn on this panel
    lo, hi = min(values), max(values)
    pad = max((hi / lo) ** 0.07, 1.12) if hi > lo else 1.6  # room for points spread sideways (draw's dodge)
    ax.set_xlim(lo / pad, hi * pad)


def draw(ax, data, builds, dodge=0.0, flat_seq_over=None):
    """One line per build: median with markers, and a faint band from the fastest to the slowest run. With dodge, the
    builds' points are spread a little sideways (log x), so curves that coincide stay visible. With flat_seq_over, the
    sequential build is a horizontal reference across those x values."""
    present = [b for b in builds if b in data]
    for i, build in enumerate(present):
        xs, med, lo, hi, _ = data[build]
        style = dict(STYLE[build])
        label = style.pop("label")
        if build == "seq" and flat_seq_over is not None and len(xs) == 1:
            xs = np.array(flat_seq_over, dtype=float)
            med, lo, hi = (np.full(len(xs), v[0]) for v in (med, lo, hi))
            style["marker"] = None
        if dodge and len(present) > 1:
            xs = xs * math.exp(dodge * (i - (len(present) - 1) / 2))
        ax.fill_between(xs, lo, hi, color=style["color"], alpha=0.12, linewidth=0)
        ax.plot(xs, med, label=label, zorder=3, **style)


def legend_above(fig, axes, builds, extra=()):
    handles, labels = [], []
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    order = [STYLE[b]["label"] for b in builds] + list(extra)
    pairs = sorted(zip(handles, labels), key=lambda hl: order.index(hl[1]) if hl[1] in order else 99)
    fig.legend([h for h, _ in pairs], [l for _, l in pairs], loc="upper right", ncol=len(pairs),
               bbox_to_anchor=(0.99, 0.995), handlelength=2.6, columnspacing=1.4)


def footer(fig, text):
    fig.text(0.01, 0.005, text, color=TEXT_2, fontsize=7.5, ha="left", va="bottom")


def save(fig, out, name, formats):
    os.makedirs(out, exist_ok=True)
    for fmt in formats:
        fig.savefig(os.path.join(out, f"{name}.{fmt}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(out, name) + "." + "/".join(formats))


def setup_note(rows, varied, machine):
    """'coPapersDBLP, p = 8, leaf capacity 16, theta 0.5 · median of 5 runs, band: fastest to slowest · machine'."""
    def single(key):
        values = {r[key] for r in rows if r["build"] != "seq" or key != "threads_requested"}
        return values.pop() if len(values) == 1 else None
    parts = []
    if varied != "graph":
        graphs = {r["graph"] for r in rows}
        parts.append(", ".join(sorted(graphs)))
    if varied != "threads":
        p = single("threads_requested")
        if p is not None:
            parts.append(f"p = {p:.0f} for the parallel builds")
    if varied != "leaf":
        m = single("leaf_capacity")
        if m is not None:
            parts.append(f"leaf capacity {m:.0f}")
    theta = single("theta")
    if theta is not None:
        parts.append(f"θ = {theta:g}")
    if varied == "graph":
        parts.append(", ".join(f"{SHORT[g]} = {g}" for g in GRAPHS_IN_ORDER if g in {r["graph"] for r in rows}))
    reps = int(max(r["repetition"] for r in rows))
    text = "; ".join(parts) + f". Median of {reps} runs; band: fastest to slowest run."
    return text + (f" Machine: {machine}." if machine else "")


# ----- one experiment's x axis -----

class Experiment:
    def __init__(self, name, rows):
        self.name, self.rows = name, rows
        self.builds = [b for b in BUILDS if any(r["build"] == b for r in rows)]
        if name == "graphs":
            self.x_key, self.varied = "n", "graph"
        elif name == "leaf":
            self.x_key, self.varied = "leaf_capacity", "leaf"
        elif name == "threads":
            self.x_key, self.varied = "threads_requested", "threads"
        else:
            self.x_key, self.varied = "n", "subset"
        self.xs = sorted({r[self.x_key] for r in rows})

    def x_axis(self, ax, key=None):
        key = key or self.x_key
        values = sorted({r[key] for r in self.rows})
        if self.name == "graphs":
            names = {r[key]: SHORT.get(r["graph"], r["graph"]) for r in self.rows}
            set_x_ticks(ax, values, [f"{names[v]}\n{count_label(v)}" for v in values])
            ax.set_xlabel("number of edges" if key == "edges" else "n (nodes)")
        elif self.name == "leaf":
            set_x_ticks(ax, values, [f"{v:.0f}" for v in values], log_base=2)
            ax.set_xlabel("leaf capacity m (largest number of points in a leaf)")
        elif self.name == "threads":
            set_x_ticks(ax, values, [f"{v:.0f}" for v in values], log_base=2)
            ax.set_xlabel("threads p")
        else:
            set_x_ticks(ax, values)
            ax.set_xlabel("n (first n nodes of k49_norm_10NN)")


# ----- the plots -----

def phase_plots(exp, out, formats, machine):
    note = setup_note(exp.rows, exp.varied, machine)
    flat = exp.xs if exp.name == "threads" else None
    for key, column, title in PHASES:
        if exp.name == "graphs":
            # Against n and against the edges: two panels sharing the time axis (never two y-scales on one plot)
            fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
            for ax, x_key in zip(axes, ["n", "edges"]):
                draw(ax, summarize(exp.rows, x_key, column), exp.builds)
                exp.x_axis(ax, x_key)
                time_axis(ax)
            axes[0].set_ylabel("time")
            axes[0].set_title(f"{title}: time across the graphs")
        else:
            fig, ax = plt.subplots(figsize=(6.6, 4.4))
            data = summarize(exp.rows, exp.x_key, column)
            draw(ax, data, exp.builds, flat_seq_over=flat)
            if exp.name == "threads" and "seq" in data:
                ideal = data["seq"][1][0] / np.array(exp.xs)
                ax.plot(exp.xs, ideal, color=TEXT_2, linestyle=":", linewidth=1.2, label="ideal: sequential / p",
                        zorder=2)
            exp.x_axis(ax)
            time_axis(ax)
            ax.set_ylabel("time")
            what = {"leaf": "against the leaf capacity", "threads": "against the number of threads",
                    "subsets": "against n"}[exp.name]
            ax.set_title(f"{title}: time {what}")
            axes = [ax]
        legend_above(fig, axes, exp.builds, extra=["ideal: sequential / p"])
        fig.tight_layout(rect=(0, 0.04, 1, 0.92))
        footer(fig, note)
        save(fig, out, f"{exp.name}_time_{key}", formats)


def overview(exp, out, formats, machine):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    flat = exp.xs if exp.name == "threads" else None
    for ax, (key, column, title) in zip(axes.ravel(), PHASES):
        draw(ax, summarize(exp.rows, exp.x_key, column), exp.builds, flat_seq_over=flat)
        exp.x_axis(ax)
        time_axis(ax)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(ax.get_xlabel(), fontsize=8)
    legend_above(fig, axes, exp.builds)
    fig.suptitle({"graphs": "Time of every phase across the graphs", "leaf": "Time of every phase against the leaf "
                  "capacity", "threads": "Time of every phase against the number of threads",
                  "subsets": "Time of every phase on the first n nodes of k49_norm_10NN"}[exp.name],
                 x=0.01, ha="left", fontweight="bold", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    footer(fig, setup_note(exp.rows, exp.varied, machine))
    save(fig, out, f"{exp.name}_time_all", formats)


def error_plots(exp, out, formats, machine):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (column, title, target) in zip(axes.ravel(), ERRORS):
        data = summarize(exp.rows, exp.x_key, column)
        zeros = any((d[1] == 0).any() for d in data.values())
        positive = {b: tuple(arr[d[1] > 0] for arr in d) for b, d in data.items()}
        positive = {b: d for b, d in positive.items() if len(d[0])}
        draw(ax, positive, exp.builds, dodge=0.03, flat_seq_over=exp.xs if exp.name == "threads" else None)
        exp.x_axis(ax)
        ax.set_yscale("log")
        drawn = [v for d in positive.values() for v in np.concatenate([d[2], d[3]])]
        lo, hi = min(drawn + [target]), max(drawn + [target])
        ax.set_ylim(lo / 4, hi * 4)
        log_y_ticks(ax, ticker.FuncFormatter(sci_label))
        ax.axhline(target, color=TEXT_2, linestyle=(0, (1, 2)), linewidth=1.1, zorder=2)
        ax.annotate(f"README target {target:g}", xy=(1, target), xycoords=("axes fraction", "data"), xytext=(0, 3),
                    textcoords="offset points", ha="right", va="bottom", color=TEXT_2, fontsize=7.5)
        if zeros and positive:
            ax.text(0.01, 0.02, "points at 0 (exact) are not drawn on the log scale", transform=ax.transAxes,
                    color=TEXT_2, fontsize=7.5)
        elif zeros:
            ax.text(0.5, 0.25, "exactly 0 in every run", transform=ax.transAxes, color=TEXT, fontsize=9,
                    ha="center")
        ax.set_title(title, fontsize=9)
    legend_above(fig, axes, exp.builds)
    fig.suptitle({"graphs": "Errors against the reference, across the graphs",
                  "leaf": "Errors against the reference, against the leaf capacity",
                  "threads": "Errors against the reference, against the number of threads"}[exp.name],
                 x=0.01, ha="left", fontweight="bold", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    footer(fig, setup_note(exp.rows, exp.varied, machine) + " Points of different builds are spread slightly "
           "sideways so that equal values stay visible.")
    save(fig, out, f"{exp.name}_errors", formats)


def speedup_plot(exp, out, formats, machine):
    builds = [b for b in exp.builds if b != "seq"]
    if "seq" not in exp.builds or not builds:
        return
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    ps = np.array(exp.xs)
    for ax, (key, column, title) in zip(axes.ravel(), PHASES):
        data = summarize(exp.rows, exp.x_key, column)
        if "seq" not in data:
            continue
        sequential = data["seq"][1][0]
        speedups = {}
        for b in builds:
            if b in data:
                xs, med, lo, hi, runs = data[b]
                # Speedup of the median, with the band from the slowest to the fastest run
                speedups[b] = (xs, sequential / med, sequential / hi, sequential / lo, runs)
        draw(ax, speedups, builds)
        ax.plot(ps, ps, color=TEXT_2, linestyle=":", linewidth=1.2, label="ideal: p", zorder=2)
        set_x_ticks(ax, list(ps), [f"{p:.0f}" for p in ps], log_base=2)
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlabel("threads p", fontsize=8)
        ax.set_title(title, fontsize=9)
    axes[0][0].set_ylabel("speedup over the sequential program")
    axes[1][0].set_ylabel("speedup over the sequential program")
    legend_above(fig, axes, builds, extra=["ideal: p"])
    fig.suptitle("Speedup of every phase against the number of threads", x=0.01, ha="left", fontweight="bold",
                 color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    footer(fig, setup_note(exp.rows, exp.varied, machine))
    save(fig, out, "threads_speedup", formats)


def break_even(xs, ratio):
    """The n where direct / Barnes-Hut crosses 1, by log-log interpolation; or a description if it does not."""
    for i in range(len(xs) - 1):
        r1, r2 = ratio[i], ratio[i + 1]
        if (r1 - 1) * (r2 - 1) <= 0 and r1 != r2:
            t = (0 - math.log(r1)) / (math.log(r2) - math.log(r1))
            return math.exp(math.log(xs[i]) + t * (math.log(xs[i + 1]) - math.log(xs[i])))
    return None


def subsets_plot(exp, out, formats, machine, results):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[1].sharey(axes[0])
    bh = summarize(exp.rows, "n", "time_barneshut")
    direct = summarize(exp.rows, "n", "time_direct")
    for ax, data, title in [(axes[0], bh, "Barnes-Hut (tree + centers + walk)"), (axes[1], direct, "Direct sum")]:
        draw(ax, data, exp.builds)
        exp.x_axis(ax)
        time_axis(ax)
        ax.set_title(f"{title}: time against n")
    axes[0].set_ylabel("time")
    time_axis(axes[0])

    ratios, lines = {}, []
    for b in exp.builds:
        if b in bh and b in direct:
            common = np.intersect1d(bh[b][0], direct[b][0])
            if not len(common):
                continue
            mb = np.array([bh[b][1][list(bh[b][0]).index(x)] for x in common])
            md = np.array([direct[b][1][list(direct[b][0]).index(x)] for x in common])
            ratios[b] = (common, md / mb, md / mb, md / mb, np.ones(len(common)))
            n_star = break_even(common, md / mb)
            if n_star is not None:
                text = f"n ≈ {n_star:,.0f}"
            elif (md / mb)[0] > 1:
                text = f"Barnes-Hut faster at every n measured (from {common[0]:,.0f})"
            else:
                text = f"direct sum faster at every n measured (up to {common[-1]:,.0f})"
            lines.append((STYLE[b]["label"], text, n_star))
    draw(axes[2], ratios, exp.builds)
    axes[2].axhline(1, color=TEXT_2, linewidth=1.1, linestyle=(0, (1, 2)), zorder=2)
    exp.x_axis(axes[2])
    log_y_ticks(axes[2], ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    axes[2].set_title("Direct sum time / Barnes-Hut time")
    axes[2].annotate("equal time", xy=(0, 1), xycoords=("axes fraction", "data"), xytext=(3, 3),
                     textcoords="offset points", color=TEXT_2, fontsize=7.5)
    if lines:
        axes[2].text(0.02, 0.97, "Break-even (direct faster below):\n" + "\n".join(f"{l}: {t}" for l, t, _ in lines),
                     transform=axes[2].transAxes, va="top", ha="left", color=TEXT, fontsize=7.5)
    legend_above(fig, axes, exp.builds)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    footer(fig, setup_note(exp.rows, exp.varied, machine))
    save(fig, out, "subsets_repulsion", formats)

    with open(os.path.join(results, "summary_subsets_breakeven.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["build", "break_even_n", "note"])
        for label, text, n_star in lines:
            writer.writerow([label, f"{n_star:.0f}" if n_star else "", text])
    for label, text, _ in lines:
        print(f"break-even, {label}: {text}")


def write_summary(exp, results):
    """The medians behind every plot of an experiment, one row per (build, x)."""
    columns = [c for _, c, _ in PHASES] + ["time_direct"] + [c for c, _, _ in ERRORS]
    path = os.path.join(results, f"summary_{exp.name}.csv")
    keys = sorted({(r["build"], r["graph"], r[exp.x_key]) for r in exp.rows},
                  key=lambda k: (BUILDS.index(k[0]), k[2]))
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["build", "graph", exp.x_key, "n", "edges", "runs"] + [f"median_{c}" for c in columns])
        for build, graph, x in keys:
            rows = [r for r in exp.rows if r["build"] == build and r["graph"] == graph and r[exp.x_key] == x]
            out = [build, graph, f"{x:g}", f"{rows[0]['n']:.0f}", f"{rows[0]['edges']:.0f}", len(rows)]
            for c in columns:
                values = [r[c] for r in rows if not math.isnan(r.get(c, math.nan))]
                out.append(f"{np.median(values):.6g}" if values else "")
            writer.writerow(out)
    print("wrote", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=os.path.join(REPO, "results"))
    parser.add_argument("--out", default=None, help="default: <results>/plots")
    parser.add_argument("--formats", default="png", help="comma-separated, e.g. png,pdf")
    args = parser.parse_args()
    out = args.out or os.path.join(args.results, "plots")
    formats = [f for f in args.formats.split(",") if f]
    machine = machine_note(args.results)

    found = False
    for name in ["graphs", "leaf", "threads", "subsets"]:
        rows = load(os.path.join(args.results, f"{name}.csv"))
        if not rows:
            print(f"no results/{name}.csv yet: skipping its plots")
            continue
        found = True
        exp = Experiment(name, rows)
        write_summary(exp, args.results)
        overview(exp, out, formats, machine)
        if name == "subsets":
            subsets_plot(exp, out, formats, machine, args.results)
            continue
        phase_plots(exp, out, formats, machine)
        error_plots(exp, out, formats, machine)
        if name == "threads":
            speedup_plot(exp, out, formats, machine)
    if not found:
        print("nothing to plot: run scripts/bench.py first")


if __name__ == "__main__":
    main()
