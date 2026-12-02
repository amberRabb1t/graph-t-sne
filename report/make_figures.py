#!/usr/bin/env python3
"""
Make the report's figures and tables from the measurements in results/saved/proper/ (raw runs, made by
scripts/bench.py), so that every plot, table and number in the report can be traced back to the data.

    python3 report/make_figures.py          # writes report/figures/*.pdf and report/tables/*.tex
    cd report && latexmk -pdf report.tex    # then build the report

Figures are drawn at the size they are printed (fonts match the text). Medians of the repeated runs throughout.
Needs numpy and matplotlib; reuses the reading and summarizing code of scripts/plot.py.
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import plot  # noqa: E402  (load, summarize, styles)
from plot import plt, ticker, STYLE, BUILDS, SHORT  # noqa: E402

DATA = os.path.join(REPO, "results", "saved", "proper")
FIGURES = os.path.join(HERE, "figures")
TABLES = os.path.join(HERE, "tables")
GRAPHS = ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]
PARALLEL = ["omp", "pthreads", "cilk"]
NAME = {"seq": "sequential", "omp": "OpenMP", "pthreads": "Pthreads", "cilk": "OpenCilk"}
PHASES = [  # (column, label in the report)
    ("time_P", "$P$"),
    ("time_Fattr", "Attraction"),
    ("time_quadtree", "Quadtree"),
    ("time_centersofmass", "Centers of mass"),
    ("time_walk", "Walk"),
    ("time_gradient", "Gradient assembly"),
    ("time_total", "Whole gradient"),
]

plt.rcParams.update({
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7.5,
    "lines.linewidth": 1.3,
    "lines.markersize": 3.8,
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],  # the report's font, if installed
    "mathtext.fontset": "cm",
    "pdf.fonttype": 42,
})
WIDTH = 6.9  # inches: the text width of the report


def median_of(rows, build, column, **match):
    values = [r[column] for r in rows if r["build"] == build and all(r[k] == v for k, v in match.items())
              and not math.isnan(r[column])]
    return float(np.median(values)) if values else math.nan


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", os.path.join("report", "figures", name + ".pdf"))


def legend(fig, extra_handles=(), ncol=None, y=1.0):
    handles, labels = [], []
    for ax in fig.axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol or len(labels),
               handlelength=2.4, columnspacing=1.2, frameon=False)


def x_graph_axis(ax, rows, key):
    values = sorted({r[key] for r in rows})
    names = {r[key]: SHORT[r["graph"]] for r in rows}
    plot.set_x_ticks(ax, values)
    ax.set_xticks(values, labels=[f"{names[v]}\n{plot.count_label(v)}" for v in values])
    # Close values on a log axis: align their labels away from each other (com-Amazon and coPapersDBLP in n;
    # k49_norm_10NN and com-Amazon in edges)
    for value, label in zip(values, ax.get_xticklabels()):
        if key == "n" and names[value] == "Amazon":
            label.set_horizontalalignment("right")
        elif key == "n" and names[value] == "DBLP":
            label.set_horizontalalignment("left")
        elif key == "edges" and names[value] == "Amazon":
            label.set_horizontalalignment("left")
    ax.set_xlabel("edges" if key == "edges" else "$n$", labelpad=1)


# ----- Figure 1: every phase across the graphs -----

def figure_graphs(rows):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.05))
    # Each phase against the size its cost follows: P and the attraction against the edges, the rest against n
    panels = [("time_P", "edges"), ("time_Fattr", "edges"), ("time_quadtree", "n"), ("time_centersofmass", "n"),
              ("time_walk", "n"), ("time_total", "n")]
    labels = dict(PHASES, time_P="P (probabilities)")
    for ax, (column, key) in zip(axes.ravel(), panels):
        plot.draw(ax, plot.summarize(rows, key, column), BUILDS)
        x_graph_axis(ax, rows, key)
        plot.time_axis(ax)
        ax.set_title(labels[column], pad=3)
    for ax in axes[:, 0]:
        ax.set_ylabel("time")
    legend(fig, ncol=4)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save(fig, "graphs")


# ----- Figure 2: every phase against the number of threads -----

def figure_threads(rows, hardware_threads):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.2))
    ps = sorted({r["threads_requested"] for r in rows})
    titles = [("time_P", "P (probabilities)")] + [p for p in PHASES if p[0] not in ("time_P", "time_gradient")]
    for ax, (column, title) in zip(axes.ravel(), titles):
        data = plot.summarize(rows, "threads_requested", column)
        plot.draw(ax, data, BUILDS, flat_seq_over=ps)
        sequential = data["seq"][1][0]
        ax.plot(ps, sequential / np.array(ps), color=plot.TEXT_2, linestyle=":", linewidth=1.0,
                label="ideal: sequential / $p$", zorder=2)
        ax.axvspan(hardware_threads * 1.0001, max(ps) * 1.5, color="#f2f2f2", zorder=0, linewidth=0)
        plot.set_x_ticks(ax, ps, [f"{p:.0f}" for p in ps], log_base=2)
        plot.time_axis(ax)
        ax.set_xlabel("threads $p$", labelpad=1)
        ax.set_title(title, pad=3)
    axes[0][0].set_ylabel("time")
    axes[1][0].set_ylabel("time")
    legend(fig, ncol=5)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    save(fig, "threads")


# ----- Figure 3: leaf capacity; Barnes-Hut against the direct sum -----

def figure_leaf_direct(leaf, subsets, breakeven):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.0))

    ax = axes[0]
    plot.draw(ax, plot.summarize(leaf, "leaf_capacity", "time_barneshut"), BUILDS)
    ms = sorted({r["leaf_capacity"] for r in leaf})
    plot.set_x_ticks(ax, ms, [f"{m:.0f}" if i % 2 == 0 else "" for i, m in enumerate(ms)], log_base=2)
    plot.time_axis(ax)
    ax.axvline(16, color=plot.TEXT_2, linestyle=(0, (1, 2)), linewidth=0.9, zorder=1)
    ax.set_xlabel("leaf capacity $m$", labelpad=1)
    ax.set_ylabel("time")
    ax.set_title("(a) Barnes–Hut vs. leaf capacity", pad=3)

    ax = axes[1]
    for build in ["seq", "pthreads"]:
        style = dict(STYLE[build])
        style.pop("label")
        for column, linestyle, what in [("time_barneshut", "-", "Barnes–Hut"), ("time_direct", (0, (3, 1.5)), "direct")]:
            xs, med, lo, hi, _ = plot.summarize([r for r in subsets if r["build"] == build], "n", column)[build]
            s = dict(style, linestyle=linestyle)
            if column == "time_direct":
                s["markerfacecolor"] = "white"
            ax.plot(xs, med, label=f"{NAME[build]}, {what}", **s)
    plot.set_x_ticks(ax, sorted({r["n"] for r in subsets})[::2])
    ax.set_xlim(min(r["n"] for r in subsets) / 1.2, max(r["n"] for r in subsets) * 1.2)
    plot.time_axis(ax)
    ax.set_xlabel("$n$ (first $n$ nodes of k49)", labelpad=1)
    ax.set_title("(b) Barnes–Hut and direct sum", pad=3)

    ax = axes[2]
    ratios = {}
    for build in BUILDS:
        bh = plot.summarize([r for r in subsets if r["build"] == build], "n", "time_barneshut")[build]
        direct = plot.summarize([r for r in subsets if r["build"] == build], "n", "time_direct")[build]
        r = direct[1] / bh[1]
        ratios[build] = (bh[0], r, r, r, bh[4])
    plot.draw(ax, ratios, BUILDS)
    ax.axhline(1, color=plot.TEXT_2, linestyle=(0, (1, 2)), linewidth=0.9, zorder=1)
    plot.set_x_ticks(ax, sorted({r["n"] for r in subsets})[::2])
    ax.set_xlim(min(r["n"] for r in subsets) / 1.2, max(r["n"] for r in subsets) * 1.2)
    plot.log_y_ticks(ax, ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("$n$", labelpad=1)
    ax.set_title("(c) direct / Barnes–Hut", pad=3)
    ax.get_legend_handles_labels()
    for build, n_star in breakeven.items():
        if n_star:
            ax.plot([n_star], [1], marker="|", markersize=7, color=STYLE[build]["color"], zorder=4)
    handles = [plt.Line2D([], [], **{k: v for k, v in STYLE[b].items() if k != "label"}) for b in BUILDS]
    fig.legend(handles, [NAME[b] for b in BUILDS], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
               frameon=False, handlelength=2.4)
    fig.tight_layout(w_pad=0.8)
    save(fig, "leaf_direct")


# ----- Tables and numbers -----

def tex(name):
    return name.replace("_", r"\_")


def fmt_ms(seconds):
    ms = seconds * 1e3
    if ms >= 100:
        return f"{ms:.0f}"
    if ms >= 10:
        return f"{ms:.1f}"
    if ms >= 1:
        return f"{ms:.2f}"
    return f"{ms:.3f}"


def table_times(rows):
    """Sequential time and the speedup of each parallel build at p = 16, for every phase and graph."""
    lines = [r"\begin{tabular}{l" + "r@{\\hspace{6pt}}rrr" * 3 + "}", r"\toprule"]
    lines.append(" & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{\texttt{{{tex(g)}}}}}" for g in GRAPHS) + r" \\")
    lines.append(" ".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(3)))
    lines.append("Phase & " + " & ".join(["seq.\\ (ms)", "OMP", "Pth.", "Cilk"] * 3) + r" \\")
    lines.append(r"\midrule")
    for column, label in PHASES:
        cells = []
        for g in GRAPHS:
            seq = median_of(rows, "seq", column, graph=g)
            cells.append(fmt_ms(seq))
            for b in PARALLEL:
                cells.append(f"{seq / median_of(rows, b, column, graph=g):.1f}")
        rule = r"\midrule" + "\n" if column == "time_total" else ""
        lines.append(rule + f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_errors(rows):
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Graph & $n$ & edges & $\beta$ & $F^{\mathrm{attr}}$ & $F^{\mathrm{rep}}$ & $Z$ \\", r"\midrule"]

    def sci(v):
        if v == 0:
            return "0"
        e = math.floor(math.log10(v))
        m = v / 10 ** e
        return rf"${m:.1f}\cdot 10^{{{e}}}$"

    for g in GRAPHS:
        r = [x for x in rows if x["graph"] == g and x["build"] == "seq"][0]
        errors = []
        for column in ["error_beta", "error_Fattr", "error_Frep", "error_Z"]:
            values = {x[column] for x in rows if x["graph"] == g}  # every build, every run
            errors.append(sci(max(values)))
        lines.append(rf"\texttt{{{tex(g)}}} & {r['n']:,.0f} & {r['edges']:,.0f} & " + " & ".join(errors) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def predictions(rows):
    """coPapersDBLP's phase times predicted the simple way: com-Amazon's time (the other unweighted graph) scaled by
    the size each phase's cost follows. Returns {build: [(label, rule, ratio, predicted, measured)]}."""
    K, A, D = GRAPHS
    size = {g: next((r["n"], r["nnz"]) for r in rows if r["graph"] == g) for g in GRAPHS}
    nA, zA = size[A]
    nD, zD = size[D]
    scale = {
        "edges": zD / zA,
        "n": nD / nA,
        "nlogn": nD * math.log2(nD) / (nA * math.log2(nA)),
    }
    rules = [("time_P", "$P$", "edges"), ("time_Fattr", "Attraction", "edges"), ("time_quadtree", "Quadtree", "n"),
             ("time_centersofmass", "Centers of mass", "n"), ("time_gradient", "Gradient assembly", "n"),
             ("time_walk", "Walk", "nlogn")]
    out = {"scale": scale}
    for build in ["seq", "pthreads"]:
        result = []
        for column, label, rule in rules:
            predicted = median_of(rows, build, column, graph=A) * scale[rule]
            result.append((label, rule, scale[rule], predicted, median_of(rows, build, column, graph=D)))
        result.append(("Whole gradient", "", None, sum(x[3] for x in result), sum(x[4] for x in result)))
        out[build] = result
    return out


def table_predictions(pred):
    rule_text = {"edges": "edges", "n": "$n$", "nlogn": r"$n \log n$"}
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{scaled from \texttt{com-Amazon} by} & \multicolumn{3}{c}{sequential (ms)} & "
             r"\multicolumn{3}{c}{Pthreads, $p = 16$ (ms)} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-6} \cmidrule(lr){7-9}",
             r"Phase & & & pred. & meas. & ratio & pred. & meas. & ratio \\",
             r"\midrule"]
    for (label, rule, factor, ps, ms), (_, _, _, pp, mp) in zip(pred["seq"], pred["pthreads"]):
        rule_cells = f"{rule_text[rule]} & $\\times${factor:.2f}" if rule else "sum of the above &"
        midrule = r"\midrule" + "\n" if label == "Whole gradient" else ""
        lines.append(midrule + f"{label} & {rule_cells} & {fmt_ms(ps)} & {fmt_ms(ms)} & {ms / ps:.2f} & "
                     f"{fmt_ms(pp)} & {fmt_ms(mp)} & {mp / pp:.2f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def numbers(graphs, threads, leaf, subsets, breakeven, pred):
    """Numbers quoted in the text, as LaTeX macros (\\newcommand), so the text cannot drift from the data."""
    m = {}
    K, A, D = GRAPHS

    def speedup(rows, build, column, **match):
        return median_of(rows, "seq", column, **{k: v for k, v in match.items() if k != "threads_requested"}) / \
            median_of(rows, build, column, **match)

    # Whole-gradient speedup at p = 16, per graph (range over the three models)
    for g, tag in zip(GRAPHS, ["K", "A", "D"]):
        s = [speedup(graphs, b, "time_total", graph=g) for b in PARALLEL]
        m[f"TotalSpeedup{tag}"] = f"{min(s):.1f}--{max(s):.1f}"
        w = [speedup(graphs, b, "time_walk", graph=g) for b in PARALLEL]
        m[f"WalkSpeedup{tag}"] = f"{min(w):.1f}--{max(w):.1f}"
        p_ = [speedup(graphs, b, "time_P", graph=g) for b in PARALLEL]
        m[f"PSpeedup{tag}"] = f"{min(p_):.1f}--{max(p_):.1f}"
        f_ = [speedup(graphs, b, "time_Fattr", graph=g) for b in PARALLEL]
        m[f"FattrSpeedup{tag}"] = f"{min(f_):.1f}--{max(f_):.1f}"
    # Attraction on coPapersDBLP: bytes of P streamed per second at p = 16
    nnz = [r["nnz"] for r in graphs if r["graph"] == D][0]
    t = min(median_of(graphs, b, "time_Fattr", graph=D) for b in PARALLEL)
    m["FattrDBytes"] = f"{nnz * 16 / 1e6:.0f}"
    m["FattrDBandwidth"] = f"{nnz * 16 / t / 1e9:.0f}"
    m["FattrDms"] = f"{t * 1e3:.1f}"
    m["NnzD"] = f"{nnz / 1e6:.1f}"
    # Threads experiment (com-Amazon): speedups at p = 8 and 16
    for b, tag in [("omp", "Omp"), ("pthreads", "Pth"), ("cilk", "Cilk")]:
        for column, ctag in [("time_walk", "Walk"), ("time_P", "P"), ("time_Fattr", "Fattr"),
                             ("time_quadtree", "Tree"), ("time_centersofmass", "Com"), ("time_total", "Total")]:
            for p, word in [(8, "Eight"), (16, "Sixteen"), (64, "SixtyFour")]:  # no digits in LaTeX macro names
                m[f"Thr{ctag}{tag}{word}"] = f"{speedup(threads, b, column, threads_requested=p):.1f}"
    m["ComOneThread"] = f"{median_of(threads, 'pthreads', 'time_centersofmass', threads_requested=1) / median_of(threads, 'seq', 'time_centersofmass'):.1f}"
    m["CilkTreeSixtyFour"] = fmt_ms(median_of(threads, "cilk", "time_quadtree", threads_requested=64))
    m["CilkTreeSixteen"] = fmt_ms(median_of(threads, "cilk", "time_quadtree", threads_requested=16))
    # Leaf capacity (com-Amazon): Barnes-Hut time at m = 16 and at the extremes, sequential
    for mm in [1, 16, 32, 256]:
        m[f"LeafSeq{['One', 'Sixteen', 'ThirtyTwo', 'TwoFiftySix'][[1, 16, 32, 256].index(mm)]}"] = \
            fmt_ms(median_of(leaf, "seq", "time_barneshut", leaf_capacity=mm))
    nodes = {r["leaf_capacity"]: r["tree_nodes"] for r in leaf}
    m["NodesSixteen"] = f"{nodes[16]:,.0f}"
    m["NodesOne"] = f"{nodes[1]:,.0f}"
    # Barnes-Hut against the direct sum on the whole k49
    full = max(r["n"] for r in subsets)
    for b, tag in [("seq", "Seq"), ("omp", "Omp"), ("pthreads", "Pth"), ("cilk", "Cilk")]:
        bh = median_of(subsets, b, "time_barneshut", n=full)
        d = median_of(subsets, b, "time_direct", n=full)
        m[f"DirectRatio{tag}"] = f"{d / bh:.0f}"
        m[f"DirectMs{tag}"] = fmt_ms(d)
        m[f"BhMs{tag}"] = fmt_ms(bh)
        m[f"BreakEven{tag}"] = f"{breakeven[b]:,.0f}" if breakeven[b] else "--"
    # Predict, then measure: scale factors, per-unit costs that explain the misses, measured/predicted ratios
    m["ScaleEdges"] = f"{pred['scale']['edges']:.1f}"
    m["ScaleN"] = f"{pred['scale']['n']:.2f}"
    m["ScaleNlogn"] = f"{pred['scale']['nlogn']:.2f}"
    for g, tag in zip(GRAPHS, ["K", "A", "D"]):
        n, nnz, nodes = next((r["n"], r["nnz"], r["tree_nodes"]) for r in graphs if r["graph"] == g)
        m[f"RowLength{tag}"] = f"{nnz / n:.1f}"
        m[f"FattrNs{tag}"] = f"{median_of(graphs, 'seq', 'time_Fattr', graph=g) / nnz * 1e9:.2f}"
        m[f"PNs{tag}"] = f"{median_of(graphs, 'seq', 'time_P', graph=g) / nnz * 1e9:.0f}"
        m[f"TreeNs{tag}"] = f"{median_of(graphs, 'seq', 'time_quadtree', graph=g) / n * 1e9:.0f}"
        m[f"NodesPerPoint{tag}"] = f"{nodes / n:.3f}"
    tags = {"$P$": "P", "Attraction": "Fattr", "Quadtree": "Tree", "Centers of mass": "Com",
            "Gradient assembly": "Grad", "Walk": "Walk", "Whole gradient": "Total"}
    for build, btag in [("seq", "Seq"), ("pthreads", "Pth")]:
        for label, _, _, predicted, measured in pred[build]:
            m[f"Pred{btag}{tags[label]}"] = f"{measured / predicted:.2f}"
    m["DirectParallelSpeedup"] = f"{median_of(subsets, 'seq', 'time_direct', n=full) / min(median_of(subsets, b, 'time_direct', n=full) for b in PARALLEL):.1f}"
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in m.items()) + "\n"


def main():
    graphs = plot.load(os.path.join(DATA, "graphs.csv"))
    threads = plot.load(os.path.join(DATA, "threads.csv"))
    leaf = plot.load(os.path.join(DATA, "leaf.csv"))
    subsets = plot.load(os.path.join(DATA, "subsets.csv"))
    with open(os.path.join(DATA, "machine.txt")) as f:
        hardware_threads = int(next(l.split(":")[1] for l in f if l.startswith("Hardware threads")))

    breakeven = {}
    for b in BUILDS:
        bh = plot.summarize([r for r in subsets if r["build"] == b], "n", "time_barneshut")[b]
        d = plot.summarize([r for r in subsets if r["build"] == b], "n", "time_direct")[b]
        breakeven[b] = plot.break_even(bh[0], d[1] / bh[1])

    figure_graphs(graphs)
    figure_threads(threads, hardware_threads)
    figure_leaf_direct(leaf, subsets, breakeven)

    os.makedirs(TABLES, exist_ok=True)
    pred = predictions(graphs)
    for name, text in [("times", table_times(graphs)), ("errors", table_errors(graphs)),
                       ("predictions", table_predictions(pred)),
                       ("numbers", numbers(graphs, threads, leaf, subsets, breakeven, pred))]:
        with open(os.path.join(TABLES, name + ".tex"), "w") as f:
            f.write(text + "\n")
        print("wrote", os.path.join("report", "tables", name + ".tex"))


if __name__ == "__main__":
    main()
