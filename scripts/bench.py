#!/usr/bin/env python3
"""
Run the measurements behind the report's plots and save every run in results/<experiment>.csv.

    make                               # build the four programs first
    python3 scripts/bench.py           # every experiment, 5 repetitions each (roughly half an hour)
    python3 scripts/bench.py --experiments threads,leaf --reps 3
    python3 scripts/plot.py            # then draw the plots from results/

Experiments:
    graphs    every graph, leaf capacity 16, # of hardware threads         -> results/graphs.csv
    leaf      com-Amazon, leaf capacity 1, 2, 4, ..., 256, # of HW threads -> results/leaf.csv
    threads   com-Amazon, p = 1, 2, 4, ... up to 4x the # of HW threads    -> results/threads.csv
    subsets   k49_norm_10NN on its first N nodes, with the direct sum      -> results/subsets.csv

Each run happens in its own empty scratch directory, so the single record it appends to output/*.txt is exactly that
run's. The machine (processor, memory, compilers and flags) is saved in results/machine.txt.

Like CILK_NWORKERS for OpenCilk, the OpenMP runs get OMP_WAIT_POLICY=passive from here: idle threads sleep instead
of busy-waiting, which otherwise stalls parallel regions by milliseconds once every hardware thread is in use. A value
you set yourself wins, e.g. to show that effect:
    OMP_WAIT_POLICY=active python3 scripts/bench.py --builds omp --experiments threads --out results/omp-active
The policy of every OpenMP run is recorded in the CSV (column omp_wait_policy) and in results/machine.txt.

Running only some builds (--builds) replaces their rows and keeps the other builds' rows of each experiment.

Only the Python standard library is needed here; plot.py needs matplotlib.
"""

import argparse
import csv
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OMP_WAIT_POLICY = os.environ.get("OMP_WAIT_POLICY", "passive")  # for the OpenMP runs; set it yourself to override

# Build name -> (program, label in the plots)
BUILDS = {
    "seq": ("graph-t-sne", "sequential"),
    "omp": ("graph-t-sne-omp", "OpenMP"),
    "pthreads": ("graph-t-sne-pthreads", "Pthreads"),
    "cilk": ("graph-t-sne-cilk", "OpenCilk"),
}
GRAPHS = ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]
EXPERIMENTS = ["graphs", "leaf", "threads", "subsets"]

# The program's output files, and the CSV column each of their fields goes to
TIMING_COLUMNS = {
    "P": "time_P",
    "Fattr": "time_Fattr",
    "quadtree": "time_quadtree",
    "centersofmass": "time_centersofmass",
    "walk": "time_walk",
    "totalbarneshut": "time_barneshut",
    "gradient": "time_gradient",
}
ERROR_COLUMNS = {"beta": "error_beta", "Fattr": "error_Fattr", "Frep": "error_Frep", "Z": "error_Z"}

COLUMNS = (["experiment", "build", "graph", "n", "nnz", "edges", "leaf_capacity", "theta", "threads_requested",
            "threads", "omp_wait_policy", "subset", "repetition", "tree_nodes"]
           + list(TIMING_COLUMNS.values()) + ["time_direct"] + list(ERROR_COLUMNS.values()))


def available_cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def powers_of_two_up_to(p):
    counts, q = [], 1
    while q < p:
        counts.append(q)
        q *= 2
    counts.append(p)
    return counts


def int_list(text):
    return [int(x) for x in text.split(",") if x.strip()]


def read_record(path):
    """The one record (header line, values line) the program appended to an output file, as a dict."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        lines = [line.strip() for line in f if line.strip()]
    if len(lines) < 2:
        return {}
    header, values = lines[-2].split(","), lines[-1].split(",")
    return {key: float(value) for key, value in zip(header, values)}


class RunFailed(Exception):
    pass


def run_once(build, graph, leaf, threads, subset, direct, theta):
    """Run one program once in a fresh scratch directory and return its measurements."""
    program = os.path.join(REPO, BUILDS[build][0])
    graph_path = os.path.join(REPO, "data", graph)
    args = [program, graph_path, str(leaf), str(int(direct)), str(theta), str(threads), str(subset)]
    env = dict(os.environ)
    if build == "cilk":
        env["CILK_NWORKERS"] = str(threads)  # OpenCilk takes its worker count from the environment
    if build == "omp":
        env["OMP_WAIT_POLICY"] = OMP_WAIT_POLICY  # GCC's OpenMP reads it at startup, like OpenCilk its worker count

    with tempfile.TemporaryDirectory(prefix="tsne-bench-") as scratch:
        os.mkdir(os.path.join(scratch, "output"))
        proc = subprocess.run(args, cwd=scratch, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RunFailed(f"exit code {proc.returncode}\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
        timings = read_record(os.path.join(scratch, "output", "timings.txt"))
        errors = read_record(os.path.join(scratch, "output", "errors.txt"))
        direct_timing = read_record(os.path.join(scratch, "output", "timings_direct_repulsion.txt"))

    if not timings:
        raise RunFailed("no timings were written\n" + proc.stdout[-2000:])
    size = re.search(r"n = (\d+), nnz = (\d+), theta = \S+, leaf capacity = \d+, (\d+) tree nodes", proc.stdout)
    model = re.search(r"^(\S+), (\d+) threads?$", proc.stdout, re.MULTILINE)
    if not size or not model:
        raise RunFailed("unexpected output\n" + proc.stdout[-2000:])

    row = {
        "n": int(size.group(1)),
        "nnz": int(size.group(2)),
        "edges": int(size.group(2)) // 2,
        "tree_nodes": int(size.group(3)),
        "threads": int(model.group(2)),  # what the program actually ran with
    }
    for key, column in TIMING_COLUMNS.items():
        row[column] = timings.get(key, "")
    row["time_direct"] = direct_timing.get("timing", "")
    for key, column in ERROR_COLUMNS.items():
        row[column] = errors.get(key, "")
    return row


def plan(experiment, builds, args, cores):
    """The runs of one experiment, for one repetition: dicts of program arguments."""
    runs = []
    if experiment == "graphs":
        for graph in args.graphs:
            for build in builds:
                runs.append(dict(build=build, graph=graph, leaf=args.leaf, threads=cores, subset=0, direct=0))
    elif experiment == "leaf":
        for leaf in args.leaf_capacities:
            for build in builds:
                runs.append(dict(build=build, graph=args.big_graph, leaf=leaf, threads=cores, subset=0, direct=0))
    elif experiment == "threads":
        if "seq" in builds:  # the sequential program does not depend on p: run it once
            runs.append(dict(build="seq", graph=args.big_graph, leaf=args.leaf, threads=1, subset=0, direct=0))
        for p in args.threads:
            for build in builds:
                if build != "seq":
                    runs.append(dict(build=build, graph=args.big_graph, leaf=args.leaf, threads=p, subset=0, direct=0))
    elif experiment == "subsets":
        for subset in args.subsets:
            for build in builds:
                runs.append(dict(build=build, graph=args.small_graph, leaf=args.leaf, threads=cores, subset=subset,
                                 direct=1))
    for run in runs:
        if run["build"] == "seq":
            run["threads"] = 1
    return runs


def first_line(command):
    try:
        out = subprocess.run(command, capture_output=True, text=True, cwd=REPO, timeout=60)
        text = (out.stdout or out.stderr).strip()
        return text.splitlines()[0] if text else "(no output)"
    except (OSError, subprocess.SubprocessError):
        return "(not available)"


def save_machine(path, cores):
    lines = [f"Measured: {time.strftime('%Y-%m-%d %H:%M:%S %z')}",
             f"System: {platform.platform()}",
             f"Hardware threads available to the benchmark: {cores}",
             f"Python: {platform.python_version()}"]
    if shutil.which("lscpu"):
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        keep = ("Architecture", "Model name", "CPU(s)", "Thread(s) per core", "Core(s) per socket", "Socket(s)",
                "NUMA node(s)", "CPU max MHz", "L1d cache", "L2 cache", "L3 cache")
        lines += ["", "lscpu:"] + ["  " + l.strip() for l in out.splitlines() if l.split(":")[0].strip() in keep]
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo") as f:
            lines += ["", "Memory: " + next((l.split(":", 1)[1].strip() for l in f if l.startswith("MemTotal")), "?")]
    lines += ["", f"OpenMP runs: OMP_WAIT_POLICY={OMP_WAIT_POLICY}"]
    lines += ["", "Compilers:",
              "  gcc: " + first_line(["gcc", "--version"]),
              "  cilk: " + first_line([os.environ.get("CILKCC", "clang"), "--version"])]
    make = subprocess.run(["make", "-n", "-B", "all"], capture_output=True, text=True, cwd=REPO)
    lines += ["", "Compile commands (make -n -B all):"] + ["  " + l for l in make.stdout.splitlines() if l.strip()]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    cores = available_cores()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", default=",".join(EXPERIMENTS),
                        help="comma-separated, from: " + ", ".join(EXPERIMENTS))
    parser.add_argument("--builds", default=",".join(BUILDS), help="comma-separated, from: " + ", ".join(BUILDS))
    parser.add_argument("--reps", type=int, default=5, help="runs of every configuration (default 5)")
    parser.add_argument("--max-threads", type=int, default=cores,
                        help=f"threads for every experiment but 'threads' (default: all {cores} hardware threads)")
    parser.add_argument("--threads", type=int_list, default=None,
                        help="thread counts for 'threads' (default: 1, 2, 4, ... up to 4x the hardware thread count)")
    parser.add_argument("--leaf", type=int, default=16, help="leaf capacity when it is not the variable (default 16)")
    parser.add_argument("--leaf-capacities", type=int_list, default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--subsets", type=int_list,
                        default=[100, 200, 500, 1000, 2000, 5000, 10000, 20000, 38547],
                        help="numbers of nodes for 'subsets' (the whole graph is 38547)")
    parser.add_argument("--graphs", type=lambda s: s.split(","), default=GRAPHS)
    parser.add_argument("--big-graph", default="com-Amazon", help="graph for 'leaf' and 'threads'")
    parser.add_argument("--small-graph", default="k49_norm_10NN", help="graph for 'subsets'")
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--out", default=os.path.join(REPO, "results"))
    parser.add_argument("--list", action="store_true", help="only print the planned runs")
    args = parser.parse_args()
    if args.threads is None:
        args.threads = powers_of_two_up_to(4*args.max_threads)

    experiments = [e for e in args.experiments.split(",") if e]
    for e in experiments:
        if e not in EXPERIMENTS:
            parser.error(f"unknown experiment {e}")
    builds = []
    for b in args.builds.split(","):
        if b not in BUILDS:
            parser.error(f"unknown build {b}")
        if os.access(os.path.join(REPO, BUILDS[b][0]), os.X_OK):
            builds.append(b)
        else:
            print(f"warning: {BUILDS[b][0]} is not built (run make), so the {BUILDS[b][1]} runs are skipped",
                  file=sys.stderr)
    if not builds:
        sys.exit("nothing to run: build the programs with make first")

    plans = {e: plan(e, builds, args, args.max_threads) for e in experiments}
    total = sum(len(p) for p in plans.values()) * args.reps
    print(f"{total} runs: " + ", ".join(f"{e} {len(plans[e]) * args.reps}" for e in experiments)
          + f"; builds: {', '.join(builds)}; {args.max_threads} threads unless varied")
    if args.list:
        for e in experiments:
            for run in plans[e]:
                print(e, run)
        return

    os.makedirs(args.out, exist_ok=True)
    save_machine(os.path.join(args.out, "machine.txt"), cores)

    done, failed, start = 0, 0, time.time()
    omp_wait_policy = OMP_WAIT_POLICY.lower()
    for e in experiments:
        path = os.path.join(args.out, f"{e}.csv")
        # Keep the rows of the builds not being run now
        kept = []
        if os.path.exists(path):
            with open(path, newline="") as f:
                kept = [row for row in csv.DictReader(f) if row.get("build") not in builds]
            if kept:
                print(f"{e}: keeping {len(kept)} earlier rows of the builds not run now")
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS, restval="", extrasaction="ignore")
            writer.writeheader()
            writer.writerows(kept)
            # Repetitions outermost, so slow drifts of the machine spread over every configuration alike
            for rep in range(1, args.reps + 1):
                for run in plans[e]:
                    done += 1
                    label = (f"[{done}/{total}] {e}: {BUILDS[run['build']][1]}, {run['graph']}, p={run['threads']}, "
                             f"leaf={run['leaf']}" + (f", subset={run['subset']}" if run["subset"] else "")
                             + f", rep {rep}")
                    try:
                        row = run_once(run["build"], run["graph"], run["leaf"], run["threads"], run["subset"],
                                       run["direct"], args.theta)
                    except RunFailed as error:
                        failed += 1
                        print(f"{label}: FAILED: {error}", file=sys.stderr)
                        continue
                    row.update(experiment=e, build=run["build"], graph=run["graph"], leaf_capacity=run["leaf"],
                               theta=args.theta, threads_requested=run["threads"], subset=run["subset"],
                               repetition=rep, omp_wait_policy=omp_wait_policy if run["build"] == "omp" else "")
                    if row["threads"] != run["threads"]:
                        print(f"warning: {BUILDS[run['build']][1]} ran {row['threads']} threads, not {run['threads']}",
                              file=sys.stderr)
                    writer.writerow(row)
                    f.flush()
                    elapsed = time.time() - start
                    left = elapsed / done * (total - done)
                    print(f"{label}: Barnes-Hut {row['time_barneshut']:.4g} s, P {row['time_P']:.4g} s"
                          f"   ({elapsed / 60:.1f} min so far, about {left / 60:.1f} min left)", flush=True)
        print(f"saved {path}")
    if failed:
        print(f"{failed} runs failed (see above)", file=sys.stderr)


if __name__ == "__main__":
    main()
