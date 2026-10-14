"""
Empirical analysis of the two Dijkstra implementations.

Three experiments are run:

  1. vary_V_sparse : |V| grows, |E| = 5|V|                (sparse graphs)
  2. vary_V_dense  : |V| grows, |E| = |V|(|V|-1)           (complete graphs)
  3. vary_E        : |V| fixed, |E| grows from |V|-1 to |V|(|V|-1)

For every (|V|, |E|) setting, several random graphs are generated and both
algorithms are timed on the SAME graphs. Only the Dijkstra call is timed;
building the matrix / adjacency lists is excluded.

Measured times are compared with the theoretical models
    (a) T_a = c_a * |V|^2
    (b) T_b = c_b * (|V| + |E|) log2|V|
where the constants c_a, c_b are fitted by least squares. If the theory is
right, the ratio  measured / model  stays close to 1 across all sizes.

Outputs (in the results/ folder):
    <experiment>.csv  - raw averaged timings
    <experiment>.png  - running time plot + ratio-to-theory plot
    summary.txt       - console summary, fitted constants and conclusions

Usage:
    python experiments.py            # full run (a few minutes)
    python experiments.py --quick    # smaller sizes (well under a minute)
"""

import argparse
import csv
import gc
import math
import os
import time

import matplotlib

matplotlib.use("Agg")  # write PNG files without needing a display
import matplotlib.pyplot as plt

from dijkstra_heap import dijkstra_heap
from dijkstra_matrix import dijkstra_matrix
from graph import generate_random_graph, max_edges

LABEL_A = "(a) Adjacency matrix + array PQ"
LABEL_B = "(b) Adjacency lists + min-heap"
COLOR_A = "#2a6fdb"
COLOR_B = "#e0632b"


# ---------------------------------------------------------------------------
# Theoretical models
# ---------------------------------------------------------------------------
def model_a(V, E):
    return V * V


def model_b(V, E):
    return (V + E) * math.log2(V)


def fit_constant(times, model_values):
    """Least-squares fit of t = c * f  ->  c = sum(t f) / sum(f^2)."""
    num = sum(t * f for t, f in zip(times, model_values))
    den = sum(f * f for f in model_values)
    return num / den if den else 0.0


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
def time_call(fn, *args):
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        start = time.perf_counter()
        result = fn(*args)
        elapsed = time.perf_counter() - start
    finally:
        if gc_was_enabled:
            gc.enable()
    return elapsed, result


def measure(V, E, trials, seed):
    """Average running time of both implementations on `trials` random graphs."""
    total_a = total_b = 0.0
    for t in range(trials):
        g = generate_random_graph(V, E, seed=seed + 7919 * t + V * 31 + E)
        matrix = g.to_adjacency_matrix()
        adj = g.to_adjacency_list()

        ta, (d_a, _) = time_call(dijkstra_matrix, matrix, 0)
        tb, (d_b, _) = time_call(dijkstra_heap, adj, 0)
        if d_a != d_b:
            raise AssertionError(f"Implementations disagree on graph V={V}, E={E}")

        total_a += ta
        total_b += tb
        del matrix, adj, g
    return total_a / trials, total_b / trials


def run_experiment(name, settings, trials, seed, x_key):
    """Run one experiment over a list of (V, E) settings and return rows."""
    print(f"\n=== Experiment: {name} ({trials} trial(s) per point) ===")
    print(f"{'|V|':>7} {'|E|':>10} {'density':>8} {'(a) time s':>12} "
          f"{'(b) time s':>12} {'faster':>7}")
    rows = []
    for V, E in settings:
        ta, tb = measure(V, E, trials, seed)
        density = E / max_edges(V)
        faster = "(a)" if ta < tb else "(b)"
        print(f"{V:>7} {E:>10} {density:>8.4f} {ta:>12.5f} {tb:>12.5f} {faster:>7}")
        rows.append({"experiment": name, "V": V, "E": E, "density": density,
                     "time_a_s": ta, "time_b_s": tb, "x": V if x_key == "V" else E})
    return rows


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def save_csv(rows, path):
    fields = ["experiment", "V", "E", "density", "time_a_s", "time_b_s"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_experiment(rows, title, x_label, path):
    """Left: measured time + fitted theoretical curves. Right: measured/model."""
    xs = [r["x"] for r in rows]
    ta = [r["time_a_s"] for r in rows]
    tb = [r["time_b_s"] for r in rows]
    fa = [model_a(r["V"], r["E"]) for r in rows]
    fb = [model_b(r["V"], r["E"]) for r in rows]
    ca, cb = fit_constant(ta, fa), fit_constant(tb, fb)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title, fontsize=13)

    ax1.plot(xs, ta, "o", color=COLOR_A, label=f"{LABEL_A} (measured)")
    ax1.plot(xs, [ca * f for f in fa], "-", color=COLOR_A, alpha=0.6,
             label=r"fit $c_a|V|^2$")
    ax1.plot(xs, tb, "s", color=COLOR_B, label=f"{LABEL_B} (measured)")
    ax1.plot(xs, [cb * f for f in fb], "-", color=COLOR_B, alpha=0.6,
             label=r"fit $c_b(|V|+|E|)\log_2|V|$")
    ax1.set_xlabel(x_label)
    ax1.set_ylabel("Running time (s)")
    ax1.set_title("Running time")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(xs, [t / (ca * f) for t, f in zip(ta, fa)], "o-", color=COLOR_A,
             label=r"(a) time / $c_a|V|^2$")
    ax2.plot(xs, [t / (cb * f) for t, f in zip(tb, fb)], "s-", color=COLOR_B,
             label=r"(b) time / $c_b(|V|+|E|)\log_2|V|$")
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax2.set_ylim(0, 2)
    ax2.set_xlabel(x_label)
    ax2.set_ylabel("Measured / theoretical model")
    ax2.set_title("Ratio to theory (flat at 1 = good fit)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return ca, cb


def crossover_text(rows):
    """Describe where (b) stops being faster than (a) in the vary-E experiment."""
    lines = []
    for prev, cur in zip(rows, rows[1:]):
        if (prev["time_b_s"] < prev["time_a_s"]) and (cur["time_b_s"] >= cur["time_a_s"]):
            lines.append(
                f"  (b) is faster up to |E| = {prev['E']} (density {prev['density']:.3f}); "
                f"(a) is faster from |E| = {cur['E']} (density {cur['density']:.3f})."
            )
    if not lines:
        winner = "(b)" if all(r["time_b_s"] < r["time_a_s"] for r in rows) else \
                 "(a)" if all(r["time_a_s"] <= r["time_b_s"] for r in rows) else None
        if winner:
            lines.append(f"  {winner} was faster at every density tested.")
        else:
            lines.append("  No single clean crossover (timings are close / noisy).")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_settings(quick):
    if quick:
        sparse_V = [100, 200, 300, 400, 500, 600, 700, 800]
        dense_V = [50, 100, 150, 200, 250, 300, 350, 400]
        fixed_V = 300
    else:
        sparse_V = [400, 800, 1200, 1600, 2000, 2400, 2800, 3200, 3600, 4000]
        dense_V = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
        fixed_V = 1000

    sparse = [(V, 5 * V) for V in sparse_V]
    dense = [(V, max_edges(V)) for V in dense_V]
    e_max = max_edges(fixed_V)
    e_values = sorted({fixed_V - 1} |
                      {int(e_max * p) for p in
                       (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5,
                        0.6, 0.7, 0.8, 0.9, 1.0)})
    vary_e = [(fixed_V, E) for E in e_values]
    return sparse, dense, vary_e, fixed_V


def main():
    parser = argparse.ArgumentParser(description="Empirical analysis of Dijkstra implementations")
    parser.add_argument("--quick", action="store_true", help="use smaller graph sizes")
    parser.add_argument("--trials", type=int, default=None,
                        help="random graphs per data point (default 3, or 2 with --quick)")
    parser.add_argument("--seed", type=int, default=2001, help="base random seed")
    parser.add_argument("--out", default="results", help="output folder")
    args = parser.parse_args()

    trials = args.trials or (2 if args.quick else 3)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out)
    os.makedirs(out_dir, exist_ok=True)

    sparse, dense, vary_e, fixed_V = build_settings(args.quick)
    start = time.perf_counter()

    experiments = [
        ("vary_V_sparse", sparse, "V", "|V|",
         "Experiment 1: sparse graphs, |E| = 5|V|"),
        ("vary_V_dense", dense, "V", "|V|",
         "Experiment 2: complete graphs, |E| = |V|(|V|-1)"),
        ("vary_E", vary_e, "E", "|E|",
         f"Experiment 3: fixed |V| = {fixed_V}, varying |E|"),
    ]

    summary = []
    all_rows = {}
    for name, settings, x_key, x_label, title in experiments:
        rows = run_experiment(name, settings, trials, args.seed, x_key)
        all_rows[name] = rows
        save_csv(rows, os.path.join(out_dir, f"{name}.csv"))
        ca, cb = plot_experiment(rows, title, x_label, os.path.join(out_dir, f"{name}.png"))
        summary.append(f"{title}\n  fitted c_a = {ca:.3e} s per |V|^2,  "
                       f"c_b = {cb:.3e} s per (|V|+|E|)log2|V|")

    summary.append(f"Crossover at fixed |V| = {fixed_V}:\n" + crossover_text(all_rows["vary_E"]))
    summary.append(
        "Conclusions:\n"
        "  - (a) runs in O(|V|^2 + |E|) = Theta(|V|^2): in Experiment 3 its time is nearly\n"
        "    flat; the small rise comes from the O(1) relaxation work done once per edge.\n"
        "  - (b) runs in O((|V|+|E|) log|V|): its time grows linearly with |E| in Experiment 3.\n"
        "    On random graphs few relaxations trigger a decrease-key, so in practice it behaves\n"
        "    closer to O(|E| + |V| log|V|), i.e. the log factor is rarely paid on every edge.\n"
        "  - Sparse graphs (|E| << |V|^2 / log|V|): (b) is much faster.\n"
        "  - Dense / complete graphs (|E| ~ |V|^2): (a) is faster, since (b) pays an extra\n"
        "    log|V| factor per decrease-key and has a larger constant per operation\n"
        "    (heap bookkeeping, list traversal) than a scan of a matrix row."
    )

    text = "\n\n".join(summary)
    print("\n" + "=" * 78 + "\n" + text)
    print(f"\nTotal experiment time: {time.perf_counter() - start:.1f} s")
    print(f"CSV files, plots and summary written to: {out_dir}")
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
