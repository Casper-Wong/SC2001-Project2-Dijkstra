"""
SC2001 Project 2 - Dijkstra's Algorithm

Demo: runs both implementations on a small example graph and on a random
graph, shows that they produce identical shortest paths, and prints the
theoretical complexities.

    python main.py                 # demo only
    python main.py --experiments   # demo, then the quick empirical analysis
"""

import sys

from dijkstra_heap import dijkstra_heap, reconstruct_path
from dijkstra_matrix import dijkstra_matrix
from graph import INF, generate_random_graph, sample_graph


def fmt(x):
    return "INF" if x == INF else str(x)


def print_matrix(matrix):
    n = len(matrix)
    print("      " + "".join(f"{v:>5}" for v in range(n)))
    for u in range(n):
        print(f"{u:>5} " + "".join(f"{fmt(w):>5}" for w in matrix[u]))


def print_adj_list(adj):
    for u, edges in enumerate(adj):
        print(f"  {u}: " + ", ".join(f"->{v} (w={w})" for v, w in edges))


def print_results(d, pi, source):
    print(f"  {'vertex':>6} {'dist':>6}  path")
    for v in range(len(d)):
        path = reconstruct_path(pi, source, v)
        path_str = " -> ".join(map(str, path)) if path else "unreachable"
        print(f"  {v:>6} {fmt(d[v]):>6}  {path_str}")


def demo():
    source = 0

    print("=" * 70)
    print("Example graph (CLRS Fig. 24.6): s=0, t=1, x=2, y=3, z=4")
    print("=" * 70)
    g = sample_graph()
    matrix = g.to_adjacency_matrix()
    adj = g.to_adjacency_list()

    print("\nAdjacency matrix (used by part a):")
    print_matrix(matrix)
    print("\nArray of adjacency lists (used by part b):")
    print_adj_list(adj)

    d_a, pi_a = dijkstra_matrix(matrix, source)
    d_b, pi_b = dijkstra_heap(adj, source)

    print("\n(a) Adjacency matrix + array priority queue:")
    print_results(d_a, pi_a, source)
    print("\n(b) Adjacency lists + min-heap priority queue:")
    print_results(d_b, pi_b, source)
    print(f"\nSame distances: {d_a == d_b}")

    print("\n" + "=" * 70)
    print("Random graph check")
    print("=" * 70)
    for V, E in [(50, 200), (200, 5000), (500, 500 * 499)]:
        g = generate_random_graph(V, E, seed=42)
        d_a, _ = dijkstra_matrix(g.to_adjacency_matrix(), source)
        d_b, _ = dijkstra_heap(g.to_adjacency_list(), source)
        print(f"  |V|={V:>4}, |E|={E:>7}: distances identical = {d_a == d_b}")

    print("\n" + "=" * 70)
    print("Theoretical time complexity")
    print("=" * 70)
    print("  (a) matrix + array PQ : O(|V|^2 + |E|) = O(|V|^2)")
    print("  (b) lists  + min-heap : O((|V| + |E|) log |V|)")
    print("      sparse (|E| ~ |V|)    : (a) O(|V|^2)  vs (b) O(|V| log |V|)    -> (b) better")
    print("      dense  (|E| ~ |V|^2)  : (a) O(|V|^2)  vs (b) O(|V|^2 log |V|)  -> (a) better")
    print("\nRun `python experiments.py` for the full empirical analysis and plots.")


if __name__ == "__main__":
    demo()
    if "--experiments" in sys.argv:
        import experiments
        sys.argv = [sys.argv[0], "--quick"]
        experiments.main()
