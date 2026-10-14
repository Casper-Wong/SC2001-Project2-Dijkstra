"""
Graph generation and the two graph representations used in this project.

    (a) Adjacency matrix        -> matrix[u][v] = weight of edge (u, v), INF if no edge
    (b) Array of adjacency lists -> adj[u] = [(v, weight), ...]

Graphs are directed and weighted with positive integer weights. Every random
graph is generated so that all vertices are reachable from vertex 0, which
means Dijkstra's algorithm always processes all |V| vertices. This keeps the
empirical running times comparable with the theoretical worst-case bounds.
"""

import math
import random

INF = math.inf


class Graph:
    """A directed, weighted graph stored as an edge list.

    The edge list is the neutral form; it is converted into an adjacency
    matrix or an array of adjacency lists before running Dijkstra, so that
    both implementations receive exactly the same graph.
    """

    def __init__(self, num_vertices, edges=None):
        self.V = num_vertices
        self.edges = list(edges) if edges else []  # list of (u, v, w)

    @property
    def E(self):
        return len(self.edges)

    def add_edge(self, u, v, w):
        self.edges.append((u, v, w))

    def to_adjacency_matrix(self):
        """Return a |V| x |V| matrix; matrix[u][v] is the edge weight or INF."""
        matrix = [[INF] * self.V for _ in range(self.V)]
        for u, v, w in self.edges:
            # Keep the lightest edge if parallel edges exist.
            if w < matrix[u][v]:
                matrix[u][v] = w
        return matrix

    def to_adjacency_list(self):
        """Return an array of |V| adjacency lists; adj[u] = [(v, w), ...]."""
        adj = [[] for _ in range(self.V)]
        for u, v, w in self.edges:
            adj[u].append((v, w))
        return adj

    def __repr__(self):
        return f"Graph(V={self.V}, E={self.E})"


def max_edges(num_vertices):
    """Maximum number of edges in a simple directed graph (no self-loops)."""
    return num_vertices * (num_vertices - 1)


def generate_random_graph(num_vertices, num_edges, max_weight=100, seed=None):
    """Generate a random simple directed graph with exactly `num_edges` edges.

    A random spanning tree rooted at vertex 0 is created first so that every
    vertex is reachable from the source. The remaining edges are sampled
    uniformly from all other possible (u, v) pairs.

    Requires  V - 1 <= E <= V * (V - 1).
    """
    V = num_vertices
    if V < 1:
        raise ValueError("Graph must have at least one vertex")
    min_e, max_e = V - 1, max_edges(V)
    if not (min_e <= num_edges <= max_e):
        raise ValueError(
            f"For V={V}, E must be between {min_e} and {max_e} (got {num_edges})"
        )

    rng = random.Random(seed)

    # 1. Random spanning tree rooted at 0: each new vertex gets a parent
    #    chosen among the vertices already in the tree.
    order = list(range(1, V))
    rng.shuffle(order)
    in_tree = [0]
    chosen = set()
    for v in order:
        u = in_tree[rng.randrange(len(in_tree))]
        chosen.add((u, v))
        in_tree.append(v)

    # 2. Add extra edges sampled uniformly without replacement.
    #    Edge index k in [0, V(V-1)) maps to (u, v) with u != v.
    extra_needed = num_edges - len(chosen)
    if extra_needed > 0:
        sample_size = min(max_e, extra_needed + len(chosen))
        added = 0
        for k in rng.sample(range(max_e), sample_size):
            u, r = divmod(k, V - 1)
            v = r if r < u else r + 1
            if (u, v) not in chosen:
                chosen.add((u, v))
                added += 1
                if added == extra_needed:
                    break

    edges = [(u, v, rng.randint(1, max_weight)) for (u, v) in chosen]
    rng.shuffle(edges)
    return Graph(V, edges)


def sample_graph():
    """Small fixed example graph (5 vertices) used in the demo and tests.

    Vertices: 0=s, 1=t, 2=x, 3=y, 4=z   (CLRS Figure 24.6)
    Shortest distances from s: s=0, t=8, x=9, y=5, z=7
    """
    g = Graph(5)
    for u, v, w in [
        (0, 1, 10), (0, 3, 5),
        (1, 2, 1), (1, 3, 2),
        (2, 4, 4),
        (3, 1, 3), (3, 2, 9), (3, 4, 2),
        (4, 0, 7), (4, 2, 6),
    ]:
        g.add_edge(u, v, w)
    return g
