"""
Part (b): Dijkstra's algorithm with an ARRAY OF ADJACENCY LISTS and a
MINIMIZING HEAP priority queue.

Theoretical time complexity
---------------------------
    Initialisation (d, pi, S, insert V vertices)  : O(|V| log |V|)
    |V| x extract_min, each O(log |V|)             : O(|V| log |V|)
    Each adjacency list is scanned once in total   : O(|E|)
    At most |E| decrease_key, each O(log |V|)      : O(|E| log |V|)
    ------------------------------------------------------------------------
    Total                                          : O((|V| + |E|) log |V|)

For a sparse graph (|E| = O(|V|)) this is O(|V| log |V|); for a complete
graph (|E| = Theta(|V|^2)) it becomes O(|V|^2 log |V|).
"""

from graph import INF
from priority_queues import MinHeap


def dijkstra_heap(adj, source):
    """Single-source shortest paths on an array of adjacency lists.

    Args:
        adj: list of |V| adjacency lists, adj[u] = [(v, w), ...].
        source: the source vertex.

    Returns:
        (d, pi) where d[v] is the shortest distance from source to v
        (INF if unreachable) and pi[v] is v's predecessor (-1 if none).
    """
    n = len(adj)
    d = [INF] * n
    pi = [-1] * n
    S = [False] * n  # S[v] is True once v's shortest distance is final

    d[source] = 0
    pq = MinHeap(n)
    for v in range(n):
        pq.insert(v, d[v])

    while not pq.is_empty():
        u, du = pq.extract_min()  # O(log |V|)
        if du == INF:
            break  # remaining vertices are unreachable
        S[u] = True

        for v, w in adj[u]:  # only the out-edges of u
            if not S[v] and du + w < d[v]:
                d[v] = du + w
                pi[v] = u
                pq.decrease_key(v, d[v])  # O(log |V|)

    return d, pi


def reconstruct_path(pi, source, target):
    """Rebuild the shortest path source -> target from the predecessor array.

    Returns an empty list if target is unreachable. Works with the output of
    both dijkstra_matrix and dijkstra_heap.
    """
    path = []
    v = target
    while v != -1:
        path.append(v)
        if v == source:
            return path[::-1]
        v = pi[v]
    return []
