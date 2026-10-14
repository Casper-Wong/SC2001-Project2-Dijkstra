"""
Part (a): Dijkstra's algorithm with an ADJACENCY MATRIX and an ARRAY
priority queue.

Theoretical time complexity
---------------------------
    Initialisation (d, pi, S, insert V vertices)  : O(|V|)
    |V| x extract_min, each a linear scan          : O(|V|^2)
    For each extracted u, scan row u of the matrix : O(|V|) per u -> O(|V|^2)
      (each of the |E| relaxations does an O(1) decrease_key)
    ------------------------------------------------------------------------
    Total                                          : O(|V|^2 + |E|) = O(|V|^2)

Because the whole row of the matrix is scanned whether or not the edge exists,
the running time is Theta(|V|^2) and essentially independent of |E|.
"""

from graph import INF
from priority_queues import ArrayPriorityQueue


def dijkstra_matrix(matrix, source):
    """Single-source shortest paths on an adjacency matrix.

    Args:
        matrix: |V| x |V| list of lists, matrix[u][v] = weight or INF.
        source: the source vertex.

    Returns:
        (d, pi) where d[v] is the shortest distance from source to v
        (INF if unreachable) and pi[v] is v's predecessor (-1 if none).
    """
    n = len(matrix)
    d = [INF] * n
    pi = [-1] * n
    S = [False] * n  # S[v] is True once v's shortest distance is final

    d[source] = 0
    pq = ArrayPriorityQueue(n)
    for v in range(n):
        pq.insert(v, d[v])

    while not pq.is_empty():
        u, du = pq.extract_min()  # O(|V|) linear scan
        if du == INF:
            break  # remaining vertices are unreachable
        S[u] = True

        row = matrix[u]
        for v in range(n):  # O(|V|) scan of row u
            w = row[v]
            if w != INF and not S[v] and du + w < d[v]:
                d[v] = du + w
                pi[v] = u
                pq.decrease_key(v, d[v])  # O(1)

    return d, pi
