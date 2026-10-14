"""
Unit tests for both Dijkstra implementations, the priority queues and the
graph generator.

    python -m unittest -v
"""

import random
import unittest

from dijkstra_heap import dijkstra_heap, reconstruct_path
from dijkstra_matrix import dijkstra_matrix
from graph import INF, Graph, generate_random_graph, max_edges, sample_graph
from priority_queues import ArrayPriorityQueue, MinHeap


def bellman_ford(V, edges, source):
    """Independent reference implementation for checking results."""
    d = [INF] * V
    d[source] = 0
    for _ in range(V - 1):
        changed = False
        for u, v, w in edges:
            if d[u] + w < d[v]:
                d[v] = d[u] + w
                changed = True
        if not changed:
            break
    return d


def run_both(g, source=0):
    return (dijkstra_matrix(g.to_adjacency_matrix(), source),
            dijkstra_heap(g.to_adjacency_list(), source))


class TestSampleGraph(unittest.TestCase):
    def test_known_distances(self):
        (d_a, _), (d_b, _) = run_both(sample_graph())
        self.assertEqual(d_a, [0, 8, 9, 5, 7])
        self.assertEqual(d_b, [0, 8, 9, 5, 7])

    def test_known_paths(self):
        (_, pi_a), (_, pi_b) = run_both(sample_graph())
        for pi in (pi_a, pi_b):
            self.assertEqual(reconstruct_path(pi, 0, 2), [0, 3, 1, 2])
            self.assertEqual(reconstruct_path(pi, 0, 4), [0, 3, 4])
            self.assertEqual(reconstruct_path(pi, 0, 0), [0])


class TestEdgeCases(unittest.TestCase):
    def test_single_vertex(self):
        (d_a, _), (d_b, _) = run_both(Graph(1))
        self.assertEqual(d_a, [0])
        self.assertEqual(d_b, [0])

    def test_unreachable_vertices(self):
        g = Graph(4, [(0, 1, 3), (2, 3, 1)])
        (d_a, pi_a), (d_b, pi_b) = run_both(g)
        self.assertEqual(d_a, [0, 3, INF, INF])
        self.assertEqual(d_b, [0, 3, INF, INF])
        self.assertEqual(reconstruct_path(pi_a, 0, 3), [])
        self.assertEqual(reconstruct_path(pi_b, 0, 3), [])

    def test_other_source(self):
        g = sample_graph()
        expected = bellman_ford(g.V, g.edges, 4)
        (d_a, _), (d_b, _) = run_both(g, source=4)
        self.assertEqual(d_a, expected)
        self.assertEqual(d_b, expected)


class TestRandomGraphs(unittest.TestCase):
    def test_against_bellman_ford(self):
        rng = random.Random(0)
        for _ in range(60):
            V = rng.randint(2, 40)
            E = rng.randint(V - 1, max_edges(V))
            g = generate_random_graph(V, E, seed=rng.random())
            expected = bellman_ford(V, g.edges, 0)
            (d_a, pi_a), (d_b, pi_b) = run_both(g)
            self.assertEqual(d_a, expected)
            self.assertEqual(d_b, expected)
            # Predecessor arrays must describe valid shortest paths.
            weights = {(u, v): w for u, v, w in g.edges}
            for pi in (pi_a, pi_b):
                for v in range(V):
                    path = reconstruct_path(pi, 0, v)
                    length = sum(weights[(a, b)] for a, b in zip(path, path[1:]))
                    self.assertEqual(length, expected[v])


class TestGraphGenerator(unittest.TestCase):
    def test_exact_edge_count_and_simple(self):
        for V, E in [(10, 9), (10, 45), (10, 90), (100, 2000)]:
            g = generate_random_graph(V, E, seed=1)
            self.assertEqual(g.E, E)
            pairs = [(u, v) for u, v, _ in g.edges]
            self.assertEqual(len(pairs), len(set(pairs)))  # no parallel edges
            self.assertTrue(all(u != v for u, v in pairs))  # no self-loops

    def test_all_reachable_from_source(self):
        g = generate_random_graph(200, 199, seed=3)  # tree only
        d, _ = dijkstra_heap(g.to_adjacency_list(), 0)
        self.assertTrue(all(x != INF for x in d))

    def test_invalid_edge_count(self):
        with self.assertRaises(ValueError):
            generate_random_graph(5, 3)
        with self.assertRaises(ValueError):
            generate_random_graph(5, 21)

    def test_representations_agree(self):
        g = generate_random_graph(30, 200, seed=5)
        matrix, adj = g.to_adjacency_matrix(), g.to_adjacency_list()
        for u in range(g.V):
            for v, w in adj[u]:
                self.assertEqual(matrix[u][v], w)
            self.assertEqual(sum(w != INF for w in matrix[u]), len(adj[u]))


class TestPriorityQueues(unittest.TestCase):
    def _check_queue(self, pq_cls):
        rng = random.Random(7)
        n = 200
        pq = pq_cls(n)
        keys = {v: rng.randint(0, 10_000) for v in range(n)}
        for v, k in keys.items():
            pq.insert(v, k)
        for v in rng.sample(range(n), 80):
            keys[v] = max(0, keys[v] - rng.randint(0, 5000))
            pq.decrease_key(v, keys[v])
        extracted = [pq.extract_min()[1] for _ in range(n)]
        self.assertEqual(extracted, sorted(keys.values()))
        self.assertTrue(pq.is_empty())
        with self.assertRaises(IndexError):
            pq.extract_min()

    def test_array_priority_queue(self):
        self._check_queue(ArrayPriorityQueue)

    def test_min_heap(self):
        self._check_queue(MinHeap)

    def test_heap_property_maintained(self):
        rng = random.Random(11)
        h = MinHeap(100)
        for v in range(100):
            h.insert(v, rng.randint(0, 1000))
            for i in range(1, len(h.heap)):
                self.assertLessEqual(h.key[h.heap[(i - 1) // 2]], h.key[h.heap[i]])
            for i, u in enumerate(h.heap):
                self.assertEqual(h.pos[u], i)


if __name__ == "__main__":
    unittest.main(verbosity=2)
