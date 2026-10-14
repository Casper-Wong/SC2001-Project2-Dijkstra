"""
The two priority queue implementations used by Dijkstra's algorithm.

Both queues hold the vertices 0 .. n-1, keyed by their current distance
estimate d[v], and support the three operations Dijkstra needs:

    operation        ArrayPriorityQueue (part a)   MinHeap (part b)
    ---------------  ----------------------------  ----------------
    insert           O(1)                          O(log n)
    extract_min      O(n)  (linear scan)           O(log n)
    decrease_key     O(1)                          O(log n)
"""

import math

INF = math.inf


class ArrayPriorityQueue:
    """Priority queue stored as a plain array indexed by vertex.

    key[v] is the priority of vertex v, and in_queue[v] says whether v is
    still in the queue. Extract-min has to scan the whole array.
    """

    def __init__(self, n):
        self.n = n
        self.key = [INF] * n
        self.in_queue = [False] * n
        self.size = 0

    def is_empty(self):
        return self.size == 0

    def __contains__(self, v):
        return self.in_queue[v]

    def insert(self, v, key):  # O(1)
        self.key[v] = key
        if not self.in_queue[v]:
            self.in_queue[v] = True
            self.size += 1

    def decrease_key(self, v, new_key):  # O(1)
        self.key[v] = new_key

    def extract_min(self):  # O(n)
        """Remove and return (vertex, key) with the smallest key."""
        best_v, best_key = -1, INF
        key, in_queue = self.key, self.in_queue
        for v in range(self.n):
            if in_queue[v] and (best_v == -1 or key[v] < best_key):
                best_v, best_key = v, key[v]
        if best_v == -1:
            raise IndexError("extract_min from an empty priority queue")
        self.in_queue[best_v] = False
        self.size -= 1
        return best_v, best_key


class MinHeap:
    """Binary min-heap of vertices with a position map for decrease_key.

    heap[i]  = vertex stored at heap index i
    key[v]   = priority of vertex v
    pos[v]   = index of vertex v in `heap`, or -1 if v is not in the heap
    """

    def __init__(self, n):
        self.heap = []
        self.key = [INF] * n
        self.pos = [-1] * n

    def is_empty(self):
        return not self.heap

    def __len__(self):
        return len(self.heap)

    def __contains__(self, v):
        return self.pos[v] != -1

    # ----- internal helpers -------------------------------------------------
    def _swap(self, i, j):
        heap, pos = self.heap, self.pos
        heap[i], heap[j] = heap[j], heap[i]
        pos[heap[i]] = i
        pos[heap[j]] = j

    def _sift_up(self, i):  # O(log n)
        heap, key = self.heap, self.key
        while i > 0:
            parent = (i - 1) // 2
            if key[heap[i]] < key[heap[parent]]:
                self._swap(i, parent)
                i = parent
            else:
                break

    def _sift_down(self, i):  # O(log n)
        heap, key = self.heap, self.key
        n = len(heap)
        while True:
            left, right = 2 * i + 1, 2 * i + 2
            smallest = i
            if left < n and key[heap[left]] < key[heap[smallest]]:
                smallest = left
            if right < n and key[heap[right]] < key[heap[smallest]]:
                smallest = right
            if smallest == i:
                break
            self._swap(i, smallest)
            i = smallest

    # ----- public operations ------------------------------------------------
    def insert(self, v, key):  # O(log n)
        if self.pos[v] != -1:
            raise ValueError(f"Vertex {v} is already in the heap")
        self.key[v] = key
        self.heap.append(v)
        self.pos[v] = len(self.heap) - 1
        self._sift_up(self.pos[v])

    def decrease_key(self, v, new_key):  # O(log n)
        if self.pos[v] == -1:
            raise ValueError(f"Vertex {v} is not in the heap")
        if new_key > self.key[v]:
            raise ValueError("New key is larger than the current key")
        self.key[v] = new_key
        self._sift_up(self.pos[v])

    def extract_min(self):  # O(log n)
        """Remove and return (vertex, key) with the smallest key."""
        if not self.heap:
            raise IndexError("extract_min from an empty heap")
        root = self.heap[0]
        last = self.heap.pop()
        self.pos[root] = -1
        if self.heap:
            self.heap[0] = last
            self.pos[last] = 0
            self._sift_down(0)
        return root, self.key[root]
