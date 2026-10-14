# SC2001 Project 2: Dijkstra's Algorithm

This project has two implementations of Dijkstra's single-source shortest path algorithm. It compares their running times theoretically and empirically.

| Part | Graph representation | Priority queue | File |
|------|----------------------|----------------|------|
| (a) | Adjacency matrix | Array (linear-scan extract-min) | `dijkstra_matrix.py` |
| (b) | Array of adjacency lists | Minimizing binary heap with decrease-key | `dijkstra_heap.py` |

## Files

| File | Purpose |
|------|---------|
| `graph.py` | `Graph` class (edge list), conversion to an adjacency matrix or adjacency lists, and a random graph generator |
| `priority_queues.py` | `ArrayPriorityQueue` (part a) and `MinHeap` (part b), both written from scratch |
| `dijkstra_matrix.py` | Part (a) implementation |
| `dijkstra_heap.py` | Part (b) implementation, plus `reconstruct_path` |
| `experiments.py` | Empirical analysis: times both versions, writes CSVs, plots and a summary to `results/` |
| `main.py` | Demo on a small example graph, plus a check on random graphs |
| `test_dijkstra.py` | Unit tests, including a check of both versions against Bellman-Ford |

## Running it in VS Code

1. Open the `Project 2` folder in VS Code (**File → Open Folder…**).
2. Pick an interpreter with **Cmd+Shift+P → Python: Select Interpreter**.
3. Install the one dependency:
   ```bash
   pip install -r requirements.txt
   ```
4. Open the **Run and Debug** panel (Cmd+Shift+D). Choose one of these configurations:
   - **Demo (main.py)**
   - **Experiments - quick**: smaller graphs, takes about 10 seconds
   - **Experiments - full**: the sizes used for the report, takes about 1 minute
   - **Unit tests**

The same commands from a terminal:

```bash
python main.py
```
```bash
python experiments.py
```
```bash
python experiments.py --quick
```
```bash
python -m unittest -v
```

`experiments.py` options: `--trials N` sets the number of random graphs averaged per data point, `--seed S` and `--out DIR`.

## Experimental setup

- Graphs are random, directed, and simple (no self-loops or parallel edges). Weights are integers between 1 and 100.
- A random spanning tree rooted at vertex 0 is added first. Every vertex is then reachable from the source, so Dijkstra always extracts all |V| vertices.
- Both algorithms run on the **same** graphs. Only the Dijkstra call is timed (`time.perf_counter`, with garbage collection off). Building the matrix or adjacency lists is not timed.
- Each data point is the average over 3 random graphs.
- The script fits a constant `c` by least squares for each theoretical model (`c·|V|²` for part a, `c·(|V|+|E|)·log₂|V|` for part b). It then plots the measured time divided by `c·model`. A line that stays flat at 1 means the measurements follow the theory.

| Experiment | Varies | Purpose |
|---|---|---|
| `vary_V_sparse` | \|V\| = 400 to 4000, with \|E\| = 5\|V\| | Sparse graphs |
| `vary_V_dense` | \|V\| = 100 to 1000, with \|E\| = \|V\|(\|V\|−1) (complete graphs) | Dense graphs |
| `vary_E` | \|V\| = 1000 fixed, \|E\| = \|V\|−1 up to \|V\|(\|V\|−1) | Effect of \|E\| alone, and the crossover point |

## Theoretical analysis

### (a) Adjacency matrix and array priority queue

| Step | Cost |
|---|---|
| Initialise `d`, `pi`, `S` and insert \|V\| vertices into the array | O(\|V\|) |
| \|V\| extract-min operations. Each scans the whole array | \|V\| · O(\|V\|) = O(\|V\|²) |
| For each extracted `u`, scan all of row `u` in the matrix | \|V\| · O(\|V\|) = O(\|V\|²) |
| At most \|E\| successful relaxations, each an O(1) decrease-key | O(\|E\|) |
| **Total** | **O(\|V\|² + \|E\|) = Θ(\|V\|²)** (because \|E\| ≤ \|V\|²) |

Best, average and worst cases are all Θ(|V|²). The full row is scanned whether or not an edge exists, so the cost barely depends on |E|.

### (b) Adjacency lists and min-heap priority queue

| Step | Cost |
|---|---|
| Initialise and insert \|V\| vertices into the heap | O(\|V\| log \|V\|) |
| \|V\| extract-min operations, each O(log \|V\|) | O(\|V\| log \|V\|) |
| Each adjacency list is scanned once in total | O(\|V\| + \|E\|) |
| At most \|E\| decrease-key operations, each O(log \|V\|) | O(\|E\| log \|V\|) |
| **Total** | **O((\|V\| + \|E\|) log \|V\|)** |

- Sparse graph (|E| = O(|V|)): O(|V| log |V|)
- Complete graph (|E| = Θ(|V|²)): O(|V|² log |V|)

## (c) Comparison

| Graph | (a) matrix + array | (b) lists + heap | Better |
|---|---|---|---|
| Sparse, \|E\| = O(\|V\|) | O(\|V\|²) | O(\|V\| log \|V\|) | **(b)** |
| \|E\| = o(\|V\|² / log \|V\|) | O(\|V\|²) | o(\|V\|²) | **(b)** |
| Dense, \|E\| = Θ(\|V\|²) | O(\|V\|²) | O(\|V\|² log \|V\|) | **(a)** |

In theory, (b) is better when |E| < |V|² / log |V| and (a) is better on dense graphs.

Other points to consider for the comparison:

- **Memory.** The matrix always needs Θ(|V|²) space. Adjacency lists need Θ(|V| + |E|). For a large sparse graph, such as a road network with millions of vertices, a matrix is not feasible at all.
- **Constant factors.** (a) does very simple work per step: index into an array and compare. (b) does heap bookkeeping, updating positions and swapping. This makes (b) more expensive per operation, which moves the crossover toward slightly lower densities than the asymptotic bound suggests.
- **Worst case versus typical case for (b).** The O(|E| log |V|) term assumes every edge relaxation triggers a decrease-key. On random graphs most relaxations fail, so (b) usually runs close to O(|E| + |V| log |V|). That is why (b) stays competitive at fairly high densities.
- **Edge lookup.** A matrix answers "is there an edge (u, v)?" in O(1). This is useful if the graph is used for other things besides Dijkstra.

### Empirical results

These are from one full run (`results/summary.txt`). Exact times depend on the machine.

- **Sparse graphs:** (b) is far faster, about 55× at |V| = 4000. Both ratio curves are flat at about 1, which confirms Θ(|V|²) for (a) and Θ((|V|+|E|) log |V|) for (b).
- **Complete graphs:** (b) wins at small |V|, where its overhead is small. (a) wins from about |V| = 500, and the gap grows as |V| increases because of the extra log |V| factor.
- **Fixed |V| = 1000, varying |E|:** the time for (a) is almost flat. It rises about 20% from the O(|E|) relaxation term. The time for (b) grows linearly in |E|. The curves cross at a density of about 0.6–0.7 (|E| ≈ 650,000). Below that, (b) is better. Above it, (a) is better.

**Conclusion:** use (b), adjacency lists with a min-heap, for sparse and moderately dense graphs, which covers most real-world graphs. Use (a), an adjacency matrix with an array, only when the graph is dense or nearly complete, or when the graph is already stored as a matrix.
