# SCORR

**Structure and Cost-guided Optimization of Removal and Restoration** is a population-based search algorithm for budget-constrained network dismantling. Given an undirected graph, node costs and a budget, SCORR selects nodes to remove so that the largest connected component (LCC) of the remaining graph is as small as possible.

This repository accompanies *Bidirectional structural feedback between node removal and restoration for budget-constrained network dismantling* by Jie Zhang, Yatai Ji, Tao Wang, Rui Wang, Xin Lu and Hua He.

[Installation](#installation) · [Quick checks](#quick-checks) · [Repository layout](#repository-layout) · [Algorithm](#algorithm) · [Experiments](#experiments) · [License](#license)

## Installation

Use Linux, Bash and Python 3.12. From a fresh checkout:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./run.sh data
```

No compiler is needed to check the supplied results or redraw figures. To run the solvers, use `g++` with C++17 support for SCORR and C++20 for AT-ILS. Native GNDR also uses Boost Graph and Program_options. On Debian or Ubuntu:

```bash
sudo apt-get install g++ libboost-graph-dev libboost-program-options-dev
./run.sh smoke
```

`smoke` runs a one-second search on a 64-node graph. The first invocation also compiles the native kernels.

## Quick checks

These commands use the included experimental records. They do not start new timed searches.

```bash
./run.sh verify
./run.sh tables --output reruns/reference
./run.sh plots  --output reruns/reference
```

`verify` recomputes costs and LCC sizes from the removal sets. The expected comparison is `SCORR vs best available baseline (W/T/L): 103/20/21`. The other two commands regenerate Tables 2-4 and the 14 experimental figures in Sections 5.3-5.5 and Appendices C-E.

The figures use Times New Roman. To match the original typography, install the font or set `SCORR_FONTS` to a directory containing its regular, italic and bold TrueType files. Otherwise, the scripts use Liberation Serif or STIXGeneral.

## Repository layout

```text
scorr/
  algorithm/              Single-instance solver and search operators
    native/               C++ connectivity, restoration and BFS kernels
data/
  networks/               24 benchmark graphs
  costs/                  Fixed node costs for the benchmarks
  transport/              Transport graphs, passenger counts, coordinates and maps
baseline/                 Baseline implementations and recorded removal orders
experiment_jobs/
  baseline_comparison/    Sections 5.2-5.3 and Appendix C
  ablation/               Section 5.4
  transport/              Section 5.5 and Appendix D
  sensitivity/            Appendix E
run.sh                    Command line entry point
```

Each experiment contains `run.py`, `summarize.py`, `plot.py` and `results/`. The [data guide](data/README.md) lists the networks, costs and file formats. Run `./run.sh help` for a command overview.

## Algorithm

### Run SCORR on your own graph

```python
import networkx as nx
from scorr.algorithm import solve

graph = nx.path_graph(12)
result = solve(graph, costs=[1] * 12, budget=2, seconds=1, seed=0)
print(result["removed_nodes"], result["actual_cost"], result["LCC"])
```

Use a simple undirected graph with nodes numbered `0` through `N-1`. `costs[i]` is the nonnegative cost of removing node `i`, and `budget` is an absolute cost limit. Call `solve()` from the main thread. The defaults are `variant="F"`, `beta=1`, `gamma=1`, `alpha_max=0.3` and `seconds=600`.

### How a search move works

Starting from an elite removal set `S`, SCORR proposes additional removals `A` and selects nodes `R` from `S` to restore. Local refinement uses the connections formed by partial restoration to revise `A` and reconsider the final restoration. The resulting candidate is `(S ∪ A) − R`.

| Module | Responsibility |
| --- | --- |
| [solver.py](scorr/algorithm/solver.py) | `solve()` validates inputs, sets the time limit and returns the best feasible solution. |
| [budget.py](scorr/algorithm/budget.py) | Checks feasibility for unit and heterogeneous costs. |
| [initialization.py](scorr/algorithm/initialization.py) | Combines a degree-to-cost ranking with random permutations to build the initial population. |
| [search.py](scorr/algorithm/search.py) | `active_search()` selects parents. `Search.step()` coordinates removal, restoration and refinement. |
| [selection.py](scorr/algorithm/selection.py) | Chooses the scale of a move and samples candidates using structural scores. |
| [restoration.py](scorr/algorithm/restoration.py) | Selects previously removed nodes to restore within the budget. |
| [refinement.py](scorr/algorithm/refinement.py) | Reassesses removals and restorations after partial reconnection. |
| [evaluator.py](scorr/algorithm/evaluator.py) | Calls the [C++ kernels](scorr/algorithm/native/) to evaluate candidate sets. |
| [state.py](scorr/algorithm/state.py) | Tracks changes from parent solutions, detects duplicates and maintains the elite pool. |
| [history.py](scorr/algorithm/history.py) | Stores evaluations and iteration traces. |
| [audit.py](scorr/algorithm/audit.py) | Rechecks the final solution and extracts improvements. |

[batch.py](scorr/batch.py) runs experiments, [report.py](scorr/report.py) checks solutions and trajectories, and [tables.py](scorr/tables.py) aggregates scores. `./run.sh check` runs the [fixed-round regression tests](scorr/check.py). For experiments with modified solver code, pass `--allow-modified` and use a fresh output directory.

## Experiments

Use `--output` when solving and pass the **same directory** to `--input` when summarizing or plotting. Without `--input`, analysis commands read the included results. Timed runs can reach different endpoints on different machines.

Try a small run first:

```bash
./run.sh main --network arenas-meta --cost random_uniform --ratio 0.10 \
    --seeds 0-1 --seconds 3 --output reruns/example
./run.sh table-main --input reruns/example --output reruns/example
```

This writes a per-instance summary. The complete tables and figures require the corresponding experiment design. The commands below use the full 600-second limit per timed run. Add `--list` to a solver command to inspect its tasks first.

### Sections 5.2 and 5.3: baseline comparison

The 24 networks, three cost models and two budgets give 144 instances. SCORR and AT-ILS use seeds 0-4 with matched initial solutions. The comparison uses the unrounded mean LCC for each instance.

```bash
./run.sh main   --seeds 0-4 --output reruns/study
./run.sh AT-ILS --seeds 0-4 --output reruns/study
./run.sh baselines
./run.sh table-main --input reruns/study --output reruns/study
./run.sh plot-main  --input reruns/study --output reruns/study
```

Figures 3-5 and C.1-C.3 show the mean and min-max range across seeds. The upper-right corner of the green region marks the first time the SCORR mean reaches its final value.

External baseline comparisons use the supplied records by default. `GND`, `GNDR`, `EGND` and `FINDER` replay stored orders or sets. To replace the first three with new runs at the recorded LCC targets, run the following **before** analysis. FINDER supports replay only.

```bash
./run.sh GND  --native --output reruns/study
./run.sh GNDR --native --output reruns/study
./run.sh EGND --native --output reruns/study
./run.sh FINDER
```

### Section 5.4: ablation

Each variant removes one component: guided initialization (`I`), multi-scale removal (`A`), structural scoring (`B`), dynamic rescoring (`C`) or local refinement (`D`). Figure 6 aligns the five runs by iteration. Keep the main SCORR runs from the preceding section in the same directory.

```bash
./run.sh ablation --seeds 0-4 --output reruns/study
./run.sh table-ablation --input reruns/study --output reruns/study
./run.sh plot-ablation  --input reruns/study --output reruns/study
```

To run only one variant, add `--variant I`, `A`, `B`, `C` or `D`.

### Section 5.5: transport networks

The London Underground and aviation networks use passenger volume as removal cost. Figures 8, 9, D.1 and D.2 show seed 0 for SCORR and AT-ILS. Figure 10 compares SCORR's five-run mean and sample standard deviation with deterministic Cost-only selection.

```bash
./run.sh transport --seeds 0-4 --output reruns/study
./run.sh FINDER --transport
./run.sh table-transport --input reruns/study --output reruns/study
./run.sh plot-transport  --input reruns/study --output reruns/study
```

For native GND, GNDR or EGND results on these networks, add `--transport` to the corresponding native command before plotting.

### Appendix E: sensitivity

Vary one parameter at a time. The default point uses the 144 SCORR runs with seed 0 from the main comparison. Only the ten other settings are solved here.

```bash
./run.sh sensitivity --seed 0 --output reruns/study
./run.sh table-sensitivity --input reruns/study --output reruns/study
./run.sh plot-sensitivity  --input reruns/study --output reruns/study
```

### Combined run

As an alternative to the separate solver commands, use a fresh directory for the 5,040 main and ablation runs plus 1,440 sensitivity runs. Omit `--include-sensitivity` for Sections 5.2-5.4 alone. To resume an interrupted batch, repeat the same `multiseed` command with `--resume`.

```bash
./run.sh multiseed --include-sensitivity --output reruns/batch
./run.sh transport --seeds 0-4 --output reruns/batch
./run.sh tables --input reruns/batch --output reruns/batch
./run.sh plots  --input reruns/batch --output reruns/batch
```

## License

The [MIT License](LICENSE) applies only to original SCORR software and documentation.
