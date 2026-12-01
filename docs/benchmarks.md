# Benchmarks

This page covers crystals. For molecules, see [Molecules → Performance](molecules.md#performance).

## Method

All numbers on this page come from one run of `benchmarks/bench.py`, with the raw
results in `benchmarks/results/crystals-apex.json`. Setup:

| | |
|---|---|
| CPU | Intel Core i9-13900KF (8 P + 16 E cores, 32 threads) |
| OS | Rocky Linux 9 |
| Software | Python 3.12.13, NumPy 2.5.5, pymatgen 2026.10.24, atommatch 0.1.0 (commit e9dd285) |
| Reference | pymatgen `StructureMatcher()` with default settings, and `StructureMatcher(attempt_supercell=True)` |

Inputs:

- Every input comes from a fixed random seed.
- A *disguised copy* has a random unimodular basis change, a rotation, a site
  permutation and an origin shift.
- *Noise σ* moves every site a uniform random distance between 0 and σ Å, in a random
  direction (the same as pymatgen's `Structure.perturb`).

Timing:

- pymatgen caches the primitive cell of every structure it has already seen, and
  copies hit the cache too. So each pymatgen time is one call on a pair it has
  **not** seen before (fresh copies on both sides), and the reported value is the
  median over 7 such pairs (3 for the 448-atom case), after a warm-up call.
- The *cached* column repeats a call on a pair pymatgen has already seen. That is
  its best case: comparing the same structures again.
- atommatch keeps no state between calls. Its times are medians of repeated calls
  after a warm-up.
- All times include reading the pymatgen objects. Pairwise `fit` is
  single-threaded in both tools.

## Pairwise `fit`

| Case | pymatgen | pymatgen, `attempt_supercell` | pymatgen, cached | atommatch | Speedup (uncached) | Verdicts (pmg / supercell / atommatch) |
|---|---:|---:|---:|---:|---:|:-:|
| Rocksalt, conventional (8 atoms) | 3.56 ms | 3.50 ms | 0.51 ms | 27 µs | 130× | ✓ ✓ ✓ |
| Corundum, conventional (30 atoms) | 3.44 ms | 4.48 ms | 0.65 ms | 59 µs | 58× | ✗ ✓ ✓ |
| Spinel, primitive (14 atoms) | 2.17 ms | 2.20 ms | 0.84 ms | 32 µs | 67× | ✓ ✓ ✓ |
| Spinel, conventional (56 atoms) | 5.97 ms | 6.77 ms | 1.31 ms | 92 µs | 65× | ✓ ✓ ✓ |
| Spinel 2×2×2 (448 atoms) | 263 ms | 271 ms | 8.7 ms | 0.92 ms | 287× | ✗ ✓ ✓ |
| Random Li₂O (12 atoms) | 2.42 ms | 2.32 ms | 0.88 ms | 30 µs | 80× | ✓ ✓ ✓ |
| Random Li₂O (24 atoms) | 3.32 ms | 3.39 ms | 1.38 ms | 48 µs | 69× | ✓ ✓ ✓ |

Notes:

- **Verdicts.** Where the default pymatgen verdict differs (✗), the noisy
  conventional cell kept its full size in pymatgen's primitive-cell step. With
  `attempt_supercell=True`, pymatgen matches the same cases as atommatch (see
  [Relation to pymatgen](pymatgen.md)).
- **Cached pymatgen.** Against pymatgen's cached time, the speedup is 10–29×.
- **Small structures.** Here atommatch's time is mostly reading the pymatgen object.
  Pass ASE `Atoms` or raw arrays, or prepare structures once (see the
  [guide](guide.md#comparing-many-pairs-prepare-once)), when calling `fit` in a hot
  loop.

## Verdict agreement

Each row gives the fraction of pairs that pymatgen and atommatch each call a match,
and the fraction on which they agree. Copies have 2 % random strain. *Unrelated*
pairs are independent random structures with the same composition. Overall, 1,820
pairs, with no disagreement in any row.

| Pairs | n | pymatgen match | atommatch match | Agreement |
|---|---:|---:|---:|---:|
| Li₂O (6 atoms), noise 0.0 Å | 100 | 0.99 | 0.99 | 1.000 |
| Li₂O, noise 0.2 Å | 100 | 0.99 | 0.99 | 1.000 |
| Li₂O, noise 0.4 Å | 100 | 1.00 | 1.00 | 1.000 |
| Li₂O, noise 0.6 Å | 100 | 1.00 | 1.00 | 1.000 |
| Li₂O, noise 0.8 Å | 100 | 0.91 | 0.91 | 1.000 |
| Li₂O, unrelated | 100 | 0.00 | 0.00 | 1.000 |
| Si₄, NaCl, SrTiO₃, LiFePO₄, Li–La–Zr–O: copies, noise 0.1 Å | 5 × 50 | 1.00 | 1.00 | 1.000 |
| the same five compositions, unrelated | 5 × 50 | 0.00 | 0.00 | 1.000 |
| primitive cell vs disguised supercell (×2, ×4, ×8, √2 rotated, ×3), noise 0 | 50 | 1.00 | 1.00 | 1.000 |
| the same, noise 0.05 Å | 50 | 1.00 | 1.00 | 1.000 |
| supercells of unrelated structures | 20 | 0.00 | 0.00 | 1.000 |
| one site moved by 0.2–0.4 × (V/N)^(1/3), near `stol` = 0.3 | 200 | 0.78 | 0.78 | 1.000 |

How the rows were built:

- **Supercell rows.** These were also compared with pymatgen using
  `attempt_supercell=True`, which gives the same verdicts.
- **`stol` boundary row.** pymatgen's `max_dist` for these pairs spans 0.167–0.333,
  so many pairs lie close to the threshold. No pair was judged differently.
- **RMS values.** This run compares verdicts. In a separate check of `get_rms_dist`
  on pairs where both tools match, the relative difference is 2×10⁻¹⁴ without
  strain, and median 4×10⁻⁶, 7×10⁻⁵ and 3×10⁻⁴ at 0.5 %, 2 % and 5 % strain.
  pymatgen averages the two lattices and atommatch averages their metric tensors;
  the two averages differ at second order in the strain.

## Grouping vs pymatgen

`group_structures` on disguised copies with 0.05 Å noise (a quarter of N random
parents plus ten prototypes). Each pymatgen time is the median over three
independent sets it has not seen. Thread counts are set with `RAYON_NUM_THREADS`.

| N structures | pymatgen | atommatch, 1 thread | atommatch, 32 threads | Groups (both) | Speedup, 1 thread |
|---:|---:|---:|---:|---:|---:|
| 20 | 35 ms | 0.31 ms | 1.6 ms | 12 | 113× |
| 100 | 311 ms | 2.0 ms | 7.5 ms | 29 | 158× |

At these sizes the whole job takes about a millisecond, less than it costs to wake 32
threads, so one thread is faster. The speedup comes from the single-threaded
matching. Threads pay off on larger sets: 15× on 32 threads for 1,000 structures
(see [Ablation](#ablation)).

## Grouping at scale (N = 2000, 12-atom Li₂O)

From `benchmarks/scale.py` on the same machine (one run each, all threads,
including conversion from pymatgen):

| Scenario | Groups | Time |
|---|---:|---:|
| noisy snapshots of 50 parents (0.3 Å, 2 % strain) | 90 | 0.01 s |
| unrelated random structures | 2000 | 0.08 s |
| same lattice, random positions (worst case) | 2000 | 0.29 s |

Grouping compares each structure with every existing representative of the same
composition, so the cost grows as N × (number of groups). The worst case is many
distinct structures sharing one composition and lattice: about 2 million pairs in
0.29 s here.

## Reproducing

```bash
.venv/bin/python benchmarks/bench.py          # crystals; writes benchmarks/results/crystals-<host>.json
.venv/bin/python benchmarks/bench_mol.py      # molecules (needs rdkit)
.venv/bin/python benchmarks/scale.py          # grouping at N = 2000
.venv/bin/python benchmarks/bench.py --quick  # smoke test, fewer pairs
```

Each script refuses to start when the 1-minute load average is above one core, since
other jobs distort the timings; `--force` runs it anyway. The load at start is saved
with the results. pymatgen's reference verdicts, which are not timed, are computed in
parallel processes.

## Ablation

`benchmarks/ablation.py` measures what each optimisation contributes. It times fixed
workloads with everything on, with each optimisation switched off in turn, and with all
of them off. Switching one off replaces it with the plain version it speeds up; the
answers stay the same (`tests/test_ablation.py`, `src/ablation.rs`).

The switches exist only in a build with the `ablation` cargo feature, so normal builds
contain only the optimised code:

```bash
.venv/bin/maturin develop --release --features ablation
.venv/bin/python benchmarks/ablation.py
```

The script uses two benchmark-only hooks, which are not part of the public API:

- `atommatch._core._ablation_switches()` lists the switch names (empty in normal builds).
- `Matcher(..., _disable=[...])` and `MoleculeMatcher(..., _disable=[...])` switch off
  the named optimisations. Normal builds reject any name.

Results on the same machine (raw results in `benchmarks/results/ablation-apex.json`),
one thread. Each cell is the slowdown when that optimisation is switched off:

| Switched off | prepare noisy supercells | `fit`, matching copies | `fit`, unrelated | `get_rms_dist`, symmetric | group 1,000 unrelated |
|---|---:|---:|---:|---:|---:|
| own primitive-cell search (moyo instead) | 4.2× | 1.0× | 1.0× | 1.0× | 1.0× |
| lattice-vector cache | 1.0× | 1.11× | 1.35× | 1.02× | 1.38× |
| 2·`stol` screen | 1.0× | 3.4× | 23× | 5.4× | 25× |
| greedy assignment | 1.0× | 1.15× | 1.0× | 1.28× | 1.0× |
| exact rounding (minimum image) | 1.0× | 1.49× | 1.60× | 2.31× | 1.65× |
| symmetry pruning | 1.0× | 1.0× | 1.0× | 2.44× | 1.0× |
| **all of the above** | 4.2× | 3.8× | 24× | 24× | 26× |

| Switched off | 200 octanol conformers | 200 ibuprofen conformers |
|---|---:|---:|
| RMSD lower bounds | 9.3× | 1.36× |
| seed window in `fit` | 5.6× | 3.4× |
| **both** | 55× | 4.0× |

Every optimisation pays at least 10 % on some workload. Optimisations that gained
less than about 5 % everywhere have been removed (a successive-minima pre-check on
lattices, and neighbour windows in grouping).

Threads, all optimisations on, prepared structures: grouping 1,000 unrelated Li₂O
cells takes 1.24 s on one thread and 79 ms on 32 (15.6×); 1,000 noisy snapshots,
72 ms and 4.7 ms (15.1×).

## Profiling

`examples/profile.rs` times preparation, `fit`, the full RMS search and the lattice
search per pair, without Python overhead:

```bash
.venv/bin/python benchmarks/dump_pairs.py /tmp/pairs.txt
cargo run --release --no-default-features --example profile /tmp/pairs.txt
```
