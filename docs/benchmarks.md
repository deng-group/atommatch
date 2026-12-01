# Benchmarks

This page covers crystals. For molecules, see [Molecules → Performance](molecules.md#performance).

Measured with `benchmarks/bench.py` and `benchmarks/scale.py` on an Intel i9-13900KF (32 threads),
against pymatgen `StructureMatcher()` with default settings. "Disguised" copies
have a random unimodular basis change, rotation, site permutation and origin
shift, plus noise. Timings include converting pymatgen objects.

## Pairwise `fit`

| Case | pymatgen | atommatch | Speedup |
|---|---:|---:|---:|
| Rocksalt (8 → 2 atoms) | 1.26 ms | 0.21 ms | 6× |
| Spinel (56 → 14 atoms) | 6.03 ms | 0.14 ms | 43× |
| Corundum (30 → 10 atoms) | 2.35 ms | 0.08 ms | 30× |
| Random Li₂O, 12 atoms | 1.40 ms | 0.04 ms | 38× |
| Random Li₂O, 24 atoms | 1.95 ms | 0.05 ms | 37× |
| Spinel 2×2×2 (448 → 14 atoms) | 262 ms | 1.03 ms | 255× |

For small structures, more than half of atommatch's time is reading the pymatgen
object (rocksalt, at 2 atoms per primitive cell, is almost all overhead).

Pairwise speedups are lower here than on slow, low-power CPUs: pymatgen is
single-threaded Python and gains more from a fast core. Pass ASE `Atoms` or raw arrays, or use an `Index`, when calling `fit` in
a hot loop.

## Verdict agreement

100 random 6-atom Li₂O pairs per row. Copies use noise σ and 2 % random strain;
"unrelated" pairs are independent random structures.

| Pairs | pymatgen match rate | Agreement | Speedup |
|---|---:|---:|---:|
| noise 0.0 Å | 1.00 | 1.00 | 77× |
| noise 0.2 Å | 0.99 | 1.00 | 81× |
| noise 0.4 Å | 1.00 | 1.00 | 76× |
| noise 0.6 Å | 0.99 | 1.00 | 79× |
| noise 0.8 Å | 0.95 | 1.00 | 78× |
| unrelated | 0.00 | 1.00 | 74× |

## Grouping vs pymatgen

| N structures | pymatgen | atommatch | Speedup |
|---:|---:|---:|---:|
| 20 | 0.04 s | 0.8 ms | 49× |
| 100 | 0.32 s | 2.3 ms | 139× |

The N = 20 group counts differ because the two choose the primitive-cell tolerance
differently for noisy conventional cells (see [Relation to pymatgen](pymatgen.md)).

## Grouping at scale (N = 2000, 12-atom Li₂O)

| Scenario | Groups | Time |
|---|---:|---:|
| noisy snapshots of 50 parents (0.3 Å, 2 % strain) | 96 | 0.04 s |
| unrelated random structures | 2000 | 0.12 s |
| same lattice, random positions (worst case) | 2000 | 0.28 s |

Grouping compares each structure with every existing representative of the same
composition, so the cost grows as N × (number of groups). The worst case is many
distinct structures sharing one composition and lattice: about 2 million pairs
in 0.28 s here.

## Profiling

`examples/profile.rs` times preparation, `fit`, the full RMS search and the
lattice search per pair, without Python overhead:

```bash
.venv/bin/python benchmarks/dump_pairs.py /tmp/pairs.txt
cargo run --release --no-default-features --example profile /tmp/pairs.txt
```
