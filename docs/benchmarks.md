# Benchmarks

This page covers crystals. For molecules, see [Molecules → Performance](molecules.md#performance).

Measured with `benchmarks/bench.py` and `benchmarks/scale.py` on 4 CPU cores,
against pymatgen `StructureMatcher()` with default settings. "Disguised" copies
have a random unimodular basis change, rotation, site permutation and origin
shift, plus noise. Timings include converting pymatgen objects.

## Pairwise `fit`

| Case | pymatgen | atommatch | Speedup |
|---|---:|---:|---:|
| Rocksalt (8 → 2 atoms) | 3.6 ms | 0.12 ms | 31× |
| Spinel (56 → 14 atoms) | 18.4 ms | 0.29 ms | 63× |
| Corundum (30 → 10 atoms) | 7.0 ms | 0.16 ms | 43× |
| Random Li₂O, 12 atoms | 4.0 ms | 0.08 ms | 48× |
| Random Li₂O, 24 atoms | 6.2 ms | 0.11 ms | 54× |
| Spinel 2×2×2 (448 → 14 atoms) | 762 ms | 2.3 ms | 336× |

For small structures, more than half of atommatch's time is reading the pymatgen
object. Pass ASE `Atoms` or raw arrays, or use an `Index`, when calling `fit` in
a hot loop.

## Verdict agreement

100 random 6-atom Li₂O pairs per row. Copies use noise σ and 2 % random strain;
"unrelated" pairs are independent random structures.

| Pairs | pymatgen match rate | Agreement | Speedup |
|---|---:|---:|---:|
| noise 0.0 Å | 1.00 | 1.00 | 102× |
| noise 0.2 Å | 0.99 | 1.00 | 105× |
| noise 0.4 Å | 1.00 | 1.00 | 102× |
| noise 0.6 Å | 0.99 | 1.00 | 103× |
| noise 0.8 Å | 0.94 | 1.00 | 100× |
| unrelated | 0.00 | 1.00 | 93× |

## Grouping vs pymatgen

| N structures | pymatgen | atommatch | Speedup |
|---:|---:|---:|---:|
| 20 | 0.12 s | 1.2 ms | 94× |
| 100 | 1.02 s | 3.4 ms | 299× |

The N = 20 group counts differ because of the pymatgen primitive-cell failure
described in [Differences from pymatgen](pymatgen.md).

## Grouping at scale (N = 2000, 12-atom Li₂O)

| Scenario | Groups | Time |
|---|---:|---:|
| noisy snapshots of 50 parents (0.3 Å, 2 % strain) | 96 | 0.12 s |
| unrelated random structures | 2000 | 1.45 s |
| same lattice, random positions (worst case) | 2000 | 4.2 s |

Grouping compares each structure with every existing representative of the same
composition, so the cost grows as N × (number of groups). The worst case is many
distinct structures sharing one composition and lattice, about 8 µs per pair.

## Profiling

`examples/profile.rs` times preparation, `fit`, the full RMS search and the
lattice search per pair, without Python overhead:

```bash
.venv/bin/python benchmarks/dump_pairs.py /tmp/pairs.txt
cargo run --release --no-default-features --example profile /tmp/pairs.txt
```
