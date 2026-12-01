# Benchmarks

Measured with `benchmarks/bench.py` on 4 CPU cores, against pymatgen
`StructureMatcher()` with default settings. "Disguised" copies have a random
unimodular basis change, rotation, site permutation and origin shift, plus noise.

## Pairwise `fit`

| Case | pymatgen | xtalmatch | Speedup |
|---|---:|---:|---:|
| Rocksalt (2 atoms) | 3.9 ms | 1.2 ms | 3× |
| Spinel (56 → 14 atoms) | 18.5 ms | 1.8 ms | 10× |
| Corundum (30 → 10 atoms) | 4.2 ms | 1.0 ms | 4× |
| Random Li₂O, 12 atoms | 4.0 ms | 0.25 ms | 16× |
| Random Li₂O, 24 atoms | 6.1 ms | 0.40 ms | 15× |
| Spinel 2×2×2 (112 atoms) | 939 ms | 10 ms | 90× |

## Verdict agreement

100 random 6-atom Li₂O pairs per row. Copies use noise σ and 2 % random strain;
"unrelated" pairs are independent random structures.

| Pairs | pymatgen match rate | Agreement | Speedup |
|---|---:|---:|---:|
| noise 0.0 Å | 1.00 | 1.00 | 38× |
| noise 0.2 Å | 0.99 | 1.00 | 39× |
| noise 0.4 Å | 1.00 | 1.00 | 37× |
| noise 0.6 Å | 0.99 | 1.00 | 41× |
| noise 0.8 Å | 0.95 | 1.00 | 36× |
| unrelated | 0.00 | 1.00 | 33× |

## Grouping

| N structures | pymatgen | xtalmatch | Speedup |
|---:|---:|---:|---:|
| 20 | 0.14 s | 8 ms | 18× |
| 100 | 1.04 s | 10 ms | 100× |

The N = 20 group counts differ (13 vs 12) because of the pymatgen primitive-cell
failure described in [Differences from pymatgen](pymatgen.md).
