# Differences from pymatgen

atommatch has its own semantics. It is not a bit-for-bit port of
`StructureMatcher`. On ordinary cases the verdicts agree (see
[Benchmarks](benchmarks.md)), and RMS values agree to about 1e-15 when both match.

| | pymatgen `StructureMatcher` | atommatch |
|---|---|---|
| Supercells | `attempt_supercell=True` option | primitive reduction only; primitive cells must have equal species counts |
| Primitive cell | `get_primitive_structure` (fixed tolerance) | own pure-translation search, no refinement; tolerance tied to `stol` by default; moyo as fallback |
| Distance metric | average lattice | average metric tensor |
| Reflections | allowed | allowed |
| Species comparison | `ElementComparator` and others, oxidation states | atomic number only |
| Disorder | supported | not supported |
| Mappings / transformations | `get_mapping`, `get_transformation` | not yet |

!!! note "Noisy conventional cells"
    pymatgen's `get_primitive_structure` often fails on slightly perturbed
    conventional cells (e.g. spinel with 0.05 Å noise stays 56 atoms instead of
    14), so `fit` returns `False` unless `attempt_supercell=True`. atommatch
    finds the primitive cell in these cases and matches them.
