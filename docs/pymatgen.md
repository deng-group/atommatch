# Relation to pymatgen

atommatch builds on pymatgen's `StructureMatcher` (S. P. Ong et al., *Comput. Mater. Sci.* **68**, 314 (2013)), the reference
implementation of crystal structure matching. The lattice search, the averaged
lattice, the default tolerances (`ltol`, `stol`, `angle_tol`) and the distance units
all follow it, and pymatgen is the reference in our tests and benchmarks. On
ordinary cases the verdicts agree (see [Benchmarks](benchmarks.md)), and RMS values
agree to about 1e-15 when both match.

atommatch is not a port, though. It handles a narrower set of cases so that it can
be fast in high-throughput loops. pymatgen handles far more (oxidation states,
disorder, custom comparators, mappings and transformations) and is the better choice
whenever you need those, or when speed is not the bottleneck.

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
    The two choose the primitive-cell tolerance differently. pymatgen uses a fixed
    tolerance; atommatch ties it to `stol`. For a conventional cell with added noise
    (for example spinel with 0.05 Å noise), pymatgen's default keeps the 56-atom cell
    while atommatch reduces it to 14 atoms. The verdicts then differ, unless pymatgen
    is run with `attempt_supercell=True`. This is why a few benchmark rows show
    different verdicts.
