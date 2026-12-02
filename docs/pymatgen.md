# Relation to pymatgen

atommatch builds on pymatgen's `StructureMatcher` (S. P. Ong et al., *Comput. Mater. Sci.* **68**, 314 (2013)), the reference
implementation of crystal structure matching. The lattice search, the default
tolerances (`ltol`, `stol`, `angle_tol`) and the distance units all follow it, and
pymatgen is the reference in our tests and benchmarks. In our tests the verdicts
agree (see [Benchmarks](benchmarks.md)). Without lattice strain the RMS displacements agree to about 10⁻¹⁴. With strain they differ slightly (about 10⁻⁴ relative at 2 % strain), because pymatgen averages the two lattices and atommatch averages their metric tensors.

atommatch is not a port, though. It handles a narrower set of cases so that it can
be fast in high-throughput loops. pymatgen handles far more (oxidation states,
disorder, custom comparators, mappings and transformations) and is the better choice
whenever you need those, or when speed is not the bottleneck.

| | pymatgen `StructureMatcher` | atommatch |
|---|---|---|
| Supercells | primitive reduction; `attempt_supercell=True` option | primitive reduction; `attempt_supercell=True` option (same cells give the same verdict and RMS) |
| Primitive cell | `get_primitive_structure` (fixed tolerance) | own pure-translation search, no refinement; tolerance tied to `stol` by default; moyo as fallback |
| Distance metric | average lattice | average metric tensor |
| Reflections | allowed | allowed |
| Species comparison | `ElementComparator` and others, oxidation states | atomic number, or none (`ignore_species=True`, like `FrameworkComparator`; the primitive cell is then the framework's) |
| Disorder | supported | only as the reference of `get_occupation` (decorations of a partially occupied structure) |
| Mappings / transformations | `get_mapping(superset, subset)`: superset index of each subset site; `get_transformation` (needs `primitive_cell=False`) | `get_mapping(a, b)`: index in `b` of each site of `a` (the inverse of pymatgen's for equal sizes); `get_transformation` returns supercell matrix, rotation, translation and mapping, always on the input cells. Subsets: `get_occupation` maps a structure with vacancies, substitutions and interstitials onto a reference (pymatgen: `allow_subset=True`, vacancies only; same mappings in our tests) |

!!! note "Noisy conventional cells"
    The two choose the primitive-cell tolerance differently. pymatgen uses a fixed
    tolerance; atommatch ties it to `stol`. For a conventional cell with added noise
    (for example spinel with 0.05 Å noise), pymatgen's default keeps the 56-atom cell
    while atommatch reduces it to 14 atoms. The verdicts then differ, unless both are
    run with `attempt_supercell=True`. This is why a few benchmark rows show
    different verdicts. With `attempt_supercell=True` on both sides the verdicts agree
    in our tests; the RMS can still differ, because a reduced cell averages out part
    of the noise. With `primitive_cell=False` as well, both compare the same cells and
    the RMS agrees to about 10⁻¹⁰.
