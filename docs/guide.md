# User guide

## Input structures

Every function takes any of:

=== "pymatgen"
    ```python
    from pymatgen.core import Structure
    s = Structure.from_file("POSCAR")
    ```
=== "ASE"
    ```python
    from ase.io import read
    s = read("POSCAR")
    ```
=== "Raw arrays"
    ```python
    lattice = [[5.64, 0, 0], [0, 5.64, 0], [0, 0, 5.64]]   # vectors as rows, Å
    frac = [[0, 0, 0], [0.5, 0.5, 0.5]]
    numbers = [11, 17]                                     # atomic numbers
    s = (lattice, frac, numbers)
    ```

Inputs can be mixed in one call. Disordered (partial-occupancy) structures are rejected.

## Tolerances

```python
m = atommatch.Matcher(ltol=0.2, stol=0.3, angle_tol=5.0,
                      primitive_cell=True, scale=True, symprec=None,
                      ignore_species=False, attempt_supercell=False)
```

| Parameter | Meaning |
|---|---|
| `ltol` | lattice-vector lengths may differ by this fraction |
| `stol` | every site must lie within `stol × (V/N)^(1/3)` of its partner |
| `angle_tol` | lattice angles may differ by this many degrees |
| `primitive_cell` | reduce to the primitive cell first (handles supercells) |
| `scale` | normalise volume per atom (ignore uniform expansion) |
| `symprec` | Å tolerance for finding the primitive cell; `None` (default) uses `0.5 × stol × (V/N)^(1/3)`, so a noisy supercell reduces whenever it would match its primitive cell |
| `ignore_species` | compare frameworks only (see below) |
| `attempt_supercell` | also match cells whose sizes differ by an integer factor (see below) |

Defaults equal pymatgen's `StructureMatcher` defaults. For relaxed-structure
de-duplication a tighter `stol` (0.1–0.2) is often more appropriate.

### Framework matching

Atoms are only ever paired with atoms of the same element, so by default a structure
with two elements exchanged (an antisite, or a different ordering on the same sites)
does not match. With `ignore_species=True` all atoms count as one element and only the
framework is compared, like pymatgen's `FrameworkComparator`:

```python
m = atommatch.Matcher(ignore_species=True)
m.fit(spinel, spinel_with_antisite)     # True: same framework
m.fit(rocksalt, zincblende)             # False: different frameworks
```

Species are dropped before the primitive cell is found, so the primitive cell is the
framework's own (rock salt, for example, becomes simple cubic with one atom). Prepared
handles then report the composition as `[(0, n)]`.

### Supercells

A supercell matches its primitive cell by default, because both are reduced to the
primitive cell first. That fails when the supercell no longer reduces: when its atoms
are displaced by more than `symprec`, or it is a superstructure, the reduced cells differ in size
and are not compared at all. With `attempt_supercell=True`, cells whose compositions
are `k` times apart are compared too: the larger one against every supercell of the
smaller one with `k` times its volume, like pymatgen's `attempt_supercell`.

```python
m = atommatch.Matcher(attempt_supercell=True)
m.fit(primitive, distorted_2x2x1)       # True if within stol
```

Grouping and `Index` then compare structures with the same composition per formula
unit (Li₂O with Li₄O₂), not only the same composition. Supercell comparisons try more
lattices, so they are slower than comparisons of equal cells; comparisons of equal
cells are unaffected.

## Pairwise comparison

```python
m.fit(a, b)            # True / False; stops at the first valid match
m.get_rms_dist(a, b)   # (rms, max_dist) of the best match, or None
```

Distances are in units of the mean atomic spacing `(V/N)^(1/3)`, like pymatgen.

## Mappings and transformations

`fit` and `get_rms_dist` say whether and how well two structures match.
`get_transformation` also says how: which site of `b` each site of `a` sits on, and
the supercell, rotation and translation that take `b` onto `a`.

```python
tr = m.get_transformation(a, b)   # None if they do not match
tr.mapping                        # tr.mapping[i]: site of b matched to site i of a
tr.supercell_matrix               # S: b.make_supercell(S) has a's cell
tr.rotation                       # R: a.lattice.matrix ≈ S @ b.lattice.matrix @ R.T
tr.translation                    # t: a.frac_coords[i] ≈ (b.frac_coords[mapping[i]] + n) @ inv(S) + t  (mod 1)
tr.rms, tr.max_dist               # as get_rms_dist
m.get_mapping(a, b)               # just the mapping
```

`a` may be a supercell of `b` (each site of `b` then appears `len(a) / len(b)` times
in the mapping), but not the other way round. The lowest-RMS match is returned. With
`ignore_species=True`, sites of different elements may be mapped onto each other.

The mapping refers to the input sites, so the transformation is computed on the cells
as given, without primitive reduction (pymatgen's `get_transformation` requires
`primitive_cell=False` for the same reason). It therefore compares more atoms and is
slower than `fit`, and for a noisy supercell that matches only after its reduction
averages out the noise, `fit` can be True while `get_transformation` returns None.

## Defects and disorder

`get_occupation(structure, reference)` places the sites of a reference (an ideal
parent, or a disordered structure) in a structure and reports which atom sits on
each. Atom counts need not agree, so it finds vacancies, substitutions and
interstitials:

```python
occ = m.get_occupation(defect_supercell, parent)   # None if the lattices do not fit
occ.occupation      # per ideal site: atomic number of its atom, 0 if empty
occ.site_index      # per ideal site: the reference site it is an image of
occ.site_coords     # per ideal site: fractional coordinates in the structure's cell
occ.mapping         # per atom: its ideal site, -1 for an interstitial
occ.distances       # per atom: distance from its site in Å (NaN for interstitials)
occ.vacancies, occ.substitutions, occ.interstitials
occ.supercell_matrix                               # S: parent.make_supercell(S) has the structure's cell
```

The structure's cell must be a supercell of the reference cell, of any size and in
any setting; both are used as given. It may be strained: the number of reference cells
it holds comes from the lattice (the supercells that need the least change of shape,
then of volume, to take its cell), not from rounding the volume ratio, which is wrong
already for a 4×4×4 supercell strained by 1%. An atom is on a site when it is
within `stol` times the ideal site spacing (V/N)^(1/3) of it, N being the number of
ideal sites.
Sites are matched by position: elements only decide between placements that put
equally many atoms on sites, so a wrong element on a site is reported as a
substitution.

**Disordered references.** The reference may be a pymatgen `Structure` with partial
occupancies. A site `{"Li": 0.5}` may hold Li or be empty, and a site
`{"Na": 0.5, "K": 0.5}` holds Na or K. `occ.is_decoration` then tells whether an
ordered snapshot (from Monte Carlo, an SQS or a relaxation) is a valid decoration of
it: every atom on a site that allows its element, no interstitials, and only
partially occupied sites empty. Vacancies are only reported on fully occupied sites.

```python
disordered = Structure(Lattice.cubic(4.2), [{"Li": 0.5}, "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
occ = m.get_occupation(snapshot, disordered)
occ.is_decoration                 # True for a valid ordering
(occ.occupation == 0).sum()       # how many Li sites are empty
```

Occupations are not checked against the reference's composition (a snapshot with
all Li sites filled is still a decoration of `{"Li": 0.5}`); compare `occupation`
with the occupancies yourself if that matters.

**Series of structures in one cell.** For Monte Carlo frames or NEB images, find the
supercell once and pass it back with the translation; the others then only have their
atoms assigned (about 35 ms for 16,000 atoms), all in the same orientation, with the
same ideal sites in the same order:

```python
first = m.get_occupation(frames[0], disordered, supercell_matrix=np.diag([8, 8, 8]))
occs = [m.get_occupation(f, disordered, first.supercell_matrix, first.translation) for f in frames]
```

Giving only `supercell_matrix` (as here for the first frame) skips the lattice search and
fixes the orientation: a symmetric reference has several equivalent supercells, and the
search may return any of them. Ideal sites are ordered by reference site and then by
lattice point, so their order depends on the supercell only.

For clusters and molecules, see [Molecules](molecules.md#defects-and-disorder).

## Comparing many pairs: prepare once

Preparing a structure (primitive cell, Niggli reduction, scaling, cached lattice
vectors) is most of the cost of a single `fit`. Reading a pymatgen object costs even
more. When the same structures take part in many comparisons, prepare them once:

```python
ps = m.prepare(structures)          # list of PreparedStructure handles
m.fit(ps[0], ps[1])                 # handles work wherever a structure is accepted
M = m.fit_matrix(structures)        # all pairs, boolean N x N, in parallel
R = m.get_rms_matrix(a_list, b_list)  # rms of each match, NaN where no match
```

| 60 × 60 all-pairs, 12-atom structures | per pair |
|---|---:|
| `fit()` in a Python loop on pymatgen objects | 31 µs |
| `fit()` in a Python loop on prepared handles | 1.1 µs |
| `fit_matrix()` (prepares each structure once, parallel) | 0.32 µs |

A handle is tied to the preparation options `primitive_cell`, `scale`, `symprec`,
`stol` and `ignore_species`. Using it with a matcher that differs in any of them raises `ValueError`.
`ltol`, `angle_tol` and `attempt_supercell` may differ. For molecules, `MoleculeMatcher.prepare`,
`fit_matrix` and `get_rmsd_matrix` work the same way, and molecule handles work
with any tolerance.

## De-duplicating a list

```python
labels = m.group_labels(structs)      # labels[i] = index of i's representative
groups = m.group_structures(structs)  # list of lists, first-seen order
unique = [structs[i] for i in sorted(set(labels))]
```

Structures are bucketed by composition; buckets are processed in parallel and,
within a bucket, each structure is compared against the existing representatives
in parallel.

## Querying a database

When the same reference set is queried repeatedly, use an [`Index`](api.md#atommatch.Index).
It prepares each stored structure once.

```python
idx = atommatch.Index(m, known_structures)
idx.query(s)              # all matching indices
idx.query_first(batch)    # per query: lowest matching index, or None if novel
idx.add(more_structures)  # indices continue from len(idx)
```

Typical novelty filter for generated or sampled structures:

```python
hits = idx.query_first(candidates)
novel = [c for c, h in zip(candidates, hits) if h is None]
```

### Saving an index

An index can be written to disk and loaded in a later session without preparing
the structures again:

```python
idx.save("known.amidx")
idx = atommatch.Index.load("known.amidx")             # matcher settings restored
idx = atommatch.Index.load("known.amidx", Matcher(ltol=0.1))  # or query with another one
```

The file stores the prepared cells and the matcher's settings. A different crystal
matcher may be used when loading, as long as it prepares structures the same way
(same `primitive_cell`, `scale`, `symprec`, `stol` and `ignore_species`); otherwise `load` raises
`ValueError`. Stored structure `i` keeps index `i`, so keep your own list of
structures (or their IDs) in the same order.

Prepared handles (`PreparedStructure`, `PreparedMolecule`) can be pickled, for
example to send them to worker processes.

## Threads

Parallel work uses rayon's global pool, one thread per core by default.
Set `RAYON_NUM_THREADS` before importing atommatch to limit it, e.g. on shared nodes.
