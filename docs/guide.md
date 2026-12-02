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
