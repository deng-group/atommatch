# Molecules

`MoleculeMatcher` compares finite structures such as molecules, with no lattice and
no periodicity. Two molecules match when, after the best rotation, translation and
ordering of atoms of each element, their root-mean-square deviation (RMSD) is at
most `rmsd_tol` (Å).

```python
import atommatch
from ase.build import molecule

mm = atommatch.MoleculeMatcher(rmsd_tol=0.1)       # Å
mm.fit(molecule("CH3CH2OH"), molecule("CH3OCH3"))   # False: isomers
mm.get_rmsd(a, b)                                    # lowest RMSD found, in Å
labels = mm.group_labels(conformers)                 # de-duplicate an ensemble
R = mm.get_rmsd_matrix(conformers)                   # N x N RMSDs, e.g. for clustering
```

Inputs can be ASE `Atoms` (any cell is ignored), pymatgen `Molecule`, or a
`(positions, atomic_numbers)` tuple with Cartesian positions in Å.
[`Index`](api.md#atommatch.Index) works with a `MoleculeMatcher` too.

## What counts as the same molecule

- Atom order does not matter: any two atoms of the same element may be swapped.
- Translation and rotation do not matter.
- Mirror images are different unless `allow_reflection=True`, so enantiomers are
  kept apart by default.

!!! note "RMSD is not bond-aware"
    atommatch allows any reordering within an element. RDKit's `GetBestRMS` only
    allows reorderings that preserve the bond graph. For two *different*
    conformers, atommatch's RMSD can therefore be lower: octanol conformers gave
    0.76 Å here vs 1.22 Å from RDKit. At de-duplication thresholds the two gave
    identical groupings in every test (see below). atommatch needs no bonds or
    SMILES, so it also works for clusters, transition states and anything a bond
    perceiver cannot handle.

Typical tolerances: 0.05–0.1 Å to merge copies of the same relaxed minimum, and
0.25–0.5 Å for coarse conformer de-duplication.

## How it works

1. **Centre** both molecules on their centroids. This is the optimal translation for
   any atom ordering.
2. **Exact lower bounds.** Two bounds on the RMSD that hold for every rotation and
   ordering. A pair is rejected straight away if either exceeds the tolerance.
   - *Radial*: each element's sorted distances from the centroid.
   - *Shape* (Mirsky's inequality): singular values of each element's coordinate
     block.

   In de-duplication runs these reject about 90 % of distinct pairs in about 20 µs.
3. **Rotation seeds.** Pick two anchor atoms of A, far from the centroid and from a
   rare element. Map them onto every compatible pair of B atoms. For `fit`, the
   candidate windows are exact: if the RMSD is within tolerance, each anchor's
   partner lies within √n·`rmsd_tol`, so the correct seed is never filtered out.
4. **Refine** each seed by alternating per-element assignment (Hungarian) and
   Kabsch rotation fits until the ordering stops changing.
5. `fit` stops at the first match. It tries more anchor pairs only after a near
   miss. `get_rmsd` searches all seeds with three anchor pairs.

## Accuracy

Compared with exhaustive search over all orderings (Kabsch for each), on 10 small
molecules with random rotation, ordering and Gaussian noise:

| Test | Result |
|---|---|
| `fit` verdict at `rmsd_tol` = 0.1, 0.25, 0.5 Å (840 pairs, noise 0.5–1.6× tol) | no false positives, no false negatives |
| `get_rmsd` finds the global minimum, noise 0–0.2 Å (3 levels × 30 pairs) | 90 / 90 |
| `get_rmsd` finds the global minimum, ethanol vs dimethyl ether | exact |
| `get_rmsd` finds the global minimum, noise 0.5 Å | 28 / 30 (the misses are at RMSD ≈ 0.8–0.9 Å) |

`get_rmsd` is a search, not an exhaustive enumeration, so for heavily distorted
pairs it can report a value above the true minimum.

## Performance

Measured with `benchmarks/bench_mol.py` (raw results in `benchmarks/results/molecules-apex.json`) on an Intel i9-13900KF with Python 3.12, pymatgen 2026.10.24 and RDKit 2026.09.3; times are medians after a warm-up call. Conformers are RDKit
ETKDG + MMFF. RDKit grouping uses the same greedy rule with `GetBestRMS`, in a
single-threaded Python loop; atommatch groups on all 32 threads.

**De-duplicating 300 conformers at 0.25 Å (all atoms, including H):**

| Molecule | Atoms | atommatch | RDKit | Speedup | Unique (both) | Same groups |
|---|---:|---:|---:|---:|---:|---|
| caffeine | 24 | 0.90 ms | 69 ms | 76× | 1 | yes |
| octanol | 27 | 10.5 ms | 22.9 s | 2,179× | 231 | yes |
| ibuprofen | 33 | 24 ms | 7.4 s | 308× | 36 | yes |
| cholesterol | 74 | 0.27 s | not run (1.7 s per pair) | — | 300 | — |

RDKit enumerates bond-graph symmetries, and cholesterol has more than 100 000
of them, so a single `GetBestRMS` call takes seconds.

**Pair agreement with RDKit.** These pairs were sampled from the same ensembles:
random pairs, plus pairs whose RMSD is within 0.1 Å of the 0.25 Å threshold. For
each pair, `fit` is compared with "RDKit RMSD ≤ 0.25 Å", and `get_rmsd` with
RDKit's RMSD:

| Molecule | Pairs | Same verdict | atommatch RMSD equal | lower | higher |
|---|---:|---:|---:|---:|---:|
| caffeine | 2000 | 100 % | 100 % | 0 % | 0 % |
| octanol | 2125 | 100 % | 6.2 % | 93.7 % | 0.1 % (2 pairs) |
| ibuprofen | 3000 | 100 % | 3.5 % | 96.5 % | 0 % |
| cholesterol | 12 | 100 % | 0 % | 100 % | 0 % |

What the RMSD columns mean:

- **Lower** is expected. atommatch may swap any two atoms of the same element,
  while RDKit only uses swaps that preserve the bond graph, so atommatch can find a
  smaller RMSD.
- **Higher** means atommatch's search missed the optimum that RDKit found. That
  happened for 2 octanol pairs, and no verdict changed.

**Single pair, `get_rmsd` (thorough search):**

| Molecule | Atoms | atommatch | pymatgen Hungarian | RDKit GetBestRMS |
|---|---:|---:|---:|---:|
| ethanol | 9 | 0.017 ms | 0.26 ms | 0.013 ms |
| caffeine | 24 | 0.049 ms | 0.38 ms | 0.18 ms |
| octanol | 27 | 0.29 ms | 0.40 ms | 0.67 ms |
| ibuprofen | 33 | 6.3 ms | 0.45 ms | 1.6 ms |
| cholesterol | 74 | 30 ms | 0.83 ms | 1670 ms |

pymatgen's `HungarianOrderMatcher` is faster on large molecules: it aligns
principal axes once, while `get_rmsd` searches many rotation seeds. The search costs
time but can find lower RMSDs (for cholesterol 1.42 Å versus 1.88 Å). For de-duplication, use `fit`, `group_labels`
or `Index`. These are far faster than `get_rmsd` because the bounds and early
exit skip most of the work.

## Defects and disorder

`MoleculeMatcher.get_occupation(molecule, reference)` finds vacancies, substitutions
and interstitials (for example adatoms) in a cluster or molecule relative to an ideal
one, as `Matcher.get_occupation` does for crystals (see the
[user guide](guide.md#defects-and-disorder) for the result). The molecule is moved onto
the reference by the rigid motion, and the mirror image when `allow_reflection` is
set, that puts the most atoms on sites. Atom counts may differ:

```python
ico = Icosahedron("Cu", 3)                     # ase.cluster, 55 atoms
occ = mm.get_occupation(relaxed_cluster, ico)
occ.vacancies, occ.substitutions, occ.interstitials
occ.site_coords                                # ideal sites, Cartesian, in relaxed_cluster's frame
```

An atom is on a site when it is within `stol` (default 0.3) times the reference's
median nearest-neighbour distance of it. The reference may be a disordered pymatgen
`Molecule`. `rmsd_tol` is not used.

The search puts three widely spaced, well-coordinated atoms on every triple of
reference sites at the same distances, then refines the fit on the atoms that sit on
sites. It uses the symmetry of the reference, so clusters of one element are fast.
Clusters with mixed elements and no symmetry take longer: in our tests about 20 ms at
55 atoms, 0.2 s at 147, 0.7 s at 309 and 1–6 s at 561.

## Limitations

- Clusters made of many atoms of a single element (e.g. Au₅₅) give many
  equivalent seeds; they work, but have not been tuned yet.
- Disordered molecules are not supported, except as the reference of `get_occupation`.
