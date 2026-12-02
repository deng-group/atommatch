<p align="center"><img src="https://raw.githubusercontent.com/deng-group/atommatch/main/docs/assets/logo.svg" alt="atommatch logo" width="120"></p>

# atommatch

[![PyPI](https://img.shields.io/pypi/v/atommatch.svg)](https://pypi.org/project/atommatch/)
[![CI](https://github.com/deng-group/atommatch/actions/workflows/ci.yml/badge.svg)](https://github.com/deng-group/atommatch/actions/workflows/ci.yml)
[![docs](https://github.com/deng-group/atommatch/actions/workflows/docs.yml/badge.svg)](https://deng-group.github.io/atommatch/)

**Documentation: <https://deng-group.github.io/atommatch/>**

atommatch tells you whether two structures are the same, for both crystals and molecules.

- **Crystals** count as the same when they differ only by choice of unit cell, supercell, rotation, origin, atom order, or small distortions. It follows the approach of pymatgen's `StructureMatcher` and is 60–290× faster on the cases it covers.
- **Molecules** count as the same when, after the best rotation, translation and ordering of atoms of each element, their RMSD is within a tolerance. It de-duplicates conformer ensembles 75–2,000× faster than RDKit, with the same groupings in our tests.

The matching runs in Rust. Each structure is prepared once (primitive cell, reduced lattice, cached lattice vectors), and batch work runs in parallel on all cores.

Typical uses:

- **De-duplicate** structures from MLIP relaxations, random structure searches, generative models or conformer searches.
- **Check novelty**: is a new structure already in my database?
- **Compare** two structures and get the RMS displacement between them.
- **Compare all pairs** in a set and get an N × N match or distance matrix.

| Task (one thread) | pymatgen | atommatch | Speedup |
| --- | ---: | ---: | ---: |
| `fit`, spinel conventional cell (56 atoms) | 6.0 ms | 0.09 ms | 65× |
| `fit`, spinel 2×2×2 supercell (448 atoms) | 263 ms | 0.92 ms | 287× |
| `fit`, random 24-atom Li₂O | 3.3 ms | 0.05 ms | 69× |
| group 100 structures | 311 ms | 2.0 ms | 158× |

Intel i9-13900KF, pymatgen 2026.10.24. pymatgen is timed on structures it has not seen before; it caches primitive cells, and on repeated structures it is 10–29× slower than atommatch rather than 60–290×. Medians after warm-up; the method and raw results are in [benchmarks](https://deng-group.github.io/atommatch/benchmarks/).

On 1,820 test pairs (copies with noise up to 0.8 Å, five other compositions, supercells, unrelated structures and pairs at the `stol` threshold), atommatch and pymatgen gave the same verdict on every pair; for supercells, pymatgen was also run with `attempt_supercell=True`. Without lattice strain the RMS displacements agree to about 10⁻¹⁴. With strain they differ slightly (about 10⁻⁴ relative at 2 % strain), because pymatgen averages the two lattices and atommatch averages their metric tensors.

## Installation

```bash
pip install atommatch
```

Prebuilt wheels cover CPython 3.9 or later on Linux (x86_64 and aarch64, glibc and musl), macOS (Intel and Apple silicon) and Windows (x64), so no Rust toolchain is needed. On other platforms pip builds from the source distribution, which needs a Rust toolchain ([rustup](https://rustup.rs/)).

From a clone, for development:

```bash
git clone https://github.com/deng-group/atommatch.git
cd atommatch
pip install maturin
maturin develop --release      # or: maturin build --release, then pip install target/wheels/*.whl
```

The only runtime dependency is NumPy. pymatgen and ASE are optional: install them if you want to pass their structure objects.

## Usage

```python
import atommatch

m = atommatch.Matcher()        # ltol=0.2, stol=0.3, angle_tol=5, same defaults as pymatgen

m.fit(a, b)                    # True / False
m.get_rms_dist(a, b)           # (rms, max_dist) in units of (V/N)^(1/3), or None
m.get_mapping(a, b)            # for each site of a, the matched site of b, or None
m.get_transformation(a, b)     # mapping plus supercell matrix, rotation, translation
```

Defects and disorder: `m.get_occupation(defect_cell, parent)` reports which parent sites each atom occupies, with vacancies, substitutions and interstitials; the parent may be a disordered pymatgen structure, and `.is_decoration` checks an ordered snapshot against it. `MoleculeMatcher.get_occupation` does the same for clusters and molecules.

Options: `ignore_species=True` compares frameworks only (any elements on the same sites), and `attempt_supercell=True` also matches supercells that do not reduce to the primitive cell.

Structures can be pymatgen `Structure` objects, ASE `Atoms`, or plain arrays:

```python
lattice = [[5.64, 0, 0], [0, 5.64, 0], [0, 0, 5.64]]   # lattice vectors as rows, Å
frac = [[0, 0, 0], [0.5, 0.5, 0.5]]                    # fractional coordinates
numbers = [11, 17]                                     # atomic numbers
m.fit((lattice, frac, numbers), atoms)
```

The primitive-cell tolerance `symprec` defaults to half of `stol` in length units, so noisy supercells still reduce; pass `symprec=` to override it.

### Molecules

```python
mm = atommatch.MoleculeMatcher(rmsd_tol=0.1)   # Å; allow_reflection=False keeps enantiomers apart
mm.fit(a, b)                                   # ASE Atoms, pymatgen Molecule, or (positions, numbers)
mm.get_rmsd(a, b)                              # lowest RMSD found, in Å
labels = mm.group_labels(conformers)           # de-duplicate an ensemble
```

| 300 conformers, 0.25 Å, all atoms | atommatch | RDKit `GetBestRMS` | Speedup |
| --- | ---: | ---: | ---: |
| octanol (27 atoms) | 10.5 ms | 22.9 s | 2,179× |
| ibuprofen (33 atoms) | 24 ms | 7.4 s | 308× |
| cholesterol (74 atoms) | 0.27 s | ~1.7 s *per pair* | — |

atommatch uses all cores here (32 threads); the RDKit loop is single-threaded. Unlike RDKit, atommatch needs no bonds: any two atoms of the same element may swap. See [Molecules](https://deng-group.github.io/atommatch/molecules/) for what that means and for accuracy tests.

### Many comparisons: prepare once

Most of the cost of a single `fit` is converting and preparing the two structures. Prepare them once and reuse the handles:

```python
ps = m.prepare(structures)           # list of PreparedStructure; accepted wherever a structure is
m.fit(ps[0], ps[1])                  # no conversion or reduction left to do
M = m.fit_matrix(structures)         # N x N booleans, each structure prepared once, pairs in parallel
R = m.get_rms_matrix(structures)     # N x N RMS distances, NaN where there is no match
```

| 60 × 60 all pairs | per pair |
| --- | ---: |
| `fit` on pymatgen objects in a loop | 31 µs |
| `fit` on prepared handles in a loop | 1.1 µs |
| `fit_matrix` | 0.32 µs |

A handle remembers the options it was prepared with; using it with a matcher that has a different `stol`, `symprec`, `primitive_cell`, `scale` or `ignore_species` raises an error. `MoleculeMatcher` has the same `prepare`, `fit_matrix` and `get_rmsd_matrix`; its `PreparedMolecule` handles do not depend on the tolerance.

### De-duplicate a list

```python
labels = m.group_labels(structures)       # labels[i] = index of i's group representative
groups = m.group_structures(structures)   # list of groups, like pymatgen
unique = [structures[i] for i in sorted(set(labels))]
```

### Check new structures against a database

An `Index` prepares each stored structure once, so repeated queries are cheap. It can be saved and loaded in a later session without preparing anything again:

```python
index = atommatch.Index(m, known_structures)
hits = index.query_first(candidates)      # per candidate: lowest matching index, or None
novel = [c for c, h in zip(candidates, hits) if h is None]
index.add(novel)

index.save("known.amidx")                 # prepared cells + matcher settings
index = atommatch.Index.load("known.amidx")
```

Prepared handles can also be pickled, for example to send them to worker processes.

Batch work runs on all cores. Set `RAYON_NUM_THREADS` to limit it on shared nodes.

## How it works

1. **Prepare each structure once.** Reduce it to its primitive cell using pure translations (no space-group search, tolerance tied to `stol` so noisy supercells still reduce), Niggli-reduce the lattice, scale to the same volume per atom, and cache its short lattice vectors.
2. **Search lattices.** Pick, from the cached vectors, the integer combinations whose lengths and angles match the other cell within `ltol` and `angle_tol`. Lattices that are equivalent under the structure's own point group are searched once (a cubic structure has 48 such lattices).
3. **Match sites.** For each candidate lattice, anchor on one atom of the rarest element, reject most translations with a cheap distance screen, assign atoms element by element, refine the translation, and accept if every atom lies within `stol`.

For grouping and `Index` queries, structures are bucketed by composition, and only structures with the same composition are compared.

Molecules are centred, then compared with exact lower bounds on the RMSD (sorted radii and singular values per element) that reject most non-matching pairs without any search. The rest are aligned from anchor-atom pairs, alternating optimal assignment (Hungarian) and optimal rotation (Kabsch).

Details are in [How it works](https://deng-group.github.io/atommatch/algorithm/).

## Relation to pymatgen

atommatch builds on the ideas of pymatgen's `StructureMatcher` (S. P. Ong et al., *Comput. Mater. Sci.* **68**, 314 (2013)), which is the reference for structure matching in materials science and the tool we check every result against. atommatch covers a narrower set of cases in exchange for speed in high-throughput loops; pymatgen remains the more general and better choice for most other work.

The two make some different design choices for crystals:

- Supercells are handled by reducing to the primitive cell. Supercells that do not reduce (distorted beyond `symprec`) need `attempt_supercell=True`, which compares the larger cell with the supercells of the smaller one, as in pymatgen.
- Elements are compared by atomic number, or ignored with `ignore_species=True` (framework matching). Oxidation states, disordered structures and subset matching are pymatgen features that atommatch does not have.
- The primitive-cell tolerance scales with `stol`. For noisy conventional cells this can reduce a cell that pymatgen's default tolerance leaves as it is; in that case the two give different verdicts unless both are run with `attempt_supercell=True`.

See [Relation to pymatgen](https://deng-group.github.io/atommatch/pymatgen/).

## Development

```bash
uv venv .venv
uv pip install --python .venv maturin numpy pytest pytest-cov pymatgen ase zensical "mkdocstrings[python]"
.venv/bin/maturin develop --release
cargo test --release --no-default-features      # Rust unit tests
cd tests && ../.venv/bin/python -m pytest -q    # Python tests, compared against pymatgen and brute force
.venv/bin/zensical serve                        # documentation at http://localhost:8000
```

Benchmarks:

```bash
.venv/bin/python benchmarks/bench.py            # crystals: speed and agreement with pymatgen
.venv/bin/python benchmarks/scale.py            # crystals: scaling with structure and batch size
.venv/bin/python benchmarks/bench_mol.py        # molecules: against RDKit (needs rdkit)
```

Coverage (about 97% of Rust lines, 100% of the Python wrapper):

```bash
cargo llvm-cov --release --no-default-features --lib --summary-only
cd tests && ../.venv/bin/python -m pytest -q --cov=atommatch --cov-report=term-missing
```

CI runs the Rust and Python tests and a strict docs build on every push.

## Related

[atombatch](https://github.com/deng-group/atombatch) batches energy and force evaluations from many ASE tasks into shared MLIP calls. Together they cover generating and relaxing many candidate structures, then removing the duplicates.

## Acknowledgements

atommatch would not exist without pymatgen and its `StructureMatcher` by Shyue Ping Ong and the pymatgen developers. Its algorithm, default tolerances and units follow theirs, and pymatgen is used throughout the tests and benchmarks as the reference. Lattice reduction uses [moyo](https://github.com/spglib/moyo), and molecule benchmarks compare with [RDKit](https://www.rdkit.org/).

## License

atommatch is released under the [GNU General Public License v3.0 or later](https://github.com/deng-group/atommatch/blob/main/LICENSE).
