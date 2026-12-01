<p align="center"><img src="docs/assets/logo.svg" alt="atommatch logo" width="120"></p>

# atommatch

[![CI](https://github.com/deng-group/atommatch/actions/workflows/ci.yml/badge.svg)](https://github.com/deng-group/atommatch/actions/workflows/ci.yml)
[![docs](https://github.com/deng-group/atommatch/actions/workflows/docs.yml/badge.svg)](https://deng-group.github.io/atommatch/)

**Documentation: <https://deng-group.github.io/atommatch/>**

atommatch tells you whether two structures are the same, for both crystals and molecules.

- **Crystals** count as the same when they differ only by choice of unit cell, supercell, rotation, origin, atom order, or small distortions. It does the same job as pymatgen's `StructureMatcher`, 30–300× faster.
- **Molecules** count as the same when, after the best rotation, translation and ordering of atoms of each element, their RMSD is within a tolerance. It de-duplicates conformer ensembles 25–700× faster than RDKit, with the same groupings in our tests.

The matching runs in Rust and batch work runs in parallel.

Typical uses:

- **De-duplicate** structures from MLIP relaxations, random structure searches, generative models or conformer searches.
- **Check novelty**: is a new structure already in my database?
- **Compare** two structures and get the RMS displacement between them.

| Task (4 CPU cores) | pymatgen | atommatch | Speedup |
| --- | ---: | ---: | ---: |
| `fit`, spinel conventional cell (56 atoms) | 18.4 ms | 0.29 ms | 63× |
| `fit`, spinel 2×2×2 supercell (448 atoms) | 762 ms | 2.3 ms | 336× |
| `fit`, random 24-atom Li₂O | 6.2 ms | 0.11 ms | 54× |
| group 100 structures | 1.02 s | 3.4 ms | 299× |

On 600 random structure pairs, from exact copies to 0.8 Å noise and unrelated structures, atommatch and pymatgen gave the same verdict on every pair. Where both find a match, the RMS displacements agree to about 10⁻¹⁵. See [benchmarks](https://deng-group.github.io/atommatch/benchmarks/) for the method and more cases.

## Installation

atommatch is not on PyPI yet. Build it from source with a Rust toolchain ([rustup](https://rustup.rs/)) and Python 3.9 or later:

```bash
git clone git@github.com:deng-group/atommatch.git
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
```

Structures can be pymatgen `Structure` objects, ASE `Atoms`, or plain arrays:

```python
lattice = [[5.64, 0, 0], [0, 5.64, 0], [0, 0, 5.64]]   # lattice vectors as rows, Å
frac = [[0, 0, 0], [0.5, 0.5, 0.5]]                    # fractional coordinates
numbers = [11, 17]                                     # atomic numbers
m.fit((lattice, frac, numbers), atoms)
```

### Molecules

```python
mm = atommatch.MoleculeMatcher(rmsd_tol=0.1)   # Å; allow_reflection=False keeps enantiomers apart
mm.fit(a, b)                                   # ASE Atoms, pymatgen Molecule, or (positions, numbers)
mm.get_rmsd(a, b)                              # lowest RMSD found, in Å
labels = mm.group_labels(conformers)           # de-duplicate an ensemble
```

| 300 conformers, 0.25 Å, all atoms | atommatch | RDKit `GetBestRMS` | Speedup |
| --- | ---: | ---: | ---: |
| octanol (27 atoms) | 74 ms | 50.8 s | 688× |
| ibuprofen (33 atoms) | 160 ms | 17.5 s | 110× |
| cholesterol (74 atoms) | 2.6 s | ~3.7 s *per pair* | — |

Unlike RDKit, atommatch needs no bonds: any two atoms of the same element may swap. See [Molecules](https://deng-group.github.io/atommatch/molecules/) for what that means and for accuracy tests.

### De-duplicate a list

```python
labels = m.group_labels(structures)       # labels[i] = index of i's group representative
groups = m.group_structures(structures)   # list of groups, like pymatgen
unique = [structures[i] for i in sorted(set(labels))]
```

### Check new structures against a database

An `Index` prepares each stored structure once, so repeated queries are cheap:

```python
index = atommatch.Index(m, known_structures)
hits = index.query_first(candidates)      # per candidate: lowest matching index, or None
novel = [c for c, h in zip(candidates, hits) if h is None]
index.add(novel)
```

Batch work runs on all cores. Set `RAYON_NUM_THREADS` to limit it on shared nodes.

## How it works

1. **Prepare each structure once.** Reduce it to its primitive cell using pure translations (no space-group search, tolerance tied to `stol` so noisy supercells still reduce), Niggli-reduce the lattice, and scale to the same volume per atom.
2. **Search lattices.** List the integer combinations of one cell's lattice vectors whose lengths and angles match the other cell within `ltol` and `angle_tol`.
3. **Match sites.** For each candidate lattice, anchor on one atom of the rarest element, reject most translations with a cheap distance screen, assign atoms element by element, refine the translation, and accept if every atom lies within `stol`.

Details are in [How it works](https://deng-group.github.io/atommatch/algorithm/).

## Differences from pymatgen (crystals)

atommatch is not a line-by-line port of `StructureMatcher`:

- Supercells are handled by reducing to the primitive cell. There is no `attempt_supercell` option, and two structures match only if their primitive cells have the same composition.
- Elements are compared by atomic number. Oxidation states, disordered structures and species-agnostic matching are not supported yet.
- pymatgen sometimes fails to find the primitive cell of a slightly distorted conventional cell, and then reports no match. atommatch finds the primitive cell in these cases.

See [Differences from pymatgen](https://deng-group.github.io/atommatch/pymatgen/).

## Development

```bash
uv venv .venv
uv pip install --python .venv maturin numpy pytest pymatgen ase zensical "mkdocstrings[python]"
.venv/bin/maturin develop --release
cargo test --release --no-default-features      # Rust unit tests
cd tests && ../.venv/bin/python -m pytest -q    # Python tests, compared against pymatgen
.venv/bin/python benchmarks/bench.py            # speed and agreement benchmark
.venv/bin/zensical serve                        # documentation at http://localhost:8000
```

## Related

[atombatch](https://github.com/deng-group/atombatch) batches energy and force evaluations from many ASE tasks into shared MLIP calls. Together they cover generating and relaxing many candidate structures, then removing the duplicates.

## License

atommatch is released under the [GNU General Public License v3.0 or later](LICENSE).
