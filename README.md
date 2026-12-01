<p align="center"><img src="docs/assets/logo.svg" alt="atommatch logo" width="120"></p>

# atommatch

atommatch tells you whether two crystal structures are the same. Structures count as the same when they differ only by choice of unit cell, supercell, rotation, origin, atom order, or small distortions of the lattice and positions. It does the same job as pymatgen's `StructureMatcher`, but the matching runs in Rust and batch work runs in parallel, so it is 30–300× faster.

Typical uses:

- **De-duplicate** structures from MLIP relaxations, random structure searches or generative models.
- **Check novelty**: is a new structure already in my database?
- **Compare** two structures and get the RMS displacement between them.

| Task (4 CPU cores) | pymatgen | atommatch | Speedup |
| --- | ---: | ---: | ---: |
| `fit`, spinel conventional cell (56 atoms) | 18.4 ms | 0.29 ms | 63× |
| `fit`, spinel 2×2×2 supercell (448 atoms) | 762 ms | 2.3 ms | 336× |
| `fit`, random 24-atom Li₂O | 6.2 ms | 0.11 ms | 54× |
| group 100 structures | 1.02 s | 3.4 ms | 299× |

On 600 random structure pairs, from exact copies to 0.8 Å noise and unrelated structures, atommatch and pymatgen gave the same verdict on every pair. Where both find a match, the RMS displacements agree to about 10⁻¹⁵. See [benchmarks](docs/benchmarks.md) for the method and more cases.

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

1. **Prepare each structure once.** Reduce it to its primitive cell using pure translations (no space-group search), Niggli-reduce the lattice, and scale to the same volume per atom.
2. **Search lattices.** List the integer combinations of one cell's lattice vectors whose lengths and angles match the other cell within `ltol` and `angle_tol`.
3. **Match sites.** For each candidate lattice, anchor on one atom of the rarest element, reject most translations with a cheap distance screen, assign atoms element by element, refine the translation, and accept if every atom lies within `stol`.

Details are in [How it works](docs/algorithm.md).

## Differences from pymatgen

atommatch is not a line-by-line port of `StructureMatcher`:

- Supercells are handled by reducing to the primitive cell. There is no `attempt_supercell` option, and two structures match only if their primitive cells have the same composition.
- Elements are compared by atomic number. Oxidation states, disordered structures and species-agnostic matching are not supported yet.
- pymatgen sometimes fails to find the primitive cell of a slightly distorted conventional cell, and then reports no match. atommatch finds the primitive cell in these cases.

See [Differences from pymatgen](docs/pymatgen.md).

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
