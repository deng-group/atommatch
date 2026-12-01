# atommatch

Fast crystal structure matching with a Rust core (PyO3), in the spirit of
pymatgen's `StructureMatcher` but with its own (simpler, documented) semantics.

```python
import atommatch
m = atommatch.Matcher(ltol=0.2, stol=0.3, angle_tol=5.0)   # pymatgen-like defaults
m.fit(a, b)                    # pymatgen Structure, ASE Atoms, or (lattice_rows, frac, Z) tuples
m.get_rms_dist(a, b)           # (rms, max) in units of (V/N)^(1/3), or None
m.group_structures(structs)    # parallel, composition-bucketed
idx = atommatch.Index(m, database)
idx.query(s); idx.query_first(new_structs)   # novelty check against a database
```

## Algorithm
1. **Prepare once per structure**: primitive cell (moyo, symprec Å, no refinement) → Niggli
   reduction → scale to V/N = 1 → sort sites by species. Composition key = species counts.
2. **Lattice search**: enumerate integer combinations of B's vectors whose lengths are within
   `ltol` and angles within `angle_tol` of A's reduced cell, |det| = 1.
3. **Sites**: distances under the averaged metric (G_A + G_B)/2. Translations anchored on the
   rarest species; per-species Hungarian assignment with row/column feasibility pre-checks
   (screen at 2·stol), translation refined to the mean displacement, accept if max ≤ stol.
4. **Batch**: rayon across composition buckets and across representatives within a bucket.

## Semantics vs pymatgen
- Matches only when the *primitive* cells have identical species counts (no `attempt_supercell`
  mode; supercells are handled by primitive reduction). Reflections are allowed.
- Ordered structures only; species compared by atomic number (no oxidation states, no
  species-agnostic mode yet).

## Dev
```
uv venv .venv && uv pip install --python .venv maturin numpy pymatgen ase pytest zensical "mkdocstrings[python]"
.venv/bin/maturin develop --release
cd tests && ../.venv/bin/python -m pytest -q
cargo test --release --no-default-features
.venv/bin/python benchmarks/bench.py
.venv/bin/zensical serve        # docs at http://localhost:8000
```
