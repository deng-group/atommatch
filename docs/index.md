# xtalmatch

**Fast crystal structure matching with a Rust core.**

xtalmatch decides whether two periodic crystal structures are the same up to
lattice choice, rotation, translation, site ordering, supercell and small distortions,
in the spirit of pymatgen's `StructureMatcher`, typically **10–100× faster**.

```python
import xtalmatch

m = xtalmatch.Matcher()                 # ltol=0.2, stol=0.3, angle_tol=5
m.fit(a, b)                             # -> bool
m.get_rms_dist(a, b)                    # -> (rms, max_dist) or None
groups = m.group_structures(structs)    # parallel de-duplication
```

- Accepts pymatgen `Structure`, ASE `Atoms`, or plain `(lattice, frac_coords, Z)` arrays;
  pymatgen is **not** a dependency.
- Batch grouping and database queries run in parallel (rayon) with the GIL released.
- Each structure is prepared (primitive → Niggli → scaled) once, then reused.

| Workload | Entry point |
|---|---|
| Is A the same as B? | [`Matcher.fit`](api.md#xtalmatch.Matcher.fit) |
| How different are they? | [`Matcher.get_rms_dist`](api.md#xtalmatch.Matcher.get_rms_dist) |
| De-duplicate a list | [`Matcher.group_structures`](api.md#xtalmatch.Matcher.group_structures) |
| Is a new structure already in my database? | [`Index`](api.md#xtalmatch.Index) |
