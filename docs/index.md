# atommatch

**Fast structure matching for crystals and molecules, with a Rust core.**

atommatch decides whether two structures are the same. For crystals, "the same"
means up to lattice choice, rotation, translation, site ordering, supercell and
small distortions. It follows the approach of pymatgen's `StructureMatcher`, the
reference tool for this, and is **60–290×** faster on the cases it covers.
For molecules, it means up to rotation, translation and atom ordering within a
given RMSD, and it de-duplicates conformer ensembles **75–2,000×** faster than RDKit.

```python
import atommatch

m = atommatch.Matcher()                 # ltol=0.2, stol=0.3, angle_tol=5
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
| Is A the same as B? | [`Matcher.fit`](api.md#atommatch.Matcher.fit) |
| How different are they? | [`Matcher.get_rms_dist`](api.md#atommatch.Matcher.get_rms_dist) |
| De-duplicate a list | [`Matcher.group_structures`](api.md#atommatch.Matcher.group_structures) |
| Compare or de-duplicate molecules | [`MoleculeMatcher`](molecules.md) |
| Is a new structure already in my database? | [`Index`](api.md#atommatch.Index) |
