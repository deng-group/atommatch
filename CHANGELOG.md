# Changelog

## 0.4.0 (2026-12-02)

### Added

- `Matcher.get_occupation(structure, reference, supercell_matrix, translation)`: a known
  supercell (and translation, from `Occupation.translation`) instead of the search, for
  series of structures in one cell, such as Monte Carlo frames or NEB images: the same
  orientation and the same ideal sites for every frame, and only the atoms are assigned
  (35 ms for 16,000 atoms) (#2).

### Changed

- Ideal sites of a crystal are ordered by reference site and then by lattice point (was:
  by position), so their order depends on the supercell only.

## 0.3.1 (2026-12-02)

### Fixed

- `Matcher.get_occupation` found no match, or searched for minutes, for large strained
  supercells: the number of reference cells was the rounded volume ratio, which is off
  once the strain changes the volume by half a cell (a 4×4×4 supercell at 1% strain, a
  1134-atom NASICON cell at 1%). It now comes from the lattice: the supercells that need
  the least change of shape, then of volume, to take the structure's cell, with the
  atoms deciding between close candidates. Strained, sheared and anisotropically
  deformed supercells with defects are found in milliseconds (the NASICON cell in
  10–40 ms, against 0.07 s for the unstrained cell before) ([#1]).

[#1]: https://github.com/deng-group/atommatch/issues/1

## 0.3.0 (2026-12-02)

Defects and disorder relative to a reference structure; everything from 0.2.0 works as
before.

- `Matcher.get_occupation(structure, reference)` and
  `MoleculeMatcher.get_occupation(molecule, reference)`: which sites of a reference (an
  ideal parent crystal, cluster or molecule) a structure occupies, with vacancies,
  substitutions and interstitials, per-site occupation and per-atom distances. Atom
  counts may differ; for crystals, the structure's cell may be any supercell of the
  reference cell. For crystals with vacancies, the mappings agree with pymatgen's
  `allow_subset=True` in our tests.
- Disordered references: the reference may be a pymatgen structure with partial
  occupancies; `Occupation.is_decoration` says whether an ordered snapshot is a valid
  decoration of it.
- Speed: a 448-atom spinel supercell with an interstitial takes 50 ms; mixed-element
  clusters take about 20 ms at 55 atoms and 0.7 s at 309.
- Index files and pickled handles are unchanged (format version 2).

## 0.2.0 (2026-12-02)

New matching options and transformations for crystals; everything from 0.1.0 works
as before.

- `Matcher.get_transformation(a, b)` and `Matcher.get_mapping(a, b)`: how `b` maps onto
  `a` — site mapping, supercell matrix, rotation, translation and RMS — in the input
  cells, with `a` allowed to be a supercell of `b`. Mappings agree with pymatgen's
  `get_mapping` (which maps the other way); 17–20× faster than pymatgen's `get_transformation` in our tests.
- `Matcher(ignore_species=True)`: framework matching (like pymatgen's
  `FrameworkComparator`); antisites and reordered sublattices match. The primitive
  cell is that of the framework.
- `Matcher(attempt_supercell=True)`: matches cells whose sizes differ by an integer
  factor, such as supercells distorted too much to reduce to the primitive cell
  (like pymatgen's `attempt_supercell`; same verdicts and, on the same cells, the same
  RMS). Grouping and `Index` then compare compositions per formula unit.
- Faster parallel grouping: structures are taken in rounds, so many threads no longer
  slow down small and medium sets (e.g. 300 conformers 150 → 20 ms on 32 threads).
  Labels are unchanged.
- The successive-minima pre-check is removed (it saved 0–3 %); results are unchanged.
- Index files are now format version 2 (they store the new options). 0.2.0 reads
  version 1 files; 0.1.0 cannot read version 2 files.

## 0.1.0 (2026-12-02)

First release.

- `Matcher`: crystal structure matching in the style of pymatgen's `StructureMatcher`
  (`fit`, `get_rms_dist`, `fit_matrix`, `group_structures`, `group_labels`), with primitive-cell
  reduction, supercell matching and lattice-symmetry pruning.
- `MoleculeMatcher`: RMSD after optimal rotation, translation and per-element atom
  ordering, with exact lower bounds that reject most non-matching pairs without a search.
- `Index`: incremental database of prepared structures or molecules, with `query`,
  `query_first`, `save` and `load`.
- `PreparedStructure` / `PreparedMolecule`: prepare once and reuse; picklable.
- Inputs: pymatgen `Structure` / `Molecule`, ASE `Atoms`, or raw arrays.
- abi3 wheels for CPython ≥ 3.9 on Linux, macOS (universal2, added after the release) and Windows.
