# Changelog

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
