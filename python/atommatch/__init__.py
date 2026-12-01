"""Fast structure matching for crystals and molecules.

Crystals (:class:`Matcher`) may be pymatgen ``Structure``, ASE ``Atoms``, or a
``(lattice, frac_coords, atomic_numbers)`` tuple (lattice vectors as rows).
Molecules (:class:`MoleculeMatcher`) may be pymatgen ``Molecule``, ASE ``Atoms``
(cell ignored), or a ``(positions, atomic_numbers)`` tuple.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ._core import CoreIndex, CoreMatcher, CoreMolIndex, CoreMolMatcher

__all__ = ["Matcher", "MoleculeMatcher", "Index", "to_raw", "to_raw_molecule"]

Raw = Tuple[np.ndarray, np.ndarray, np.ndarray]


def to_raw(s: Any) -> Raw:
    """Convert a structure to the raw arrays used by the Rust core.

    Parameters
    ----------
    s
        pymatgen ``Structure`` (ordered), ASE ``Atoms``, or a
        ``(lattice, frac_coords, atomic_numbers)`` tuple with lattice vectors as rows.

    Returns
    -------
    tuple
        ``(lattice[3, 3] float64, frac_coords[N, 3] float64, numbers[N] int32)``.
    """
    if isinstance(s, tuple) and len(s) == 3:
        lat, frac, num = s
    elif hasattr(s, "get_scaled_positions") and hasattr(s, "cell"):  # ASE Atoms
        lat = np.asarray(s.cell[:])
        frac = s.get_scaled_positions(wrap=False)
        num = s.numbers
    elif hasattr(s, "lattice") and hasattr(s, "frac_coords"):  # pymatgen Structure
        try:  # .specie raises on disordered sites; cheaper than s.is_ordered
            num = [site.specie.Z for site in s]
        except AttributeError:
            raise ValueError("disordered structures are not supported") from None
        lat = s.lattice.matrix
        frac = s.frac_coords
    else:
        raise TypeError(f"unsupported structure type: {type(s)!r}")
    return (
        np.ascontiguousarray(lat, dtype=np.float64).reshape(3, 3),
        np.ascontiguousarray(frac, dtype=np.float64).reshape(-1, 3),
        np.ascontiguousarray(num, dtype=np.int32).reshape(-1),
    )


def to_raw_molecule(s: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a molecule to the raw arrays used by the Rust core.

    Parameters
    ----------
    s
        pymatgen ``Molecule`` (ordered), ASE ``Atoms`` (any cell is ignored), or a
        ``(positions, atomic_numbers)`` tuple with Cartesian positions in Å.

    Returns
    -------
    tuple
        ``(positions[N, 3] float64, numbers[N] int32)``.
    """
    if isinstance(s, tuple) and len(s) == 2:
        pos, num = s
    elif hasattr(s, "get_positions") and hasattr(s, "numbers"):  # ASE Atoms
        pos, num = s.get_positions(), s.numbers
    elif hasattr(s, "cart_coords"):  # pymatgen Molecule
        try:
            num = [site.specie.Z for site in s]
        except AttributeError:
            raise ValueError("disordered molecules are not supported") from None
        pos = s.cart_coords
    else:
        raise TypeError(f"unsupported molecule type: {type(s)!r}")
    return (
        np.ascontiguousarray(pos, dtype=np.float64).reshape(-1, 3),
        np.ascontiguousarray(num, dtype=np.int32).reshape(-1),
    )


def _groups_from_labels(items: Sequence[Any], labels: List[int]) -> List[List[Any]]:
    groups: dict = {}
    for s, lab in zip(items, labels):
        groups.setdefault(lab, []).append(s)
    return list(groups.values())


class Matcher:
    """Pairwise and batch crystal structure matcher.

    Parameters
    ----------
    ltol
        Fractional tolerance on lattice-vector lengths.
    stol
        Site tolerance, as a fraction of the mean atomic spacing (V/N)^(1/3).
    angle_tol
        Tolerance on lattice angles, in degrees.
    primitive_cell
        Reduce both structures to primitive cells before matching.
    scale
        Normalise the volume per atom before matching (ignores uniform expansion).
    symprec
        Tolerance in Å for primitive-cell detection. ``None`` (default) uses
        ``0.5 * stol * (V/N)**(1/3)`` of each structure, so a noisy supercell still
        reduces whenever it would match its primitive cell.

    Examples
    --------
    >>> m = Matcher()
    >>> m.fit(structure_a, structure_b)
    True
    """

    def __init__(self, ltol: float = 0.2, stol: float = 0.3, angle_tol: float = 5.0,
                 primitive_cell: bool = True, scale: bool = True, symprec: Optional[float] = None):
        self.ltol, self.stol, self.angle_tol = ltol, stol, angle_tol
        self.primitive_cell, self.scale, self.symprec = primitive_cell, scale, symprec
        self._core = CoreMatcher(ltol, stol, angle_tol, primitive_cell, scale, symprec)

    def fit(self, a: Any, b: Any) -> bool:
        """Return True if ``a`` and ``b`` match within the tolerances (stops at the first match)."""
        return self._core.fit(to_raw(a), to_raw(b))

    def get_rms_dist(self, a: Any, b: Any) -> Optional[Tuple[float, float]]:
        """Best-match displacements.

        Returns
        -------
        tuple or None
            ``(rms, max_dist)`` of the lowest-RMS match, in units of (V/N)^(1/3),
            or ``None`` if the structures do not match.
        """
        return self._core.rms_dist(to_raw(a), to_raw(b), False)

    def group_labels(self, structures: Sequence[Any]) -> List[int]:
        """Group structures and return labels.

        Each structure is compared with the representatives (first members) of the
        existing groups of the same composition and joins the first one it matches.

        Returns
        -------
        list of int
            For each input structure, the index of its group's representative.
        """
        return self._core.group([to_raw(s) for s in structures])

    def group_structures(self, structures: Sequence[Any]) -> List[List[Any]]:
        """Group like pymatgen's StructureMatcher.group_structures (groups in first-seen order)."""
        return _groups_from_labels(structures, self.group_labels(structures))

    def _raw(self, s: Any):
        return to_raw(s)


class MoleculeMatcher:
    """Matcher for molecules and other finite structures (no periodicity).

    Two molecules match when, after the best rotation, translation and ordering of
    atoms of each element, their root-mean-square deviation is at most ``rmsd_tol``.

    Parameters
    ----------
    rmsd_tol
        RMSD tolerance in Å.
    allow_reflection
        Also try mirror images, so that enantiomers match.

    Examples
    --------
    >>> from ase.build import molecule
    >>> mm = MoleculeMatcher(rmsd_tol=0.1)
    >>> mm.fit(molecule("CH3CH2OH"), molecule("CH3OCH3"))
    False
    """

    def __init__(self, rmsd_tol: float = 0.1, allow_reflection: bool = False):
        self.rmsd_tol, self.allow_reflection = rmsd_tol, allow_reflection
        self._core = CoreMolMatcher(rmsd_tol, allow_reflection)

    def fit(self, a: Any, b: Any) -> bool:
        """Return True if the RMSD between ``a`` and ``b`` is within ``rmsd_tol``."""
        return self._core.fit(to_raw_molecule(a), to_raw_molecule(b))

    def get_rmsd(self, a: Any, b: Any) -> Optional[float]:
        """Lowest RMSD in Å found over rotations and atom orderings.

        Returns
        -------
        float or None
            The RMSD, or ``None`` if the compositions differ.
        """
        return self._core.rmsd(to_raw_molecule(a), to_raw_molecule(b))

    def group_labels(self, molecules: Sequence[Any]) -> List[int]:
        """For each molecule, the index of its group's representative."""
        return self._core.group([to_raw_molecule(s) for s in molecules])

    def group_structures(self, molecules: Sequence[Any]) -> List[List[Any]]:
        """Group matching molecules (groups in first-seen order)."""
        return _groups_from_labels(molecules, self.group_labels(molecules))

    def _raw(self, s: Any):
        return to_raw_molecule(s)


class Index:
    """A searchable set of structures: prepare once, query many times.

    Parameters
    ----------
    matcher
        :class:`Matcher` (crystals) or :class:`MoleculeMatcher` (molecules) whose
        tolerances are used; defaults to ``Matcher()``.
    structures
        Initial structures to add.
    """

    def __init__(self, matcher: Optional[Any] = None, structures: Iterable[Any] = ()):
        self.matcher = matcher or Matcher()
        core = CoreMolIndex if isinstance(self.matcher, MoleculeMatcher) else CoreIndex
        self._core = core(self.matcher._core)
        structures = list(structures)
        if structures:
            self.add(structures)

    def add(self, structures: Iterable[Any]) -> None:
        """Prepare and append structures; their indices continue from ``len(index)``."""
        self._core.add([self.matcher._raw(s) for s in structures])

    def __len__(self) -> int:
        return len(self._core)

    def query(self, s: Any) -> List[int]:
        """Indices of all stored structures that match ``s``."""
        return self._core.query(self.matcher._raw(s))

    def query_first(self, structures: Sequence[Any]) -> List[Optional[int]]:
        """For each query structure, lowest matching stored index (None if novel)."""
        return self._core.query_first_many([self.matcher._raw(s) for s in structures])
