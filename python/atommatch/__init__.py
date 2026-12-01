"""Fast crystal structure matching.

Structures may be pymatgen ``Structure``, ASE ``Atoms``, or a
``(lattice, frac_coords, atomic_numbers)`` tuple (lattice vectors as rows).
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ._core import CoreIndex, CoreMatcher

__all__ = ["Matcher", "Index", "to_raw"]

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
        Tolerance in Å used for primitive-cell detection.

    Examples
    --------
    >>> m = Matcher()
    >>> m.fit(structure_a, structure_b)
    True
    """

    def __init__(self, ltol: float = 0.2, stol: float = 0.3, angle_tol: float = 5.0,
                 primitive_cell: bool = True, scale: bool = True, symprec: float = 0.1):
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
        labels = self.group_labels(structures)
        groups: dict = {}
        for s, lab in zip(structures, labels):
            groups.setdefault(lab, []).append(s)
        return list(groups.values())


class Index:
    """A searchable set of structures: prepare once, query many times.

    Parameters
    ----------
    matcher
        Matcher whose tolerances are used; defaults to ``Matcher()``.
    structures
        Initial structures to add.
    """

    def __init__(self, matcher: Optional[Matcher] = None, structures: Iterable[Any] = ()):
        self.matcher = matcher or Matcher()
        self._core = CoreIndex(self.matcher._core)
        structures = list(structures)
        if structures:
            self.add(structures)

    def add(self, structures: Iterable[Any]) -> None:
        """Prepare and append structures; their indices continue from ``len(index)``."""
        self._core.add([to_raw(s) for s in structures])

    def __len__(self) -> int:
        return len(self._core)

    def query(self, s: Any) -> List[int]:
        """Indices of all stored structures that match ``s``."""
        return self._core.query(to_raw(s))

    def query_first(self, structures: Sequence[Any]) -> List[Optional[int]]:
        """For each query structure, lowest matching stored index (None if novel)."""
        return self._core.query_first_many([to_raw(s) for s in structures])
