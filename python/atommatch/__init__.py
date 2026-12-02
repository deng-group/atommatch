"""Fast structure matching for crystals and molecules.

Crystals (:class:`Matcher`) may be pymatgen ``Structure``, ASE ``Atoms``, or a
``(lattice, frac_coords, atomic_numbers)`` tuple (lattice vectors as rows).
Molecules (:class:`MoleculeMatcher`) may be pymatgen ``Molecule``, ASE ``Atoms``
(cell ignored), or a ``(positions, atomic_numbers)`` tuple.
"""

from __future__ import annotations

import os
from importlib.metadata import version as _version
from typing import Any, Iterable, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from ._core import (
    CoreIndex,
    CoreMatcher,
    CoreMolIndex,
    CoreMolMatcher,
    PreparedMolecule,
    PreparedStructure,
    _index_header,
)
from ._occupation import Occupation, _cluster_coords, _crystal_coords, _fixed_frame, _occupation, _reference

__version__ = _version("atommatch")

__all__ = ["Matcher", "MoleculeMatcher", "Index", "Transformation", "Occupation", "PreparedStructure", "PreparedMolecule",
           "to_raw", "to_raw_molecule"]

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


def _matrix(flat: np.ndarray, n: int, m: int) -> np.ndarray:
    return np.asarray(flat).reshape(n, m)


def _groups_from_labels(items: Sequence[Any], labels: List[int]) -> List[List[Any]]:
    groups: dict = {}
    for s, lab in zip(items, labels):
        groups.setdefault(lab, []).append(s)
    return list(groups.values())


class Transformation(NamedTuple):
    """How a structure ``b`` maps onto a structure ``a``, from :meth:`Matcher.get_transformation`.

    With lattices as rows (pymatgen's ``lattice.matrix``, ASE's ``cell``), ``S =
    supercell_matrix``, ``R = rotation`` and ``t = translation``:

    - ``S @ b_lattice`` is the supercell of ``b`` that matches ``a`` (pymatgen:
      ``b.make_supercell(S)``); ``|det S| = len(a) / len(b)``.
    - ``a_lattice ≈ S @ b_lattice @ R.T``, up to strain (and volume, when scaling).
    - ``a_frac[i] ≈ (b_frac[mapping[i]] + n) @ inv(S) + t`` modulo 1, for some integer
      vector ``n``.
    """

    supercell_matrix: np.ndarray
    """Integer 3×3 matrix ``S``."""
    translation: np.ndarray
    """Translation ``t``, in fractional coordinates of ``a``."""
    rotation: np.ndarray
    """Orthogonal 3×3 matrix ``R`` acting on Cartesian column vectors; determinant -1
    means ``a`` is a mirror image of ``b``."""
    mapping: np.ndarray
    """For each site ``i`` of ``a``, the index of its matched site in ``b``."""
    rms: float
    """RMS displacement, in units of (V/N)^(1/3)."""
    max_dist: float
    """Largest displacement, in units of (V/N)^(1/3)."""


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
    ignore_species
        Compare frameworks only: treat all atoms as the same element (like pymatgen's
        ``FrameworkComparator``). The primitive cell is then that of the framework, so
        any arrangement of elements on the same framework matches.
    attempt_supercell
        Also match structures whose primitive cells differ in size by an integer
        factor k (compositions k times apart), by comparing the larger one with all
        supercells of the smaller one that have k times its volume, as pymatgen's
        ``attempt_supercell``. Needed when a supercell no longer reduces to the primitive
        cell, for example because of distortions larger than ``symprec``. Grouping and
        :class:`Index` then compare structures with equal compositions per formula unit.

    Examples
    --------
    >>> m = Matcher()
    >>> m.fit(structure_a, structure_b)
    True
    """

    def __init__(self, ltol: float = 0.2, stol: float = 0.3, angle_tol: float = 5.0,
                 primitive_cell: bool = True, scale: bool = True, symprec: Optional[float] = None,
                 ignore_species: bool = False, attempt_supercell: bool = False,
                 *, _disable: Sequence[str] = ()):
        self.ltol, self.stol, self.angle_tol = ltol, stol, angle_tol
        self.primitive_cell, self.scale, self.symprec = primitive_cell, scale, symprec
        self.ignore_species, self.attempt_supercell = ignore_species, attempt_supercell
        self._core = CoreMatcher(ltol, stol, angle_tol, primitive_cell, scale, symprec, ignore_species,
                                 attempt_supercell, list(_disable))

    def prepare(self, structures: Sequence[Any]) -> List[PreparedStructure]:
        """Prepare structures once for repeated comparisons.

        Preparation (primitive cell, Niggli reduction, scaling, cached lattice vectors)
        is most of the cost of a single comparison. The returned handles can be passed
        anywhere a structure is accepted by this matcher (``fit``, ``get_rms_dist``,
        ``fit_matrix``, ``group_labels``, ``Index``) and are only valid for matchers with
        the same ``primitive_cell``, ``scale``, ``symprec``, ``stol`` and ``ignore_species``.

        Examples
        --------
        >>> ps = m.prepare(structures)
        >>> [m.fit(ps[0], p) for p in ps]
        """
        return self._core.prepare([self._raw(s) for s in structures])

    def fit(self, a: Any, b: Any) -> bool:
        """Return True if ``a`` and ``b`` match within the tolerances (stops at the first match)."""
        return self._core.fit(self._raw(a), self._raw(b))

    def get_rms_dist(self, a: Any, b: Any) -> Optional[Tuple[float, float]]:
        """Best-match displacements.

        Returns
        -------
        tuple or None
            ``(rms, max_dist)`` of the lowest-RMS match, in units of (V/N)^(1/3),
            or ``None`` if the structures do not match.
        """
        return self._core.rms_dist(self._raw(a), self._raw(b), False)

    def get_transformation(self, a: Any, b: Any) -> Optional[Transformation]:
        """How ``b`` maps onto ``a``: supercell matrix, translation, rotation and site mapping.

        The lowest-RMS match is returned. ``a`` may be a supercell of ``b`` (any integer
        multiple, whatever ``attempt_supercell`` says), but not the other way round.

        The transformation refers to the input sites, so it is computed on the cells as
        given, without primitive reduction (as pymatgen requires for
        ``get_transformation``). For a noisy supercell that matches only after reduction
        averages out its noise, ``fit`` can be True while this returns None.

        Parameters
        ----------
        a, b
            Structures (not prepared handles); ``a`` has at least as many sites.

        Returns
        -------
        Transformation or None
            See :class:`Transformation`; None if the structures do not match.

        Raises
        ------
        ValueError
            If ``a`` has fewer sites than ``b``.
        """
        if isinstance(a, PreparedStructure) or isinstance(b, PreparedStructure):
            raise TypeError("get_transformation needs the structures themselves, not prepared handles")
        r = self._core.transformation(to_raw(a), to_raw(b))
        if r is None:
            return None
        sc, t, rot, mapping, rms, max_dist = r
        return Transformation(np.array(sc, dtype=int), np.array(t), np.array(rot),
                              np.array(mapping, dtype=np.intp), rms, max_dist)

    def get_mapping(self, a: Any, b: Any) -> Optional[np.ndarray]:
        """For each site of ``a``, the index of its matched site in ``b`` (None if no match).

        Shorthand for ``get_transformation(a, b).mapping``. If ``a`` is a ``k``-fold
        supercell of ``b``, each site of ``b`` appears ``k`` times.
        """
        tr = self.get_transformation(a, b)
        return None if tr is None else tr.mapping

    def get_occupation(
        self, structure: Any, reference: Any, supercell_matrix: Any = None, translation: Any = None
    ) -> Optional[Occupation]:
        """Which sites of ``reference`` the atoms of ``structure`` occupy.

        Finds vacancies, substitutions and interstitials relative to an ideal parent, or
        checks that an ordered snapshot is a decoration of a disordered reference.
        ``structure``'s cell must be a supercell of ``reference``'s cell (any integer
        multiple of its volume, in any orientation and setting, possibly strained): for
        example a defect supercell of the parent, or a Monte Carlo or SQS cell of a
        disordered structure. Both cells are used as given (no primitive reduction). The
        multiple is taken from the lattice (the supercells that need the least change of
        shape, then of volume, to take the structure's cell), not by rounding the volume
        ratio, so large strained supercells are found.

        Atoms are matched to ideal sites by position: an atom is on a site if it is within
        ``stol`` times the ideal site spacing (V/N)^(1/3) of it, N being the number of ideal
        sites. Elements decide only between placements that put equally many atoms on
        sites, so a wrong element on a site is reported as a substitution rather than
        moved elsewhere. ``ltol``, ``angle_tol`` and ``scale`` apply to the lattice as in
        :meth:`fit`; ``primitive_cell``, ``symprec`` and ``ignore_species`` are not used.

        For a series of structures in the same cell (Monte Carlo frames, NEB images), find
        the supercell and translation once and pass them back for the others: then only the
        atoms are assigned, and every structure gets the same ideal sites in the same order.

        Parameters
        ----------
        structure
            Ordered structure (pymatgen ``Structure``, ASE ``Atoms`` or raw tuple).
        reference
            The ideal structure. A pymatgen ``Structure`` may be disordered: a site
            ``{"Li": 0.5}`` may hold Li or be empty, a site ``{"Na": 0.5, "K": 0.5}`` holds
            Na or K. ASE ``Atoms`` and raw tuples are ordered.
        supercell_matrix
            Use this supercell (as :attr:`Occupation.supercell_matrix`) instead of searching
            for one; it must fit the structure's lattice within ``ltol``. A symmetric
            reference has several equivalent supercells, so this also fixes the orientation.
        translation
            With ``supercell_matrix``: use this translation (as
            :attr:`Occupation.translation`) instead of searching for one.

        Returns
        -------
        Occupation or None
            See :class:`Occupation`. None if no supercell of the reference fits the
            structure's lattice, or fewer than half of the atoms sit on sites.

        Examples
        --------
        >>> occ = Matcher().get_occupation(defect_supercell, primitive_parent)
        >>> occ.vacancies, occ.substitutions, occ.interstitials
        >>> later = Matcher().get_occupation(frame, primitive_parent, occ.supercell_matrix, occ.translation)
        """
        if isinstance(structure, PreparedStructure) or isinstance(reference, PreparedStructure):
            raise TypeError("get_occupation needs the structures themselves, not prepared handles")
        ref, allowed, vacancy_ok = _reference(reference, to_raw, _crystal_coords)
        raw = to_raw(structure)
        fixed = _fixed_frame(supercell_matrix, translation)
        out = self._core.occupation(raw, (ref, allowed, vacancy_ok), *fixed)
        return None if out is None else _occupation(out, raw[2], allowed, vacancy_ok)

    def group_labels(self, structures: Sequence[Any]) -> List[int]:
        """Group structures and return labels.

        Each structure is compared with the representatives (first members) of the
        existing groups of the same composition and joins the first one it matches.

        Returns
        -------
        list of int
            For each input structure, the index of its group's representative.
        """
        return self._core.group([self._raw(s) for s in structures])

    def group_structures(self, structures: Sequence[Any]) -> List[List[Any]]:
        """Group like pymatgen's StructureMatcher.group_structures (groups in first-seen order)."""
        return _groups_from_labels(structures, self.group_labels(structures))

    def fit_matrix(self, structures: Sequence[Any], others: Optional[Sequence[Any]] = None) -> np.ndarray:
        """Boolean matrix ``M[i, j] = fit(structures[i], others[j])``, computed in parallel.

        Each structure is prepared once. With ``others=None`` the structures are
        compared with each other.
        """
        a = [self._raw(s) for s in structures]
        b = a if others is None else [self._raw(s) for s in others]
        return _matrix(self._core.fit_matrix(a, b), len(a), len(b))

    def get_rms_matrix(self, structures: Sequence[Any], others: Optional[Sequence[Any]] = None) -> np.ndarray:
        """Matrix of best-match RMS displacements (units of (V/N)^(1/3)); NaN where no match."""
        a = [self._raw(s) for s in structures]
        b = a if others is None else [self._raw(s) for s in others]
        return _matrix(self._core.rms_matrix(a, b), len(a), len(b))

    def _raw(self, s: Any):
        return s if isinstance(s, PreparedStructure) else to_raw(s)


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

    def __init__(self, rmsd_tol: float = 0.1, allow_reflection: bool = False, *, _disable: Sequence[str] = ()):
        self.rmsd_tol, self.allow_reflection = rmsd_tol, allow_reflection
        self._core = CoreMolMatcher(rmsd_tol, allow_reflection, list(_disable))

    def prepare(self, molecules: Sequence[Any]) -> List[PreparedMolecule]:
        """Prepare molecules once (centring, sorting, lower-bound invariants).

        Handles can be passed anywhere a molecule is accepted and do not depend on the
        tolerances, so any ``MoleculeMatcher`` can use them.
        """
        return self._core.prepare([self._raw(s) for s in molecules])

    def fit(self, a: Any, b: Any) -> bool:
        """Return True if the RMSD between ``a`` and ``b`` is within ``rmsd_tol``."""
        return self._core.fit(self._raw(a), self._raw(b))

    def get_rmsd(self, a: Any, b: Any) -> Optional[float]:
        """Lowest RMSD in Å found over rotations and atom orderings.

        Returns
        -------
        float or None
            The RMSD, or ``None`` if the compositions differ.
        """
        return self._core.rmsd(self._raw(a), self._raw(b))

    def get_occupation(self, molecule: Any, reference: Any, stol: float = 0.3) -> Optional[Occupation]:
        """Which sites of the reference cluster ``reference`` the atoms of ``molecule`` occupy.

        Finds vacancies, substitutions and interstitials (for example adatoms) relative to
        an ideal cluster or molecule, or checks that ``molecule`` is a decoration of a
        disordered reference. ``molecule`` is first moved onto ``reference`` by the rigid
        motion (and, with ``allow_reflection``, mirror) that puts the most atoms on sites.
        Atom counts may differ.

        Parameters
        ----------
        molecule
            Ordered molecule or cluster (pymatgen ``Molecule``, ASE ``Atoms`` or raw tuple).
        reference
            The ideal cluster. A pymatgen ``Molecule`` may be disordered (see
            :meth:`Matcher.get_occupation`).
        stol
            An atom is on a site if it is within ``stol`` times the reference's median
            nearest-neighbour distance of it.

        Returns
        -------
        Occupation or None
            See :class:`Occupation` (``site_coords`` are Cartesian, in ``molecule``'s
            frame). None if fewer than half of the atoms sit on sites.
        """
        if isinstance(molecule, PreparedMolecule) or isinstance(reference, PreparedMolecule):
            raise TypeError("get_occupation needs the molecules themselves, not prepared handles")
        ref, allowed, vacancy_ok = _reference(reference, to_raw_molecule, _cluster_coords)
        raw = to_raw_molecule(molecule)
        out = self._core.occupation(raw, (ref, allowed, vacancy_ok), stol)
        return None if out is None else _occupation(out, raw[1], allowed, vacancy_ok)

    def group_labels(self, molecules: Sequence[Any]) -> List[int]:
        """For each molecule, the index of its group's representative."""
        return self._core.group([self._raw(s) for s in molecules])

    def group_structures(self, molecules: Sequence[Any]) -> List[List[Any]]:
        """Group matching molecules (groups in first-seen order)."""
        return _groups_from_labels(molecules, self.group_labels(molecules))

    def fit_matrix(self, molecules: Sequence[Any], others: Optional[Sequence[Any]] = None) -> np.ndarray:
        """Boolean matrix ``M[i, j] = fit(molecules[i], others[j])``, computed in parallel."""
        a = [self._raw(s) for s in molecules]
        b = a if others is None else [self._raw(s) for s in others]
        return _matrix(self._core.fit_matrix(a, b), len(a), len(b))

    def get_rmsd_matrix(self, molecules: Sequence[Any], others: Optional[Sequence[Any]] = None) -> np.ndarray:
        """Matrix of best RMSDs in Å (NaN where compositions differ), e.g. for clustering."""
        a = [self._raw(s) for s in molecules]
        b = a if others is None else [self._raw(s) for s in others]
        return _matrix(self._core.rmsd_matrix(a, b), len(a), len(b))

    def _raw(self, s: Any):
        return s if isinstance(s, PreparedMolecule) else to_raw_molecule(s)


class Index:
    """A searchable set of structures: prepare once, query many times.

    Parameters
    ----------
    matcher
        :class:`Matcher` (crystals) or :class:`MoleculeMatcher` (molecules) whose
        tolerances are used; defaults to ``Matcher()``.
    structures
        Initial structures to add.

    Notes
    -----
    Stored structures are bucketed by composition; a query is compared, in parallel,
    with every stored structure of its composition.

    Examples
    --------
    >>> index = Index(Matcher(), known)
    >>> index.save("known.amidx")
    >>> index = Index.load("known.amidx")      # no preparation needed
    >>> index.query_first(candidates)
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

    def save(self, path: Union[str, os.PathLike]) -> None:
        """Write the prepared structures and the matcher settings to a file.

        The file stores each prepared cell (or centred molecule), so loading it skips
        preparation. Indices are kept: stored structure ``i`` is ``i`` after loading.
        """
        self._core.save(os.fspath(path))

    @classmethod
    def load(cls, path: Union[str, os.PathLike], matcher: Optional[Any] = None) -> "Index":
        """Read an index written by :meth:`save`.

        Parameters
        ----------
        path
            File written by :meth:`save`.
        matcher
            Matcher to query with. Default: one with the settings the index was saved
            with. For crystals it must prepare structures the same way (same
            ``primitive_cell``, ``scale``, ``symprec``, ``stol`` and ``ignore_species``); ``ltol`` and
            ``angle_tol`` may differ. Any :class:`MoleculeMatcher` works for molecules.

        Raises
        ------
        ValueError
            If the file is not an atommatch index, was written by an incompatible
            version, is of the other kind (crystal vs molecule), or ``matcher``
            prepares structures differently.
        """
        path = os.fspath(path)
        kind, settings = _index_header(path)
        if matcher is None:
            matcher = Matcher(**settings) if kind == "crystal" else MoleculeMatcher(**settings)
        core = CoreMolIndex if isinstance(matcher, MoleculeMatcher) else CoreIndex
        self = cls.__new__(cls)
        self.matcher = matcher
        self._core = core.load(path, matcher._core)
        return self
