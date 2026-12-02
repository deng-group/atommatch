"""Site occupation of a reference: the result type and the conversion of references,
which may be disordered (pymatgen sites with partial occupancies)."""

from __future__ import annotations

from typing import Any, List, NamedTuple, Optional, Tuple

import numpy as np

# A site whose occupancies sum to less than 1 - _OCCUPANCY_TOL may be empty. The
# tolerance absorbs rounding in occupancies read from files (e.g. 0.333 + 0.667).
_OCCUPANCY_TOL = 1e-3


class Occupation(NamedTuple):
    """Which sites of a reference a structure occupies, from :meth:`Matcher.get_occupation`
    or :meth:`MoleculeMatcher.get_occupation`.

    The *ideal sites* are the reference's sites placed in the structure: for a crystal,
    every image of a reference site in the structure's cell (a supercell of the reference
    cell), ordered by reference site and then by lattice point, so that their order depends
    on ``supercell_matrix`` only; for a cluster, the reference sites themselves. Each atom is on at most one
    ideal site and each ideal site holds at most one atom.
    """

    occupation: np.ndarray
    """For each ideal site, the atomic number of the atom on it, or 0 if it is empty."""
    site_index: np.ndarray
    """For each ideal site, the index of the reference site it is an image of."""
    site_coords: np.ndarray
    """Ideal-site positions in the structure's frame: fractional coordinates of the
    structure's cell for crystals, Cartesian coordinates (Å) for clusters."""
    mapping: np.ndarray
    """For each atom of the structure, its ideal site, or -1 for an interstitial."""
    distances: np.ndarray
    """For each atom, its distance in Å from its ideal site (NaN for interstitials)."""
    vacancies: np.ndarray
    """Empty ideal sites whose reference site is fully occupied."""
    substitutions: np.ndarray
    """Atoms on an ideal site that does not allow their element."""
    interstitials: np.ndarray
    """Atoms on no ideal site."""
    supercell_matrix: Optional[np.ndarray]
    """Crystals: integer matrix ``S`` such that ``S @ reference_lattice`` is the structure's
    cell, up to rotation and strain (pymatgen: ``reference.make_supercell(S)``). None
    for clusters."""
    translation: Optional[np.ndarray]
    """Crystals: fractional coordinates, in the structure's cell, of the reference's origin
    (where its lattice point at the origin lands). None for clusters. Passed back to
    :meth:`Matcher.get_occupation` with ``supercell_matrix``, it gives every structure of a
    series the same ideal sites in the same order."""

    @property
    def is_decoration(self) -> bool:
        """True if the structure is a valid decoration of the reference: every atom sits on
        a site that allows its element, and only sites with partial occupancy are empty.
        For an ordered reference, this means the structure has no defects."""
        return not (len(self.vacancies) or len(self.substitutions) or len(self.interstitials))


def _site_kinds(s: Any) -> Optional[Tuple[List[List[int]], List[bool]]]:
    """Allowed elements and vacancy flags per site of a pymatgen structure or molecule
    (None for other inputs, which are ordered)."""
    if not (hasattr(s, "sites") and hasattr(s, "cart_coords")):
        return None
    allowed, vacancy_ok = [], []
    for site in s:
        comp = site.species
        allowed.append([el.Z for el in comp])
        vacancy_ok.append(comp.num_atoms < 1 - _OCCUPANCY_TOL)
    return allowed, vacancy_ok


def _reference(s: Any, raw, coords) -> tuple:
    """``(raw sites, allowed elements, vacancy flags)`` for the core. ``raw`` converts an
    ordered input; ``coords`` gives the coordinate arrays of a pymatgen one."""
    kinds = _site_kinds(s)
    if kinds is None:
        r = raw(s)
        return r, [[int(z)] for z in r[-1]], [False] * len(r[-1])
    allowed, vacancy_ok = kinds
    first = np.array([a[0] for a in allowed], dtype=np.int32)
    return (*coords(s), first), allowed, vacancy_ok


def _crystal_coords(s):
    return np.ascontiguousarray(s.lattice.matrix, dtype=np.float64), np.ascontiguousarray(s.frac_coords, dtype=np.float64)


def _cluster_coords(s):
    return (np.ascontiguousarray(s.cart_coords, dtype=np.float64),)


def _occupation(out, numbers: np.ndarray, allowed: List[List[int]], vacancy_ok: List[bool]) -> Occupation:
    frame, site_ref, site_pos, site_of, distances = out
    supercell, translation = (None, None) if frame is None else frame
    site_ref = np.array(site_ref, dtype=np.intp)
    mapping = np.array([-1 if e is None else e for e in site_of], dtype=np.intp)
    on = np.flatnonzero(mapping >= 0)
    occ = np.zeros(len(site_ref), dtype=int)
    occ[mapping[on]] = numbers[on]
    flags = np.array(vacancy_ok, dtype=bool)
    vacancies = np.flatnonzero((occ == 0) & ~flags[site_ref])
    subs = [i for i in on if numbers[i] not in allowed[site_ref[mapping[i]]]]
    return Occupation(
        occupation=occ,
        site_index=site_ref,
        site_coords=np.array(site_pos, dtype=float).reshape(-1, 3),
        mapping=mapping,
        distances=np.array(distances, dtype=float),
        vacancies=vacancies,
        substitutions=np.array(subs, dtype=np.intp),
        interstitials=np.flatnonzero(mapping < 0),
        supercell_matrix=None if supercell is None else np.array(supercell, dtype=int),
        translation=None if translation is None else np.array(translation, dtype=float),
    )


def _fixed_frame(supercell_matrix: Any, translation: Any) -> Tuple[Any, Any]:
    """Supercell (nested int lists) and translation (float list) for the core, either None."""
    if supercell_matrix is None:
        if translation is not None:
            raise ValueError("translation needs supercell_matrix")
        return None, None
    s = np.asarray(supercell_matrix, dtype=float)
    if s.shape != (3, 3) or np.any(np.abs(s - np.round(s)) > 0) or round(abs(np.linalg.det(s))) == 0:
        raise ValueError("supercell_matrix must be a 3x3 integer matrix of nonzero determinant")
    if translation is None:
        return np.round(s).astype(int).tolist(), None
    t = np.asarray(translation, dtype=float)
    if t.shape != (3,):
        raise ValueError("translation must have 3 fractional coordinates")
    return np.round(s).astype(int).tolist(), t.tolist()
