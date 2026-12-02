"""Matcher.get_transformation and get_mapping: the documented relations hold, and
mappings agree with pymatgen's get_mapping."""
import numpy as np
import pytest
from pymatgen.analysis.structure_matcher import StructureMatcher

import atommatch
from structgen import disguise, prototypes, random_structure

PROTOS = prototypes()
M = atommatch.Matcher()
SUPERCELLS = [None, [[2, 0, 0], [0, 1, 0], [0, 0, 1]], [[1, 1, 0], [-1, 1, 0], [0, 0, 2]]]


def site_errors(a, b, tr):
    """Cartesian distance (Å) of each site of `a` from its mapped site of `b` under `tr`."""
    y = (a.frac_coords - tr.translation) @ tr.supercell_matrix - b.frac_coords[tr.mapping]
    return np.linalg.norm((y - np.round(y)) @ b.lattice.matrix, axis=1)


@pytest.mark.parametrize("name", ["rocksalt", "wurtzite", "spinel", "corundum", "perovskite"])
@pytest.mark.parametrize("sc", range(len(SUPERCELLS)))
def test_documented_relations_hold(name, sc):
    rng = np.random.default_rng(sc)
    b = PROTOS[name]
    a = disguise(b, rng, noise=0.05 if sc == 2 else 0.0, supercell=SUPERCELLS[sc])
    tr = M.get_transformation(a, b)
    S, R = tr.supercell_matrix, tr.rotation
    k = len(a) // len(b)
    assert S.dtype.kind == "i" and round(abs(np.linalg.det(S))) == k
    assert np.allclose(S @ b.lattice.matrix @ R.T, a.lattice.matrix, atol=1e-8)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
    # Each site of `a` sits on an image of its mapped site; the worst one is max_dist.
    ls = (a.volume / len(a)) ** (1 / 3)
    assert site_errors(a, b, tr).max() == pytest.approx(tr.max_dist * ls, abs=1e-6)
    assert all(a.species[i] == b.species[j] for i, j in enumerate(tr.mapping))
    assert np.array_equal(np.bincount(tr.mapping, minlength=len(b)), np.full(len(b), k))
    # pymatgen builds the same supercell from S.
    sup = b.copy()
    sup.make_supercell(S)
    assert len(sup) == len(a)
    # Same cells as get_rms_dist without primitive reduction: same RMS.
    same_cells = atommatch.Matcher(primitive_cell=False, attempt_supercell=True)
    assert tr.rms == pytest.approx(same_cells.get_rms_dist(a, b)[0], abs=1e-9)


def test_mapping_is_the_inverse_of_pymatgen_get_mapping():
    # pymatgen's get_mapping(superset, subset) gives, for each subset site, its index in the
    # superset; ours gives, for each site of a, its index in b. Low symmetry: unique answer.
    rng = np.random.default_rng(7)
    for _ in range(8):
        b = random_structure(rng, ("Li", "Li", "O"), n_fu=3)
        a = disguise(b, rng, noise=0.02)
        ours = M.get_mapping(a, b)
        ref = StructureMatcher(primitive_cell=False).get_mapping(a, b)
        assert np.array_equal(ref[ours], np.arange(len(a)))


def test_rms_matches_pymatgen_get_rms_dist_on_the_same_cells():
    rng = np.random.default_rng(8)
    for name in ("rocksalt", "corundum"):
        b = PROTOS[name]
        a = disguise(b, rng, noise=0.1, supercell=SUPERCELLS[1])
        ref = StructureMatcher(primitive_cell=False, attempt_supercell=True).get_rms_dist(a, b)
        assert M.get_transformation(a, b).rms == pytest.approx(ref[0], abs=1e-8)


def test_framework_mapping_pairs_different_elements():
    b = PROTOS["rocksalt"]
    sp = list(b.species)
    sp[0], sp[-1] = sp[-1], sp[0]  # antisite pair
    a = b.copy()
    for i, e in enumerate(sp):
        a.replace(i, e)
    assert M.get_transformation(a, b) is None
    tr = atommatch.Matcher(ignore_species=True).get_transformation(a, b)
    assert tr is not None and tr.max_dist < 1e-8


def test_no_match_and_bad_arguments():
    rng = np.random.default_rng(9)
    assert M.get_mapping(PROTOS["rocksalt"], PROTOS["zincblende"]) is None
    big = disguise(PROTOS["rocksalt"], rng, supercell=SUPERCELLS[1])
    with pytest.raises(ValueError, match="at least as many sites"):
        M.get_transformation(PROTOS["rocksalt"], big)
    with pytest.raises(TypeError, match="prepared"):
        M.get_mapping(M.prepare([big])[0], PROTOS["rocksalt"])
