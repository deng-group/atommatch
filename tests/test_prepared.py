"""Prepared handles and pairwise matrices."""
import numpy as np
import pytest
from ase.build import molecule

import atommatch
from molgen import disguise_mol
from structgen import disguise, prototypes

P = prototypes()
CRYSTALS = [P["rocksalt"], P["zincblende"], P["rutile"], P["anatase"]]


def copies(rng):
    return [disguise(s, rng, noise=0.03) for s in CRYSTALS]


def test_prepare_returns_handles_with_info():
    m = atommatch.Matcher()
    ps = m.prepare(CRYSTALS)
    assert all(isinstance(p, atommatch.PreparedStructure) for p in ps)
    assert len(ps[0]) == 2 and ps[0].composition == [(11, 1), (17, 1)]  # primitive rocksalt
    assert "PreparedStructure" in repr(ps[0])


def test_handles_give_same_results_as_structures():
    rng = np.random.default_rng(0)
    m = atommatch.Matcher()
    a, b = CRYSTALS, copies(rng)
    pa, pb = m.prepare(a), m.prepare(b)
    for i in range(len(a)):
        for j in range(len(b)):
            assert m.fit(pa[i], pb[j]) == m.fit(a[i], b[j]) == m.fit(pa[i], b[j])
    assert m.get_rms_dist(pa[0], pb[0]) == pytest.approx(m.get_rms_dist(a[0], b[0]))
    assert m.group_labels(pa + pb) == m.group_labels(a + b)


def test_fit_matrix_matches_fit():
    rng = np.random.default_rng(1)
    m = atommatch.Matcher()
    a, b = CRYSTALS, copies(rng) + [P["perovskite"]]
    M = m.fit_matrix(a, b)
    assert M.shape == (4, 5) and M.dtype == bool
    assert (M == np.array([[m.fit(x, y) for y in b] for x in a])).all()
    assert (M[:, :4] == np.eye(4, dtype=bool)).all() and not M[:, 4].any()
    S = m.fit_matrix(a)
    assert S.shape == (4, 4) and (S == np.eye(4, dtype=bool)).all()


def test_rms_matrix_nan_where_no_match():
    rng = np.random.default_rng(2)
    m = atommatch.Matcher()
    R = m.get_rms_matrix(CRYSTALS, copies(rng))
    assert R.shape == (4, 4)
    assert np.isfinite(np.diag(R)).all() and (np.diag(R) < 0.1).all()
    assert np.isnan(R[~np.eye(4, dtype=bool)]).all()


def test_handle_from_incompatible_matcher_is_rejected():
    ps = atommatch.Matcher(stol=0.3).prepare(CRYSTALS[:1])
    with pytest.raises(ValueError, match="different"):
        atommatch.Matcher(stol=0.2).fit(ps[0], CRYSTALS[0])
    with pytest.raises(ValueError, match="different"):
        atommatch.Matcher(primitive_cell=False).fit_matrix(ps)
    # same preparation options, different matching-only tolerances: allowed
    assert atommatch.Matcher(stol=0.3, ltol=0.1, angle_tol=3).fit(ps[0], CRYSTALS[0])


def test_index_accepts_handles():
    m = atommatch.Matcher()
    idx = atommatch.Index(m, m.prepare(CRYSTALS))
    assert len(idx) == 4
    assert idx.query(m.prepare([P["rutile"]])[0]) == [2]
    assert idx.query_first(m.prepare(copies(np.random.default_rng(3)))) == [0, 1, 2, 3]


def test_empty_matrices():
    m = atommatch.Matcher()
    assert m.fit_matrix([]).shape == (0, 0)
    assert m.fit_matrix(CRYSTALS, []).shape == (4, 0)


# ---------------------------------------------------------------- molecules

MOLS = [molecule(n) for n in ["CH3CH2OH", "CH3OCH3", "C2H6", "CH3OH"]]


def test_molecule_handles_and_matrices():
    rng = np.random.default_rng(4)
    mm = atommatch.MoleculeMatcher(rmsd_tol=0.1)
    ps = mm.prepare(MOLS)
    assert all(isinstance(p, atommatch.PreparedMolecule) for p in ps)
    assert len(ps[0]) == 9 and ps[0].composition == [(1, 6), (6, 2), (8, 1)]
    probes = [disguise_mol(m, rng, 0.01) for m in MOLS]
    F = mm.fit_matrix(ps, probes)
    assert (F == np.eye(4, dtype=bool)).all()
    R = mm.get_rmsd_matrix(MOLS)
    assert R.shape == (4, 4) and np.allclose(np.diag(R), 0, atol=1e-6)
    assert R[0, 1] == pytest.approx(mm.get_rmsd(MOLS[0], MOLS[1]))   # isomers: finite
    assert np.isnan(R[0, 2]) and np.isnan(R[2, 3])                   # different formula
    assert np.allclose(R, R.T, equal_nan=True)


def test_molecule_handles_work_across_tolerances():
    ps = atommatch.MoleculeMatcher(rmsd_tol=0.1).prepare(MOLS[:2])
    assert atommatch.MoleculeMatcher(rmsd_tol=1.0).fit(ps[0], ps[1])
    assert not atommatch.MoleculeMatcher(rmsd_tol=0.1).fit(ps[0], ps[1])
    idx = atommatch.Index(atommatch.MoleculeMatcher(), ps)
    assert idx.query(MOLS[1]) == [1]


def test_version_matches_package_metadata():
    from importlib.metadata import version

    assert atommatch.__version__ == version("atommatch")
    assert atommatch.__version__.count(".") >= 2
