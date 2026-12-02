"""Saving and loading indexes, pickling handles, and index search against fit_matrix."""
import pickle

import numpy as np
import pytest
from ase.build import molecule
from pymatgen.core import Structure

import atommatch
from molgen import disguise_mol
from structgen import disguise, prototypes, random_structure

P = prototypes()


def crystal_set(rng, n_parents=8, copies=4):
    parents = [random_structure(rng, n_fu=2) for _ in range(n_parents)]
    parents += [P["rocksalt"], P["spinel"]]
    return [disguise(parents[i % len(parents)], rng, noise=0.05, strain=0.03 * (i % 3)) for i in range(len(parents) * copies)]


def molecule_set(rng, n=40):
    base = molecule("CH3CH2OH")
    out = []
    for i in range(n):
        a = base.copy()
        a.positions += rng.normal(scale=0.25, size=a.positions.shape)  # distinct conformer-like shapes
        out.append(a)
        out.append(disguise_mol(a, rng, noise=0.01))
    return out


def greedy_from_matrix(fit):
    """Greedy grouping (join the first matching representative) from a full fit matrix."""
    reps, labels = [], []
    for i in range(len(fit)):
        hit = next((r for r in reps if fit[r][i]), None)
        if hit is None:
            reps.append(i)
            hit = i
        labels.append(hit)
    return labels


def test_crystal_grouping_equals_full_comparison():
    rng = np.random.default_rng(10)
    s = crystal_set(rng)
    m = atommatch.Matcher()
    assert m.group_labels(s) == greedy_from_matrix(m.fit_matrix(s))


def test_molecule_grouping_equals_full_comparison():
    rng = np.random.default_rng(11)
    s = molecule_set(rng)
    mm = atommatch.MoleculeMatcher(rmsd_tol=0.1)
    labels = mm.group_labels(s)
    assert labels == greedy_from_matrix(mm.fit_matrix(s))
    assert 1 < len(set(labels)) < len(s)


def test_index_equals_full_comparison():
    rng = np.random.default_rng(12)
    s = crystal_set(rng)
    stored, queries = s[::2], s[1::2]
    m = atommatch.Matcher()
    index = atommatch.Index(m, stored)
    fit = m.fit_matrix(stored, queries)
    for j, q in enumerate(queries):
        expected = [i for i in range(len(stored)) if fit[i][j]]
        assert index.query(q) == expected
        assert index.query_first([q]) == [expected[0] if expected else None]


def test_unscaled_matcher_still_groups_correctly():
    rng = np.random.default_rng(13)
    s = crystal_set(rng, n_parents=4, copies=3)
    m = atommatch.Matcher(scale=False)
    assert m.group_labels(s) == greedy_from_matrix(m.fit_matrix(s))


def test_crystal_index_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(14)
    s = crystal_set(rng)
    m = atommatch.Matcher(ltol=0.25, angle_tol=4.0, symprec=0.05)
    index = atommatch.Index(m, s[:20])
    path = tmp_path / "crystals.amidx"
    index.save(path)

    loaded = atommatch.Index.load(path)
    assert len(loaded) == 20
    assert isinstance(loaded.matcher, atommatch.Matcher)
    lm = loaded.matcher
    assert (lm.ltol, lm.stol, lm.angle_tol, lm.symprec) == (0.25, 0.3, 4.0, 0.05)
    assert loaded.query_first(s[20:]) == index.query_first(s[20:])
    for q in s[20:26]:
        assert loaded.query(q) == index.query(q)

    # an explicit matcher with the same preparation but other lattice tolerances is fine
    other = atommatch.Index.load(str(path), atommatch.Matcher(ltol=0.1, symprec=0.05))
    assert len(other) == 20
    loaded.add(s[20:22])
    assert len(loaded) == 22


def test_crystal_index_load_rejects_other_preparation(tmp_path):
    path = tmp_path / "c.amidx"
    atommatch.Index(atommatch.Matcher(), [P["rocksalt"]]).save(path)
    for bad in (atommatch.Matcher(stol=0.4), atommatch.Matcher(primitive_cell=False), atommatch.Matcher(symprec=0.1),
                atommatch.Matcher(ignore_species=True)):
        with pytest.raises(ValueError, match="preparation options"):
            atommatch.Index.load(path, bad)
    with pytest.raises(ValueError, match="crystal index"):
        atommatch.Index.load(path, atommatch.MoleculeMatcher())


def test_molecule_index_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(15)
    s = molecule_set(rng, n=20)
    mm = atommatch.MoleculeMatcher(rmsd_tol=0.2, allow_reflection=True)
    index = atommatch.Index(mm, s[:20])
    path = tmp_path / "mols.amidx"
    index.save(path)
    loaded = atommatch.Index.load(path)
    assert isinstance(loaded.matcher, atommatch.MoleculeMatcher)
    assert (loaded.matcher.rmsd_tol, loaded.matcher.allow_reflection) == (0.2, True)
    assert loaded.query_first(s[20:]) == index.query_first(s[20:])
    with pytest.raises(ValueError, match="molecule index"):
        atommatch.Index.load(path, atommatch.Matcher())
    # any molecule matcher may query a molecule index
    assert len(atommatch.Index.load(path, atommatch.MoleculeMatcher(rmsd_tol=0.05))) == 20


def test_load_rejects_bad_files(tmp_path):
    junk = tmp_path / "junk.amidx"
    junk.write_bytes(b"definitely not an index")
    with pytest.raises(ValueError, match="not an atommatch index"):
        atommatch.Index.load(junk)
    good = tmp_path / "good.amidx"
    atommatch.Index(atommatch.Matcher(), [P["rocksalt"], P["spinel"]]).save(good)
    data = good.read_bytes()
    cut = tmp_path / "cut.amidx"
    cut.write_bytes(data[:-5])
    with pytest.raises(ValueError, match="end of data"):
        atommatch.Index.load(cut)
    with pytest.raises(FileNotFoundError):
        atommatch.Index.load(tmp_path / "missing.amidx")


def test_prepared_handles_pickle():
    m = atommatch.Matcher()
    ps = m.prepare([P["rocksalt"], P["spinel"]])
    back = pickle.loads(pickle.dumps(ps))
    assert [len(p) for p in back] == [len(p) for p in ps]
    assert back[1].composition == ps[1].composition
    assert m.fit(back[1], P["spinel"]) and m.get_rms_dist(back[1], ps[1])[0] < 1e-12
    with pytest.raises(ValueError):  # options travel with the handle
        atommatch.Matcher(stol=0.5).fit(back[0], P["rocksalt"])

    mm = atommatch.MoleculeMatcher()
    eth = molecule("CH3CH2OH")
    h = mm.prepare([eth])[0]
    h2 = pickle.loads(pickle.dumps(h))
    assert len(h2) == len(h) and h2.composition == h.composition
    assert mm.get_rmsd(h2, eth) == pytest.approx(0.0, abs=1e-9)


def test_framework_index_roundtrip(tmp_path):
    path = tmp_path / "f.amidx"
    m = atommatch.Matcher(ignore_species=True)
    atommatch.Index(m, [P["spinel"], P["rocksalt"]]).save(path)
    idx = atommatch.Index.load(path)
    assert idx.matcher.ignore_species
    sp = list(P["spinel"].species)
    sp[0], sp[-1] = sp[-1], sp[0]
    assert idx.query(Structure(P["spinel"].lattice, sp, P["spinel"].frac_coords)) == [0]
