import numpy as np
import pytest
from pymatgen.analysis.structure_matcher import FrameworkComparator, StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

import atommatch
from structgen import disguise, prototypes, random_structure

PROTOS = prototypes()
M = atommatch.Matcher()


@pytest.mark.parametrize("name", list(PROTOS))
def test_self_disguised(name):
    rng = np.random.default_rng(0)
    s = PROTOS[name]
    for _ in range(5):
        assert M.fit(s, disguise(s, rng, noise=0.05))


@pytest.mark.parametrize("name", list(PROTOS))
def test_supercell(name):
    rng = np.random.default_rng(1)
    s = PROTOS[name]
    assert M.fit(s, disguise(s, rng, supercell=[[2, 0, 0], [0, 1, 1], [0, -1, 1]]))


@pytest.mark.parametrize("a,b", [("rocksalt", "zincblende"), ("rocksalt", "cscl"),
                                 ("wurtzite", "zno_zb"), ("rutile", "anatase")])
def test_distinct_polymorphs(a, b):
    assert not M.fit(PROTOS[a], PROTOS[b])


def test_input_types():
    s = PROTOS["perovskite"]
    atoms = AseAtomsAdaptor.get_atoms(s)
    raw = (s.lattice.matrix, s.frac_coords, [x.Z for x in s.species])
    assert M.fit(s, atoms) and M.fit(atoms, raw)


def test_rms_small_for_identical():
    s = PROTOS["spinel"]
    rms, mx = M.get_rms_dist(s, disguise(s, np.random.default_rng(2)))
    assert rms < 1e-6 and mx < 1e-6


def test_agrees_with_pymatgen_random_pairs():
    """Verdicts on noisy copies and unrelated random structures should agree with pymatgen."""
    rng = np.random.default_rng(3)
    sm = StructureMatcher()
    agree, total = 0, 0
    for _ in range(60):
        a = random_structure(rng, ("Li", "Li", "O"), n_fu=2)
        b = disguise(a, rng, noise=rng.choice([0.0, 0.1, 0.3, 0.6]), strain=0.02) if rng.random() < 0.6 \
            else random_structure(rng, ("Li", "Li", "O"), n_fu=2)
        agree += sm.fit(a, b) == M.fit(a, b)
        total += 1
    assert agree / total >= 0.9, f"agreement {agree}/{total}"


def test_group_and_index():
    rng = np.random.default_rng(4)
    names = list(PROTOS)
    structs, truth = [], []
    for k, n in enumerate(names):
        for _ in range(3):
            structs.append(disguise(PROTOS[n], rng, noise=0.02))
            truth.append(k)
    order = rng.permutation(len(structs))
    structs = [structs[i] for i in order]
    truth = [truth[i] for i in order]
    labels = M.group_labels(structs)
    # same label <=> same prototype
    for i in range(len(structs)):
        for j in range(len(structs)):
            assert (labels[i] == labels[j]) == (truth[i] == truth[j])
    idx = atommatch.Index(M, [PROTOS[n] for n in names])
    assert idx.query_first(structs) == truth
    assert idx.query(PROTOS["rutile"]) == [names.index("rutile")]


# ---------------------------------------------------------------- framework matching

def _swap_first(s, x, y):
    """`s` with the first `x` and the first `y` atom exchanged (an antisite pair)."""
    sp = list(s.species)
    i = next(k for k, e in enumerate(sp) if e.symbol == x)
    j = next(k for k, e in enumerate(sp) if e.symbol == y)
    sp[i], sp[j] = sp[j], sp[i]
    return Structure(s.lattice, sp, s.frac_coords)


def _framework_pairs():
    rng = np.random.default_rng(11)
    pairs = []
    for n, s in PROTOS.items():
        sp = list(s.species)
        rng.shuffle(sp)
        pairs.append((f"{n}-shuffled", s, disguise(Structure(s.lattice, sp, s.frac_coords), rng, noise=0.03)))
    pairs.append(("spinel-antisite", PROTOS["spinel"], _swap_first(PROTOS["spinel"], "Mg", "Al")))
    names = list(PROTOS)
    pairs += [(f"{x}-{y}", PROTOS[x], PROTOS[y]) for i, x in enumerate(names) for y in names[i + 1:]]
    return pairs


FRAMEWORK_PAIRS = _framework_pairs()


@pytest.mark.parametrize("name,a,b", FRAMEWORK_PAIRS, ids=[p[0] for p in FRAMEWORK_PAIRS])
def test_ignore_species_agrees_with_pymatgen_framework_comparator(name, a, b):
    # pymatgen finds primitive cells with species, so a reordering that breaks the
    # translations is only matched with attempt_supercell; atommatch reduces the framework.
    ref = StructureMatcher(comparator=FrameworkComparator(), attempt_supercell=True).fit(a, b)
    assert atommatch.Matcher(ignore_species=True).fit(a, b) == ref


def test_ignore_species_changes_only_the_species_test():
    spinel, antisite = PROTOS["spinel"], _swap_first(PROTOS["spinel"], "Mg", "Al")
    framework = atommatch.Matcher(ignore_species=True)
    assert not M.fit(spinel, antisite) and framework.fit(spinel, antisite)
    assert not framework.fit(PROTOS["rocksalt"], PROTOS["zincblende"])
    assert framework.group_labels([spinel, antisite, PROTOS["corundum"]]) == [0, 0, 2]
    assert framework.prepare([PROTOS["rocksalt"]])[0].composition == [(0, 1)]
    with pytest.raises(ValueError, match="ignore_species"):
        framework.fit(M.prepare([spinel])[0], antisite)


# ---------------------------------------------------------------- supercells

SUPERCELLS = [np.diag([2, 1, 1]), [[1, 1, 0], [-1, 1, 0], [0, 0, 1]], np.diag([1, 1, 3]), [[0, 1, 1], [1, 0, 1], [1, 1, 0]]]


def _supercell_pairs():
    """Noisy supercells, some too noisy to reduce to the primitive cell, plus supercells
    of a different structure with the same formula."""
    rng = np.random.default_rng(12)
    bases = [PROTOS[n] for n in ("rocksalt", "wurtzite", "perovskite", "corundum")]
    bases += [random_structure(rng, ("Li", "Li", "O"), n_fu=2) for _ in range(2)]
    pairs = []
    for i, s in enumerate(bases):
        for j, m in enumerate(SUPERCELLS):
            pairs.append((f"b{i}-sc{j}", s, disguise(s, rng, noise=[0.0, 0.1, 0.25, 0.4][(i + j) % 4], supercell=m)))
        pairs.append((f"b{i}-other", s, disguise(bases[(i + 1) % len(bases)], rng, supercell=SUPERCELLS[0])))
    return pairs


SUPERCELL_PAIRS = _supercell_pairs()


@pytest.mark.parametrize("name,a,b", SUPERCELL_PAIRS, ids=[p[0] for p in SUPERCELL_PAIRS])
def test_attempt_supercell_equals_pymatgen_on_the_same_cells(name, a, b):
    # Without primitive reduction both compare exactly the same cells: same verdict, and
    # the same RMS (pymatgen's lattice average and ours coincide without strain).
    r = atommatch.Matcher(attempt_supercell=True, primitive_cell=False).get_rms_dist(a, b)
    ref = StructureMatcher(attempt_supercell=True, primitive_cell=False).get_rms_dist(a, b)
    assert (r is None) == (ref is None)
    if r is not None:
        assert r[0] == pytest.approx(ref[0], abs=1e-8)


@pytest.mark.parametrize("name,a,b", SUPERCELL_PAIRS, ids=[p[0] for p in SUPERCELL_PAIRS])
def test_attempt_supercell_verdict_equals_pymatgen(name, a, b):
    # With primitive reduction the cells can differ (atommatch reduces noisy supercells
    # that pymatgen keeps, averaging out noise), so only the verdicts are compared.
    m = atommatch.Matcher(attempt_supercell=True)
    assert m.fit(a, b) == StructureMatcher(attempt_supercell=True).fit(a, b)
    assert m.fit(b, a) == m.fit(a, b)


def test_attempt_supercell_groups_and_indexes(tmp_path):
    rng = np.random.default_rng(13)
    s = PROTOS["rocksalt"]
    noisy = disguise(s, rng, noise=0.4, supercell=np.diag([2, 2, 1]))  # too noisy to reduce
    plain, sc = atommatch.Matcher(), atommatch.Matcher(attempt_supercell=True)
    assert len(sc.prepare([noisy])[0]) > len(sc.prepare([s])[0])
    assert not plain.fit(s, noisy) and sc.fit(s, noisy)
    assert sc.group_labels([s, PROTOS["cscl"], noisy]) == [0, 1, 0]
    assert plain.group_labels([s, PROTOS["cscl"], noisy]) == [0, 1, 2]
    idx = atommatch.Index(sc, [PROTOS["cscl"], s])
    assert idx.query(noisy) == [1] and idx.query_first([noisy]) == [1]
    idx.save(tmp_path / "sc.amidx")
    loaded = atommatch.Index.load(tmp_path / "sc.amidx")
    assert loaded.matcher.attempt_supercell and loaded.query(noisy) == [1]
