import numpy as np
import pytest
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor

import xtalmatch
from structgen import disguise, prototypes, random_structure

PROTOS = prototypes()
M = xtalmatch.Matcher()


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
    idx = xtalmatch.Index(M, [PROTOS[n] for n in names])
    assert idx.query_first(structs) == truth
    assert idx.query(PROTOS["rutile"]) == [names.index("rutile")]
