import numpy as np
import pytest
from ase.build import molecule
from pymatgen.core import Molecule

import atommatch
from molgen import brute_force_rmsd, disguise_mol

NAMES = ["H2O", "NH3", "CH4", "CH3OH", "CH3CH2OH", "CH3OCH3", "C2H6", "CH3CHO", "CH3COOH", "C6H6", "CO2", "HCN"]
MM = atommatch.MoleculeMatcher(rmsd_tol=0.1)


@pytest.mark.parametrize("name", NAMES)
def test_rotated_permuted_copy(name):
    rng = np.random.default_rng(0)
    a = molecule(name)
    for _ in range(5):
        b = disguise_mol(a, rng)
        assert MM.fit(a, b)
        assert MM.get_rmsd(a, b) < 1e-6


def test_isomers_differ():
    a, b = molecule("CH3CH2OH"), molecule("CH3OCH3")
    assert not MM.fit(a, b)
    assert MM.get_rmsd(a, b) == pytest.approx(brute_force_rmsd(a, b), abs=1e-6)


def test_composition_mismatch():
    assert MM.get_rmsd(molecule("CH4"), molecule("NH3")) is None
    assert not MM.fit(molecule("CH4"), molecule("NH3"))


@pytest.mark.parametrize("name", ["CH3OH", "CH3CH2OH", "CH3OCH3", "C2H6", "CH3COOH"])
def test_global_minimum_vs_bruteforce(name):
    rng = np.random.default_rng(1)
    a = molecule(name)
    for noise in [0.02, 0.1, 0.2]:
        b = disguise_mol(a, rng, noise)
        assert MM.get_rmsd(a, b) == pytest.approx(brute_force_rmsd(a, b), abs=1e-6)


def test_fit_verdict_near_tolerance_vs_bruteforce():
    rng = np.random.default_rng(2)
    for name in ["CH3OH", "CH3CH2OH", "C2H6"]:
        a = molecule(name)
        for noise in [0.07, 0.1, 0.13]:
            for _ in range(3):
                b = disguise_mol(a, rng, noise)
                assert MM.fit(a, b) == (brute_force_rmsd(a, b) <= 0.1)


def test_reflection():
    # CHFClBr is chiral: its mirror image is a different molecule unless reflection is allowed.
    pos = np.array([[0, 0, 0], [0.63, 0.63, 0.63], [-0.75, -0.75, 0.75], [-0.9, 0.9, -0.9], [1.1, -1.1, -1.1]])
    a = (pos, [6, 1, 9, 17, 35])
    b = (pos * [-1, 1, 1], [6, 1, 9, 17, 35])
    assert not MM.fit(a, b)
    assert atommatch.MoleculeMatcher(rmsd_tol=0.1, allow_reflection=True).fit(a, b)


def test_input_types():
    a = molecule("CH3CH2OH")
    pm = Molecule(a.get_chemical_symbols(), a.positions)
    raw = (a.positions, a.numbers)
    assert MM.fit(a, pm) and MM.fit(pm, raw)


def test_group_and_index():
    rng = np.random.default_rng(3)
    base = [molecule(n) for n in ["CH3CH2OH", "CH3OCH3", "C2H6", "CH3OH"]]
    mols, truth = [], []
    for k, m in enumerate(base):
        for _ in range(4):
            mols.append(disguise_mol(m, rng, 0.01)); truth.append(k)
    order = rng.permutation(len(mols))
    mols = [mols[i] for i in order]; truth = [truth[i] for i in order]
    labels = MM.group_labels(mols)
    for i in range(len(mols)):
        for j in range(len(mols)):
            assert (labels[i] == labels[j]) == (truth[i] == truth[j])
    idx = atommatch.Index(MM, base)
    assert idx.query_first(mols) == truth
    assert idx.query(molecule("CH3OCH3")) == [1]
