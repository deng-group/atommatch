"""Ablation switches (benchmark-only `_disable` hook): turning optimisations off must not
change answers. The equivalence tests run only in builds with the `ablation` feature
(`maturin develop --release --features ablation`)."""
import numpy as np
import pytest

import atommatch
from atommatch import _core
from molgen import disguise_mol
from structgen import disguise, prototypes, random_structure

ALL = _core._ablation_switches()
CRYSTAL = [n for n in ALL if not n.startswith("mol_")]
MOLECULE = [n for n in ALL if n.startswith("mol_")]
needs_ablation = pytest.mark.skipif(not ALL, reason="built without the ablation feature")


def test_unknown_switch_is_rejected():
    with pytest.raises(ValueError, match="unknown ablation switch"):
        atommatch.Matcher(_disable=["fast_mode"])


@pytest.mark.skipif(bool(ALL), reason="ablation build")
def test_default_build_rejects_switches():
    with pytest.raises(ValueError, match="ablation"):
        atommatch.Matcher(_disable=["screen"])


def crystal_pairs():
    rng = np.random.default_rng(3)
    p = prototypes()
    base = [p["rocksalt"], p["spinel"], p["corundum"]] + [random_structure(rng, n_fu=2) for _ in range(4)]
    out = []
    for a in base:
        out.append((a, disguise(a, rng, noise=0.05)))
        out.append((a, disguise(a, rng, noise=0.05, supercell=[[2, 0, 0], [0, 1, 0], [0, 0, 1]])))
        out.append((a, random_structure(rng, comp=[s.symbol for s in a.species][:3], n_fu=1)))
    return out


@needs_ablation
@pytest.mark.parametrize("disabled", [[n] for n in CRYSTAL] + [CRYSTAL])
def test_crystal_results_unchanged(disabled):
    ps = crystal_pairs()
    flat = [s for ab in ps for s in ab]
    m, plain = atommatch.Matcher(), atommatch.Matcher(_disable=disabled)
    assert [plain.fit(a, b) for a, b in ps] == [m.fit(a, b) for a, b in ps]
    for (a, b) in ps:
        r, r0 = plain.get_rms_dist(a, b), m.get_rms_dist(a, b)
        assert (r is None) == (r0 is None)
        if r is not None:
            assert r[0] == pytest.approx(r0[0], abs=1e-9)
    assert plain.group_labels(flat) == m.group_labels(flat)


@needs_ablation
@pytest.mark.parametrize("disabled", [[n] for n in MOLECULE] + [MOLECULE])
def test_molecule_verdicts_unchanged(disabled):
    from ase.build import molecule

    rng = np.random.default_rng(4)
    base = molecule("CH3CH2OH")
    mols = [disguise_mol(base, rng, noise=x) for x in np.linspace(0, 0.3, 24)]
    m, plain = atommatch.MoleculeMatcher(rmsd_tol=0.1), atommatch.MoleculeMatcher(rmsd_tol=0.1, _disable=disabled)
    assert plain.fit_matrix(mols).tolist() == m.fit_matrix(mols).tolist()
