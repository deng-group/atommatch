"""Matcher.get_occupation and MoleculeMatcher.get_occupation: defects relative to a
reference, decorations of disordered references, and agreement with pymatgen's subset
matching."""
import numpy as np
import pytest
from ase import Atoms
from ase.cluster import Icosahedron
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Molecule, Structure

import atommatch
from molgen import disguise_mol
from structgen import disguise, prototypes, random_structure

M = atommatch.Matcher()
MM = atommatch.MoleculeMatcher()


def frac_distances(s, occ):
    """Distance (Å) of each on-site atom of crystal `s` from its ideal site."""
    on = occ.mapping >= 0
    d = s.frac_coords[on] - occ.site_coords[occ.mapping[on]]
    return np.linalg.norm((d - np.round(d)) @ s.lattice.matrix, axis=1)


def with_labels(s):
    s = s.copy()
    s.add_site_property("ref", list(range(len(s))))
    return s


def test_vacancies_agree_with_pymatgen_subset_mapping():
    # pymatgen's get_mapping(superset, subset) with allow_subset maps each atom of the
    # defective cell to a site of the full supercell; low symmetry makes it unique.
    rng = np.random.default_rng(0)
    pm = StructureMatcher(primitive_cell=False, allow_subset=True)
    for trial in range(6):
        prim = with_labels(random_structure(rng, ("Li", "Li", "O", "Fe"), n_fu=1))
        full = prim.copy()
        full.make_supercell([[2, 0, 0], [0, 1, 0], [0, 0, 2]] if trial % 2 else [[1, 1, 0], [-1, 1, 0], [0, 0, 1]])
        gone = rng.choice(len(full), size=2, replace=False)
        d = full.copy()
        d.remove_sites(list(gone))
        d = disguise(d, rng, noise=0.05)
        occ = M.get_occupation(d, prim)
        assert occ is not None and len(occ.interstitials) == 0 and len(occ.substitutions) == 0
        assert len(occ.vacancies) == 2
        ref = pm.get_mapping(full, d)
        assert ref is not None
        # Same reference site for every atom, and the same reference sites left empty.
        assert np.array_equal(occ.site_index[occ.mapping], np.array(full.site_properties["ref"])[ref]), trial
        assert sorted(occ.site_index[occ.vacancies]) == sorted(np.array(full.site_properties["ref"])[gone])
        assert np.allclose(frac_distances(d, occ), occ.distances, atol=1e-9)


def rocksalt_with_defects(rng):
    prim = prototypes()["rocksalt"].get_primitive_structure()
    s = prim.copy()
    s.make_supercell([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])  # conventional cell, 8 atoms
    s.make_supercell(2)  # 64 atoms
    s.remove_sites([0])  # vacancy
    s.replace(1, "K")  # substitution
    s.append("Li", [0.125, 0.125, 0.125])  # tetrahedral interstitial
    return prim, disguise(s, rng, noise=0.1)


def test_vacancy_substitution_and_interstitial():
    prim, s = rocksalt_with_defects(np.random.default_rng(1))
    occ = M.get_occupation(s, prim)
    assert len(occ.occupation) == 64 and round(abs(np.linalg.det(occ.supercell_matrix))) == 32
    assert [str(s[i].specie) for i in occ.interstitials] == ["Li"]
    assert [str(s[i].specie) for i in occ.substitutions] == ["K"]
    assert len(occ.vacancies) == 1 and occ.occupation[occ.vacancies[0]] == 0
    assert not occ.is_decoration
    # Documented relations: occupation, mapping, distances and coordinates agree.
    on = np.flatnonzero(occ.mapping >= 0)
    assert np.array_equal(occ.occupation[occ.mapping[on]], np.array(s.atomic_numbers)[on])
    assert np.isnan(occ.distances[occ.interstitials]).all()
    assert np.allclose(frac_distances(s, occ), occ.distances[on], atol=1e-9)
    assert occ.distances[on].max() < 0.2
    assert np.bincount(occ.site_index, minlength=2).tolist() == [32, 32]
    # S @ reference lattice has the structure's lattice parameters (it is rotated).
    sup = Lattice(occ.supercell_matrix @ prim.lattice.matrix)
    assert np.allclose(sorted(sup.abc), sorted(s.lattice.abc), rtol=0.05)


def test_perfect_supercell_is_a_decoration_of_itself():
    rng = np.random.default_rng(2)
    for name in ("spinel", "corundum", "wurtzite"):
        p = prototypes()[name]
        s = disguise(p, rng, noise=0.05, supercell=[[1, 1, 0], [-1, 1, 0], [0, 0, 1]])
        occ = M.get_occupation(s, p)
        assert occ.is_decoration and (occ.mapping >= 0).all(), name


def test_disordered_reference():
    # Li half occupied on a simple-cubic sublattice, O full on the other.
    ref = Structure(Lattice.cubic(4.2), [{"Li": 0.5}, "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    snap = ref.copy()
    snap.make_supercell(2)
    li = [i for i, site in enumerate(snap) if site.species.elements[0].symbol == "Li"]
    for i in li:
        snap.replace(i, "Li")
    snap.remove_sites(li[::2])
    snap = disguise(snap, np.random.default_rng(3), noise=0.05)
    occ = M.get_occupation(snap, ref)
    assert occ.is_decoration and len(occ.vacancies) == 0
    assert (occ.occupation == 0).sum() == 4  # the empty Li sites are allowed to be empty
    # An O vacancy is a defect; Na on a Li site is a substitution.
    bad = snap.copy()
    bad.remove_sites([next(i for i, site in enumerate(bad) if site.specie.symbol == "O")])
    bad.replace(next(i for i, site in enumerate(bad) if site.specie.symbol == "Li"), "Na")
    occ = M.get_occupation(bad, ref)
    assert len(occ.vacancies) == 1 and len(occ.substitutions) == 1 and not occ.is_decoration
    # Mixed site: Na or K, never empty.
    mixed = Structure(Lattice.cubic(4.2), [{"Na": 0.5, "K": 0.5}, "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    s = Structure(Lattice.cubic(4.2), ["K", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert M.get_occupation(s, mixed).is_decoration


def test_strained_supercells():
    # GitHub issue 1: the volume ratio of k cells strained by e is k (1 + e)^3, which
    # rounds to another integer for large k; the supercell must still be found, quickly.
    ref = Structure(Lattice.orthorhombic(3.0, 3.6, 4.2), [{"Li": 0.5}, {"Li": 0.5}], [[0, 0, 0], [0.5, 0.3, 0.5]])
    ordered = Structure(ref.lattice, ["Li", "Li"], ref.frac_coords)
    matcher = atommatch.Matcher(ltol=0.2, angle_tol=5)
    for shape in ([3, 2, 2], [4, 4, 4]):
        cell = ordered.copy()
        cell.make_supercell(shape)
        for strain in (1.005, 1.01, 1.02, 0.98):
            strained = Structure(Lattice(cell.lattice.matrix * strain), cell.species, cell.frac_coords)
            occ = matcher.get_occupation(strained, ref)
            assert occ is not None and len(occ.occupation) == len(cell), (shape, strain)
            assert occ.is_decoration and round(abs(np.linalg.det(occ.supercell_matrix))) == np.prod(shape)
    # With defects, sheared, in another setting: rock salt 3x3x3 (k = 27 conventional cells).
    rocksalt = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.2), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    cell = rocksalt * (3, 3, 3)
    cell.remove_sites([3])
    cell.append("Na", [0.25 / 3] * 3)
    deform = np.array([[1.02, 0.03, 0], [0, 1.02, 0], [0, 0, 1.02]])
    s = disguise(Structure(Lattice(cell.lattice.matrix @ deform), cell.species, cell.frac_coords), np.random.default_rng(5), noise=0.05)
    occ = M.get_occupation(s, rocksalt)
    assert (len(occ.occupation), len(occ.vacancies), len(occ.substitutions), len(occ.interstitials)) == (216, 1, 0, 1)


def test_known_supercell_and_translation():
    # GitHub issue 2: frames of one cell, read in the orientation they were built in, with
    # the same ideal sites in the same order, the supercell and translation found once.
    ref = Structure(Lattice.cubic(4.0), [{"Li": 0.5}, "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    shape = np.diag([3, 3, 3])
    full = Structure(ref.lattice, ["Li", "O"], ref.frac_coords) * (3, 3, 3)
    rng = np.random.default_rng(2)

    def frame():
        s = full.copy()
        s.remove_sites(list(rng.choice(27, size=10, replace=False)))  # Li sites come first
        s.perturb(0.05)
        return Structure(s.lattice, s.species, (s.frac_coords + 0.1) % 1)  # shifted origin

    first = M.get_occupation(frame(), ref, supercell_matrix=shape)
    assert np.array_equal(first.supercell_matrix, shape) and first.is_decoration
    for _ in range(3):
        s = frame()
        found = M.get_occupation(s, ref)
        again = M.get_occupation(s, ref, first.supercell_matrix, first.translation)
        assert np.array_equal(again.site_coords, first.site_coords)
        assert np.array_equal(again.site_index, first.site_index)
        assert again.is_decoration and frac_distances(s, again).max() < 0.2
        # Every atom on the site the full search puts it on (up to the re-centring of the
        # translation on this frame's atoms, which a fixed translation leaves out).
        d = found.site_coords[found.mapping] - again.site_coords[again.mapping]
        assert np.abs(d - np.round(d)).max() < 0.01
    assert M.get_occupation(s, ref, supercell_matrix=np.diag([3, 3, 2])) is None
    with pytest.raises(ValueError, match="needs supercell_matrix"):
        M.get_occupation(s, ref, translation=first.translation)
    with pytest.raises(ValueError, match="integer"):
        M.get_occupation(s, ref, supercell_matrix=np.eye(3) * 2.5)


def test_no_match_and_bad_arguments():
    rocksalt = prototypes()["rocksalt"]
    long = Structure(Lattice.tetragonal(2.5, 20), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert M.get_occupation(long, rocksalt) is None
    with pytest.raises(TypeError, match="prepared"):
        M.get_occupation(M.prepare([rocksalt])[0], rocksalt)


def labelled_icosahedron(rng):
    ico = Icosahedron("Cu", 3)  # 55 atoms
    ico.symbols = rng.choice(["Cu", "Ag", "Au"], size=len(ico))  # random: a unique mapping
    return ico


def test_cluster_defects():
    rng = np.random.default_rng(4)
    ico = labelled_icosahedron(rng)
    x = ico.copy()
    del x[[3, 30]]  # two vacancies
    x.symbols[7] = "Pt"  # a substitution
    far = int(np.argmax(np.linalg.norm(x.positions - x.positions.mean(0), axis=1)))
    adatom = x.positions[far] * 1.4 - x.positions.mean(0) * 0.4
    x += Atoms("Cu", positions=[adatom])
    x = disguise_mol(x, rng, noise=0.03)
    occ = MM.get_occupation(x, ico)
    assert sorted(occ.vacancies.tolist()) == [3, 30]
    assert [x.symbols[i] for i in occ.interstitials] == ["Cu"]
    assert [x.symbols[i] for i in occ.substitutions] == ["Pt"]
    assert len(occ.interstitials) == 1 and occ.supercell_matrix is None
    on = np.flatnonzero(occ.mapping >= 0)
    assert np.allclose(np.linalg.norm(x.positions[on] - occ.site_coords[occ.mapping[on]], axis=1), occ.distances[on])
    assert occ.distances[on].max() < 0.2


def test_cluster_mirror_and_tolerance():
    rng = np.random.default_rng(5)
    pos = rng.uniform(-4, 4, size=(10, 3))
    ref = (pos, np.array([6, 7, 8, 6, 7, 8, 6, 7, 8, 1]))
    mirror = (-pos, ref[1])
    assert atommatch.MoleculeMatcher(allow_reflection=True).get_occupation(mirror, ref).is_decoration
    got = MM.get_occupation(mirror, ref)
    assert got is None or not got.is_decoration
    noisy = (pos + rng.normal(scale=0.15, size=pos.shape), ref[1])
    assert MM.get_occupation(noisy, ref, stol=0.5).is_decoration
    strict = MM.get_occupation(noisy, ref, stol=0.01)
    assert strict is None or len(strict.interstitials) > 0


def test_disordered_cluster_reference():
    ref = Molecule([{"Pt": 0.5, "Pd": 0.5}, "Au", {"Au": 0.5}], [[0, 0, 0], [2.7, 0, 0], [0, 2.7, 0]])
    x = Molecule(["Pd", "Au"], [[5, 5, 5], [5, 7.7, 5]])
    occ = MM.get_occupation(x, ref)
    # Au fits on site 1 and on site 2 equally well; only site 2 may stay empty.
    assert occ.is_decoration and occ.occupation.tolist() == [46, 79, 0]
