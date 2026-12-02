"""Python API: input conversion, validation, options and Index behaviour."""
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule
from pymatgen.core import Lattice, Molecule, Structure

import atommatch
from structgen import disguise, prototypes

NACL = prototypes()["rocksalt"]


# ---------------------------------------------------------------- conversion

def test_to_raw_from_each_input_type():
    atoms = bulk("NaCl", "rocksalt", a=5.64)
    for s in (NACL, atoms, (NACL.lattice.matrix, NACL.frac_coords, [x.Z for x in NACL.species])):
        lat, frac, num = atommatch.to_raw(s)
        assert lat.shape == (3, 3) and lat.dtype == np.float64
        assert frac.shape == (len(num), 3) and frac.dtype == np.float64
        assert num.dtype == np.int32 and set(num) == {11, 17}


def test_to_raw_rejects_unknown_type_and_disorder():
    with pytest.raises(TypeError):
        atommatch.to_raw("POSCAR")
    disordered = Structure(Lattice.cubic(4), [{"Na": 0.5, "K": 0.5}], [[0, 0, 0]])
    with pytest.raises(ValueError, match="disordered"):
        atommatch.to_raw(disordered)


def test_to_raw_molecule_from_each_input_type():
    a = molecule("CH3CH2OH")
    for s in (a, Molecule(a.get_chemical_symbols(), a.positions), (a.positions, a.numbers)):
        pos, num = atommatch.to_raw_molecule(s)
        assert pos.shape == (9, 3) and num.dtype == np.int32
    with pytest.raises(TypeError):
        atommatch.to_raw_molecule(42)
    with pytest.raises(ValueError, match="disordered"):
        atommatch.to_raw_molecule(Molecule([{"C": 0.5, "Si": 0.5}], [[0, 0, 0]]))


@pytest.mark.parametrize("bad", [
    (np.eye(2), np.zeros((1, 3)), [1]),            # lattice not 3x3
    (np.eye(3), np.zeros((2, 3)), [1]),            # coords / numbers length mismatch
])
def test_crystal_shape_errors_raise(bad):
    with pytest.raises(ValueError):
        atommatch.Matcher().fit(NACL, bad)


def test_molecule_shape_errors_raise():
    with pytest.raises(ValueError):
        atommatch.MoleculeMatcher().fit((np.zeros((2, 3)), [1]), (np.zeros((1, 3)), [1]))


# ---------------------------------------------------------------- Matcher options

def test_defaults_and_attributes():
    m = atommatch.Matcher()
    assert (m.ltol, m.stol, m.angle_tol, m.primitive_cell, m.scale, m.symprec) == (0.2, 0.3, 5.0, True, True, None)


def test_primitive_cell_option():
    conv = NACL.copy()
    prim = NACL.get_primitive_structure()
    assert atommatch.Matcher().fit(conv, prim)
    assert not atommatch.Matcher(primitive_cell=False).fit(conv, prim)


def test_scale_option():
    big = NACL.copy()
    big.scale_lattice(NACL.volume * 1.3**3)
    assert atommatch.Matcher().fit(NACL, big)
    assert not atommatch.Matcher(scale=False).fit(NACL, big)


def test_explicit_symprec_overrides_auto():
    rng = np.random.default_rng(0)
    noisy = disguise(NACL, rng, noise=0.08)   # conventional cell, ~0.1-0.2 Å per-atom noise
    prim = NACL.get_primitive_structure()
    assert atommatch.Matcher().fit(prim, noisy)                    # auto symprec reduces it
    assert not atommatch.Matcher(symprec=0.01).fit(prim, noisy)    # too strict to reduce


def test_rms_dist_none_for_different_composition():
    kcl = NACL.copy()
    kcl.replace_species({"Na": "K"})
    assert atommatch.Matcher().get_rms_dist(NACL, kcl) is None
    assert not atommatch.Matcher().fit(NACL, kcl)


def test_group_structures_returns_original_objects_in_order():
    rng = np.random.default_rng(1)
    zb = prototypes()["zincblende"]
    structs = [NACL, zb, disguise(NACL, rng), disguise(zb, rng), NACL]
    groups = atommatch.Matcher().group_structures(structs)
    assert [len(g) for g in groups] == [3, 2]
    assert groups[0][0] is structs[0] and groups[1][0] is structs[1]
    assert atommatch.Matcher().group_labels(structs) == [0, 1, 0, 1, 0]


def test_group_empty_list():
    assert atommatch.Matcher().group_labels([]) == []
    assert atommatch.MoleculeMatcher().group_structures([]) == []


# ---------------------------------------------------------------- MoleculeMatcher

def test_molecule_matcher_defaults_and_group_structures():
    mm = atommatch.MoleculeMatcher()
    assert (mm.rmsd_tol, mm.allow_reflection) == (0.1, False)
    a, b = molecule("CH3CH2OH"), molecule("CH3OCH3")
    shifted = a.copy()
    shifted.positions += 2.0
    groups = mm.group_structures([a, b, shifted])
    assert [len(g) for g in groups] == [2, 1] and groups[0][1] is shifted


def test_molecule_ignores_cell_and_pbc():
    a = molecule("H2O")
    boxed = a.copy()
    boxed.cell = [3, 3, 3]
    boxed.pbc = True
    assert atommatch.MoleculeMatcher().fit(a, boxed)


# ---------------------------------------------------------------- Index

def test_index_empty_add_len_and_queries():
    idx = atommatch.Index()
    assert len(idx) == 0 and idx.query(NACL) == [] and idx.query_first([NACL]) == [None]
    idx.add([NACL, prototypes()["zincblende"]])
    idx.add([prototypes()["rutile"]])
    assert len(idx) == 3
    assert idx.query(disguise(NACL, np.random.default_rng(2))) == [0]
    assert idx.query_first([prototypes()["rutile"], prototypes()["anatase"]]) == [2, None]
    assert isinstance(idx.matcher, atommatch.Matcher)


def test_index_uses_given_matcher_tolerances():
    rng = np.random.default_rng(3)
    noisy = disguise(NACL, rng, noise=0.3)
    loose = atommatch.Index(atommatch.Matcher(stol=0.5), [NACL])
    strict = atommatch.Index(atommatch.Matcher(stol=0.02), [NACL])
    assert loose.query(noisy) == [0] and strict.query(noisy) == []


def test_molecule_index():
    mm = atommatch.MoleculeMatcher()
    idx = atommatch.Index(mm, [molecule("CH3CH2OH"), molecule("CH3OCH3")])
    assert len(idx) == 2
    probe = molecule("CH3OCH3")
    probe.rotate(50, "y")
    assert idx.query(probe) == [1]
    assert idx.query_first([probe, molecule("C2H6")]) == [1, None]


# ---------------------------------------------------------------- public surface

# The public API (AGENTS.md, rule 9). Adding a name is a deliberate API change: update
# this list and docs/api.md in the same commit.
PUBLIC_API = {
    "Index": ["add", "load", "query", "query_first", "save"],
    "Matcher": ["fit", "fit_matrix", "get_mapping", "get_occupation", "get_rms_dist", "get_rms_matrix", "get_transformation",
                "group_labels", "group_structures", "prepare"],
    "MoleculeMatcher": ["fit", "fit_matrix", "get_occupation", "get_rmsd", "get_rmsd_matrix", "group_labels",
                        "group_structures", "prepare"],
    "Occupation": ["distances", "interstitials", "is_decoration", "mapping", "occupation", "site_coords", "site_index",
                   "substitutions", "supercell_matrix", "translation", "vacancies"],
    "PreparedMolecule": ["composition"],
    "PreparedStructure": ["composition"],
    "Transformation": ["mapping", "max_dist", "rms", "rotation", "supercell_matrix", "translation"],
    "to_raw": None,
    "to_raw_molecule": None,
}


def test_public_api_is_unchanged():
    import inspect

    assert sorted(atommatch.__all__) == sorted(PUBLIC_API)
    for name, members in PUBLIC_API.items():
        obj = getattr(atommatch, name)
        if members is not None:
            assert inspect.isclass(obj)
            assert sorted(a for a in vars(obj) if not a.startswith("_")) == members, name
