"""Test-structure generators shared by tests and benchmarks."""
import numpy as np
from pymatgen.core import Lattice, Structure


def prototypes():
    return {
        "rocksalt": Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
        "zincblende": Structure.from_spacegroup("F-43m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.25, 0.25, 0.25]]),
        "cscl": Structure.from_spacegroup("Pm-3m", Lattice.cubic(3.2), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
        "wurtzite": Structure.from_spacegroup("P6_3mc", Lattice.hexagonal(3.25, 5.2), ["Zn", "O"], [[1/3, 2/3, 0], [1/3, 2/3, 0.382]]),
        "zno_zb": Structure.from_spacegroup("F-43m", Lattice.cubic(4.58), ["Zn", "O"], [[0, 0, 0], [0.25, 0.25, 0.25]]),
        "perovskite": Structure.from_spacegroup("Pm-3m", Lattice.cubic(3.9), ["Sr", "Ti", "O"], [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0]]),
        "rutile": Structure.from_spacegroup("P4_2/mnm", Lattice.tetragonal(4.59, 2.96), ["Ti", "O"], [[0, 0, 0], [0.305, 0.305, 0]]),
        "anatase": Structure.from_spacegroup("I4_1/amd", Lattice.tetragonal(3.78, 9.5), ["Ti", "O"], [[0, 0.75, 0.125], [0, 0.75, 0.3333]]),
        "spinel": Structure.from_spacegroup("Fd-3m", Lattice.cubic(8.08), ["Mg", "Al", "O"], [[0.125, 0.125, 0.125], [0.5, 0.5, 0.5], [0.263, 0.263, 0.263]]),
        "corundum": Structure.from_spacegroup("R-3c", Lattice.hexagonal(4.76, 12.99), ["Al", "O"], [[0, 0, 0.352], [0.306, 0, 0.25]]),
    }


def random_unimodular(rng, maxval=1):
    while True:
        m = rng.integers(-maxval, maxval + 1, size=(3, 3))
        if round(abs(np.linalg.det(m))) == 1:
            return m


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


def disguise(s: Structure, rng, noise=0.0, supercell=None, strain=0.0) -> Structure:
    """Same structure, different representation (+ optional noise/strain)."""
    s = s.copy()
    if supercell is not None:
        s.make_supercell(supercell)
    m = random_unimodular(rng)
    s = Structure(Lattice(m @ s.lattice.matrix), s.species, s.cart_coords, coords_are_cartesian=True, to_unit_cell=True)
    rot = random_rotation(rng)
    lat = s.lattice.matrix @ rot.T
    if strain:
        e = rng.normal(scale=strain, size=(3, 3))
        lat = lat @ (np.eye(3) + 0.5 * (e + e.T))
    frac = s.frac_coords + rng.random(3)
    perm = rng.permutation(len(s))
    out = Structure(Lattice(lat), [s.species[i] for i in perm], frac[perm])
    if noise:
        # same as Structure.perturb(noise) with its default min_distance=0 (each site
        # moves a uniform random distance in [0, noise] Å in a random direction), but
        # drawn from `rng` so that results are reproducible
        d = rng.normal(size=(len(out), 3))
        d *= rng.uniform(0, noise, size=(len(out), 1)) / np.linalg.norm(d, axis=1, keepdims=True)
        out = Structure(out.lattice, out.species, out.cart_coords + d, coords_are_cartesian=True)
    return out


def random_structure(rng, comp=("Li", "Li", "O"), n_fu=2, min_dist=1.2):
    """Random crystal with given formula unit, rejection-sampled for min distance."""
    species = list(comp) * n_fu
    while True:
        a, b, c = rng.uniform(3.5, 6.5, 3)
        al, be, ga = rng.uniform(70, 110, 3)
        try:
            lat = Lattice.from_parameters(a, b, c, al, be, ga)
        except Exception:
            continue
        s = Structure(lat, species, rng.random((len(species), 3)))
        if len(s) == 1 or s.distance_matrix[np.triu_indices(len(s), 1)].min() > min_dist:
            return s
