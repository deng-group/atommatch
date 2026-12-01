"""Molecule helpers for tests and benchmarks."""
import itertools
import numpy as np


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def disguise_mol(atoms, rng, noise=0.0):
    """Rotated, translated, permuted copy with optional Gaussian noise (Å)."""
    b = atoms.copy()
    pos = b.get_positions() @ random_rotation(rng).T + rng.normal(scale=5, size=3)
    pos += rng.normal(scale=noise, size=pos.shape) if noise else 0
    b.set_positions(pos)
    return b[rng.permutation(len(b))]


def kabsch_rmsd(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    return np.sqrt(max((a ** 2).sum() + (b ** 2).sum() - 2 * s.sum(), 0) / len(a))


def brute_force_rmsd(a, b, reflect=False):
    """Exact minimum RMSD over all within-element orderings (small molecules only)."""
    pa, pb = a.get_positions(), b.get_positions()
    za, zb = a.numbers, b.numbers
    elems = sorted(set(za))
    ia = np.concatenate([np.where(za == e)[0] for e in elems])
    blocks = [np.where(zb == e)[0] for e in elems]
    best = np.inf
    for combo in itertools.product(*[itertools.permutations(bl) for bl in blocks]):
        ib = np.concatenate(combo)
        best = min(best, kabsch_rmsd(pa[ia], pb[ib]))
        if reflect:
            best = min(best, kabsch_rmsd(pa[ia], -pb[ib]))
    return best
