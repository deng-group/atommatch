//! Shared fixtures for unit tests.

use crate::xtal::{shifts, Xtal};
use nalgebra::{Matrix3, Vector3};

/// Deterministic xorshift generator returning floats in [0, 1).
pub struct Rng(pub u64);

impl Rng {
    pub fn f(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn vec(&mut self) -> Vector3<f64> {
        Vector3::new(self.f() - 0.5, self.f() - 0.5, self.f() - 0.5)
    }

    pub fn perm(&mut self, n: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (self.f() * (i + 1) as f64) as usize;
            p.swap(i, j.min(i));
        }
        p
    }
}

/// Conventional rocksalt NaCl (8 atoms, primitive cell has 2).
pub fn rocksalt() -> Xtal {
    let fcc = [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]];
    let mut frac = Vec::new();
    let mut species = Vec::new();
    for f in fcc {
        frac.push(f);
        species.push(11);
        frac.push([(f[0] + 0.5) % 1.0, f[1], f[2]]);
        species.push(17);
    }
    Xtal::from_rows([[5.64, 0.0, 0.0], [0.0, 5.64, 0.0], [0.0, 0.0, 5.64]], frac, species)
}

/// Zincblende with the same composition and lattice as `rocksalt` (different structure).
pub fn zincblende() -> Xtal {
    let mut x = rocksalt();
    for (f, &s) in x.frac.iter_mut().zip(&x.species.clone()) {
        if s == 17 {
            *f = Vector3::new(f[0] - 0.5 + 0.25, f[1] + 0.25, f[2] + 0.25).map(|e| e - e.floor());
        }
    }
    x
}

/// Random triclinic structure with `n` atoms of three species, no two atoms closer than 1.2 Å.
pub fn random_xtal(rng: &mut Rng, n: usize) -> Xtal {
    let lat = Matrix3::new(
        4.0 + rng.f(), 0.4 * rng.f(), 0.3 * rng.f(),
        0.0, 4.5 + rng.f(), 0.4 * rng.f(),
        0.0, 0.0, 5.0 + rng.f(),
    );
    loop {
        let frac: Vec<Vector3<f64>> = (0..n).map(|_| Vector3::new(rng.f(), rng.f(), rng.f())).collect();
        let ok = (0..n).all(|i| {
            (0..i).all(|j| {
                let d = (frac[i] - frac[j]).map(|e| e - e.round());
                (lat * d).norm() > 1.2
            })
        });
        if ok {
            let species = (0..n).map(|i| [3, 8, 26][i % 3]).collect();
            return Xtal { lattice: lat, frac, species };
        }
    }
}

/// Same crystal in a different basis (unimodular `m`), rotated, shifted and re-ordered,
/// with optional Cartesian noise (Å, uniform in a cube of half-width `noise`).
pub fn disguise(x: &Xtal, m: &Matrix3<f64>, rng: &mut Rng, noise: f64) -> Xtal {
    let rot = *nalgebra::Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(rng.vec() + Vector3::new(0.1, 0.0, 0.0)), 2.0 * rng.f()).matrix();
    let lattice = rot * x.lattice * m;
    let minv = m.try_inverse().unwrap();
    let linv = lattice.try_inverse().unwrap();
    let shift = rng.vec();
    let perm = rng.perm(x.natoms());
    let frac = perm
        .iter()
        .map(|&i| {
            let f = minv * (x.frac[i] + shift);
            f + linv * (rng.vec() * (2.0 * noise))
        })
        .collect();
    Xtal { lattice, frac, species: perm.iter().map(|&i| x.species[i]).collect() }
}

pub const UNIMODULAR: [[f64; 9]; 3] = [
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
    [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0],
];

pub fn unimodular(k: usize) -> Matrix3<f64> {
    let m = Matrix3::from_row_slice(&UNIMODULAR[k % UNIMODULAR.len()]);
    assert!((m.determinant().abs() - 1.0).abs() < 1e-12, "fixture matrix {k} is not unimodular");
    m
}

/// Primitive spinel (Fd-3m, 14 atoms): its rarest species sits on a 2-atom orbit, so
/// symmetry-equivalent anchors matter.
pub fn spinel() -> Xtal {
    let sites: [([f64; 3], i32); 14] = [
        ([0.5, 0.5, 0.5], 13),
        ([0.25, 0.25, 0.25], 13),
        ([0.875, 0.375, 0.875], 12),
        ([0.875, 0.875, 0.375], 12),
        ([0.375, 0.875, 0.875], 12),
        ([0.875, 0.875, 0.875], 12),
        ([0.737, 0.789, 0.737], 8),
        ([0.013, 0.013, 0.961], 8),
        ([0.789, 0.737, 0.737], 8),
        ([0.013, 0.961, 0.013], 8),
        ([0.737, 0.737, 0.737], 8),
        ([0.013, 0.013, 0.013], 8),
        ([0.737, 0.737, 0.789], 8),
        ([0.961, 0.013, 0.013], 8),
    ];
    Xtal::from_rows(
        [[-4.04, -4.04, 0.0], [-4.04, 0.0, -4.04], [0.0, -4.04, -4.04]],
        sites.iter().map(|s| s.0).collect(),
        sites.iter().map(|s| s.1).collect(),
    )
}

/// Supercell `x.lattice * m` of `x`, each atom displaced by Cartesian noise uniform in a
/// cube of half-width `noise` (Å).
pub fn supercell(x: &Xtal, m: &Matrix3<f64>, noise: f64, rng: &mut Rng) -> Xtal {
    let lat = x.lattice * m;
    let minv = m.try_inverse().unwrap();
    let det = m.determinant().abs().round() as i32;
    let r = 4;
    let mut frac = vec![];
    let mut species = vec![];
    for (f, &s) in x.frac.iter().zip(&x.species) {
        for d in shifts(r) {
            let y = minv * (f + d);
            if y.iter().all(|&e| (-1e-9..1.0 - 1e-9).contains(&e)) {
                let jitter = Vector3::new(rng.f() - 0.5, rng.f() - 0.5, rng.f() - 0.5) * (2.0 * noise);
                frac.push(y + minv * (x.lattice.try_inverse().unwrap() * jitter));
                species.push(s);
            }
        }
    }
    assert_eq!(frac.len(), x.natoms() * det as usize);
    Xtal { lattice: lat, frac, species }
}
