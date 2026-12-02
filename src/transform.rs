//! How two input crystals line up: supercell matrix, translation, rotation and site
//! mapping. Computed on the cells as given (Niggli reduction, no primitive cell), so that
//! the result refers to the input sites.

use crate::lattice::MatchParams;
use crate::matcher::{align, MatchResult};
use crate::structure::{prepare_cell, PrepOptions};
use crate::xtal::{wrap, Xtal};
use nalgebra::{Matrix3, Vector3};

/// Relation between A and B (A has k >= 1 times B's sites), in the input bases.
#[derive(Clone, Debug, PartialEq)]
pub struct Transformation {
    /// Integer matrix C: the columns of `b.lattice * C` span the supercell of B that
    /// matches A's lattice (|det C| = k).
    pub supercell: Matrix3<i32>,
    /// In A's fractional coordinates: `a.frac[i] ≈ C⁻¹ (b.frac[mapping[i]] + n) + translation`
    /// modulo 1, for some lattice vector n of B.
    pub translation: Vector3<f64>,
    /// Orthogonal Cartesian map with `a.lattice ≈ rotation * b.lattice * C`, up to strain
    /// (and volume, when scaling). Determinant -1 means A is a mirror image of B.
    pub rotation: Matrix3<f64>,
    /// For each site of A, the index of its matched site in B.
    pub mapping: Vec<usize>,
    pub result: MatchResult,
}

/// The lowest-RMS transformation taking `b` onto `a`, if they match. Primitive
/// reduction in `opt` is ignored; `a` must have k >= 1 times as many atoms of each
/// species as `b`.
pub fn transformation(a: &Xtal, b: &Xtal, opt: &PrepOptions, p: &MatchParams) -> Option<Transformation> {
    let opt = PrepOptions { primitive: false, ..*opt };
    let (ra, rb) = (prepare_cell(a, &opt), prepare_cell(b, &opt));
    let al = align(&ra.prepared, &rb.prepared, p)?;
    // Prepared lattices are the input ones times `basis`; the matcher found
    // B_prep * m ~ A_prep, so B_in * (basis_b * m * basis_a⁻¹) ~ A_in.
    let supercell = rb.basis * al.m * integer_inverse(&ra.basis)?;
    let translation = (ra.basis.map(f64::from) * al.t).map(wrap);
    let rotation = rotation_between(&a.lattice, &(b.lattice * supercell.map(f64::from)))?;
    let mut mapping = vec![0; ra.order.len()];
    for (i, &e) in al.perm.iter().enumerate() {
        mapping[ra.order[i]] = rb.order[e / al.k];
    }
    Some(Transformation { supercell, translation, rotation, mapping, result: al.result })
}

/// Inverse of a unimodular integer matrix.
fn integer_inverse(m: &Matrix3<i32>) -> Option<Matrix3<i32>> {
    let inv = m.map(f64::from).try_inverse()?;
    let rounded = inv.map(f64::round);
    ((inv - rounded).abs().max() < 1e-9).then(|| rounded.map(|e| e as i32))
}

/// Orthogonal part (polar decomposition) of the map taking lattice `from` to `to`
/// (lattice vectors as columns).
fn rotation_between(to: &Matrix3<f64>, from: &Matrix3<f64>) -> Option<Matrix3<f64>> {
    let svd = (to * from.try_inverse()?).svd(true, true);
    Some(svd.u? * svd.v_t?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    const OPT: PrepOptions = PrepOptions::DEFAULT;
    const P: MatchParams = MatchParams::DEFAULT;

    /// Largest Cartesian distance (Å) between each A site and its mapped B site under `tr`.
    fn worst_site_error(a: &Xtal, b: &Xtal, tr: &Transformation) -> f64 {
        let c = tr.supercell.map(f64::from);
        let mut worst: f64 = 0.0;
        for (fa, &j) in a.frac.iter().zip(&tr.mapping) {
            // C (a_i - t) - b_j must be a lattice vector of B.
            let y = c * (fa - tr.translation) - b.frac[j];
            worst = worst.max((b.lattice * y.map(|e| e - e.round())).norm());
        }
        worst
    }

    #[test]
    fn transformation_maps_disguised_copies_and_supercells() {
        let mut rng = Rng(31);
        let cells: [Matrix3<f64>; 3] = [Matrix3::identity(), Matrix3::new(2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), Matrix3::new(1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0)];
        for trial in 0..18 {
            let x = random_xtal(&mut rng, 2 + trial % 5);
            let m = cells[trial % 3];
            let k = m.determinant().abs().round() as usize;
            let a = disguise(&supercell(&x, &m, 0.0, &mut rng), &unimodular(trial), &mut rng, 0.0);
            let tr = transformation(&a, &x, &OPT, &P).expect("match");
            assert_eq!(tr.supercell.map(f64::from).determinant().abs().round() as usize, k);
            assert!(worst_site_error(&a, &x, &tr) < 1e-8, "trial {trial}");
            // Rotation: proper, and it takes B's supercell onto A's lattice.
            assert!((tr.rotation.determinant() - 1.0).abs() < 1e-9);
            assert!((tr.rotation * x.lattice * tr.supercell.map(f64::from) - a.lattice).abs().max() < 1e-8);
            // Each B site is used k times, by sites of its own species.
            let mut uses = vec![0; x.natoms()];
            for (i, &j) in tr.mapping.iter().enumerate() {
                uses[j] += 1;
                assert_eq!(a.species[i], x.species[j]);
            }
            assert!(uses.iter().all(|&u| u == k), "trial {trial}");
            assert!(tr.result.rms < 1e-9);
        }
    }

    #[test]
    fn noisy_copy_has_errors_bounded_by_max_dist() {
        let mut rng = Rng(37);
        for trial in 0..10 {
            let x = random_xtal(&mut rng, 3 + trial % 4);
            let a = disguise(&x, &unimodular(trial), &mut rng, 0.1);
            let tr = transformation(&a, &x, &OPT, &P).expect("match");
            // Without strain the matcher's metric is the input metric (scaled): the worst
            // site error is max_dist in units of (V/N)^(1/3).
            let ls = (x.lattice.determinant().abs() / x.natoms() as f64).cbrt();
            assert!((worst_site_error(&a, &x, &tr) - tr.result.max_dist * ls).abs() < 1e-6, "trial {trial}");
            let mut sorted = tr.mapping.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..x.natoms()).collect::<Vec<_>>(), "a bijection");
        }
    }

    #[test]
    fn transformation_needs_a_at_least_as_large_and_matching() {
        let mut rng = Rng(41);
        let x = random_xtal(&mut rng, 4);
        let sc = supercell(&x, &Matrix3::new(2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), 0.0, &mut rng);
        assert!(transformation(&x, &sc, &OPT, &P).is_none(), "B larger than A");
        assert!(transformation(&x, &random_xtal(&mut rng, 4), &OPT, &P).is_none());
        let framework = PrepOptions { ignore_species: true, ..OPT };
        let relabelled = Xtal { species: x.species.iter().map(|z| z + 1).collect(), ..x.clone() };
        assert!(transformation(&relabelled, &x, &OPT, &P).is_none());
        assert!(transformation(&relabelled, &x, &framework, &P).is_some());
    }
}
