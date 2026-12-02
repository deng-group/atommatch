//! Lattice search: tolerances and the candidate bases of one lattice that match another.

use crate::ablation::{Disabled, Technique};
use crate::structure::Prepared;
use nalgebra::{Matrix3, Vector3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchParams {
    /// Fractional lattice-length tolerance.
    pub ltol: f64,
    /// Site tolerance as a fraction of (V/N)^(1/3).
    pub stol: f64,
    /// Lattice-angle tolerance in degrees.
    pub angle_tol: f64,
    /// Also match cells whose compositions differ by an integer factor k, by trying the
    /// supercells of the smaller cell with k times its volume.
    pub attempt_supercell: bool,
    /// Optimisations switched off (ablation builds only; always empty otherwise).
    pub disabled: Disabled,
}

impl MatchParams {
    /// pymatgen's `StructureMatcher` defaults.
    pub const DEFAULT: Self =
        Self { ltol: 0.2, stol: 0.3, angle_tol: 5.0, attempt_supercell: false, disabled: Disabled::NONE };
}

impl Default for MatchParams {
    fn default() -> Self {
        Self::DEFAULT
    }
}

fn angle_deg(u: &Vector3<f64>, v: &Vector3<f64>) -> f64 {
    let c = u.dot(v) / (u.norm() * v.norm());
    c.clamp(-1.0, 1.0).acos().to_degrees()
}

/// A lattice vector of B: integer coefficients, Cartesian vector, length.
type Candidate = (Vector3<i32>, Vector3<f64>, f64);

/// Integer matrices M (columns) such that `b.lattice * M` matches `a.lattice` within the
/// length/angle tolerances and |det M| == 1: the bases of B's lattice that look like A's.
pub fn candidate_lattices(a: &Prepared, b: &Prepared, p: &MatchParams) -> Vec<Matrix3<i32>> {
    candidate_supercells(a, b, p, 1)
}

/// As `candidate_lattices`, for supercells of B: |det M| == `k`.
pub fn candidate_supercells(a: &Prepared, b: &Prepared, p: &MatchParams, k: usize) -> Vec<Matrix3<i32>> {
    candidate_supercells_stretched(a, b, p, k, 1.0)
}

/// As `candidate_supercells`, with B stretched isotropically by `s` before its lengths are
/// compared with A's (angles do not change).
pub fn candidate_supercells_stretched(a: &Prepared, b: &Prepared, p: &MatchParams, k: usize, s: f64) -> Vec<Matrix3<i32>> {
    let la = [a.lattice.column(0).norm(), a.lattice.column(1).norm(), a.lattice.column(2).norm()];
    let ang_a = [
        angle_deg(&a.lattice.column(1).into(), &a.lattice.column(2).into()),
        angle_deg(&a.lattice.column(0).into(), &a.lattice.column(2).into()),
        angle_deg(&a.lattice.column(0).into(), &a.lattice.column(1).into()),
    ];
    let lmax = la.iter().cloned().fold(0.0, f64::max) * (1.0 + p.ltol) / s;
    // B's lattice vectors up to lmax: from the per-structure cache when it reaches far
    // enough, otherwise enumerated now.
    let enumerated;
    let points: &[([i8; 3], f64)] = if lmax <= b.points_radius && !p.disabled.has(Technique::LatticeCache) {
        let end = b.points.partition_point(|q| q.1 <= lmax);
        &b.points[..end]
    } else {
        enumerated = match crate::structure::lattice_points(&b.lattice, lmax) {
            Some(v) => v,
            None => return Vec::new(),
        };
        &enumerated
    };

    // Per target length: (integer coeffs, vector, length).
    let mut cands: [Vec<Candidate>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for d in 0..3 {
        let (lo, hi) = (la[d] * (1.0 - p.ltol) / s, la[d] * (1.0 + p.ltol) / s);
        let start = points.partition_point(|q| q.1 < lo);
        for &(n, l) in points[start..].iter().take_while(|q| q.1 <= hi) {
            let n = Vector3::new(n[0] as i32, n[1] as i32, n[2] as i32);
            cands[d].push((n, b.lattice * n.map(|e| e as f64), l));
        }
    }
    // Angle within tolerance <=> cosine within [cos(hi), cos(lo)] (no acos in the loop).
    let cos_bounds = |ang: f64| -> (f64, f64) {
        let lo = (ang - p.angle_tol).max(0.0).to_radians();
        let hi = (ang + p.angle_tol).min(180.0).to_radians();
        (hi.cos(), lo.cos())
    };
    let (c12, c02, c01) = (cos_bounds(ang_a[0]), cos_bounds(ang_a[1]), cos_bounds(ang_a[2]));
    let within = |u: &Vector3<f64>, lu: f64, v: &Vector3<f64>, lv: f64, b: (f64, f64)| -> bool {
        let c = u.dot(v) / (lu * lv);
        c >= b.0 && c <= b.1
    };

    let mut out = Vec::new();
    for (n0, v0, l0) in &cands[0] {
        for (n1, v1, l1) in &cands[1] {
            if !within(v0, *l0, v1, *l1, c01) {
                continue;
            }
            // cross product of the first two integer columns, reused for every n2
            let x = n0.map(|e| e as i64).cross(&n1.map(|e| e as i64));
            for (n2, v2, l2) in &cands[2] {
                let det = x.dot(&n2.map(|e| e as i64));
                if det.unsigned_abs() != k as u64 || !within(v1, *l1, v2, *l2, c12) || !within(v0, *l0, v2, *l2, c02) {
                    continue;
                }
                out.push(Matrix3::from_columns(&[*n0, *n1, *n2]));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::{assemble, prepare, PrepOptions};
    use crate::xtal::Xtal;
    use crate::testutil::*;

    const OPT: PrepOptions = PrepOptions::DEFAULT;
    const P: MatchParams = MatchParams::DEFAULT;

    fn single_atom(rows: [[f64; 3]; 3]) -> Prepared {
        prepare(&Xtal::from_rows(rows, vec![[0.0; 3]], vec![1]), &PrepOptions { primitive: false, ..OPT })
    }

    #[test]
    fn cubic_lattice_has_48_candidates() {
        let c = single_atom([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]);
        let p = MatchParams { ltol: 0.05, angle_tol: 1.0, ..MatchParams::DEFAULT };
        assert_eq!(candidate_lattices(&c, &c, &p).len(), 48);
    }

    #[test]
    fn orthorhombic_lattice_has_8_candidates() {
        let o = single_atom([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]]);
        let p = MatchParams { ltol: 0.05, angle_tol: 1.0, ..MatchParams::DEFAULT };
        assert_eq!(candidate_lattices(&o, &o, &p).len(), 8);
    }

    #[test]
    fn candidates_are_unimodular_and_within_tolerance() {
        let mut rng = Rng(3);
        let a = prepare(&random_xtal(&mut rng, 5), &OPT);
        let b = prepare(&disguise(&random_xtal(&mut Rng(3), 5), &unimodular(1), &mut rng, 0.0), &OPT);
        let cands = candidate_lattices(&a, &b, &P);
        assert!(!cands.is_empty());
        for m in cands {
            let mf = m.map(|e| e as f64);
            assert!((mf.determinant().abs() - 1.0).abs() < 1e-9);
            let lb = b.lattice * mf;
            for i in 0..3 {
                let (la, l) = (a.lattice.column(i).norm(), lb.column(i).norm());
                assert!(l >= la * (1.0 - P.ltol) - 1e-9 && l <= la * (1.0 + P.ltol) + 1e-9);
            }
        }
    }

    #[test]
    fn very_different_lattices_have_no_candidates() {
        let cubic = single_atom([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]);
        let long = single_atom([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 6.75]]);
        assert!(candidate_lattices(&cubic, &long, &P).is_empty());
    }

    #[test]
    fn cached_lattice_points_give_the_same_candidates() {
        let mut rng = Rng(31);
        for n in [2, 4, 6] {
            let x = random_xtal(&mut rng, n);
            let a = prepare(&x, &OPT);
            let b = prepare(&disguise(&x, &unimodular(n), &mut rng, 0.02), &OPT);
            let mut uncached = b.clone();
            uncached.points.clear();
            uncached.points_radius = 0.0; // forces enumeration
            let (mut c1, mut c2) = (candidate_lattices(&a, &b, &P), candidate_lattices(&a, &uncached, &P));
            let key = |m: &Matrix3<i32>| m.iter().copied().collect::<Vec<i32>>();
            c1.sort_by_key(key);
            c2.sort_by_key(key);
            assert_eq!(c1, c2, "n={n}");
            assert!(!c1.is_empty());
        }
    }

    #[test]
    fn stretched_supercells_are_those_of_the_stretched_reference() {
        let raw = PrepOptions { primitive: false, scale: false, ..OPT };
        let mut rng = Rng(17);
        for trial in 0..4 {
            let x = random_xtal(&mut rng, 2);
            let shape = Matrix3::from_diagonal(&Vector3::new(2.0, 2.0, 1.0 + f64::from(trial % 2)));
            let mut big = supercell(&x, &shape, 0.0, &mut rng);
            big.lattice *= 1.0 + 0.01 * f64::from(trial);
            let (a, b) = (prepare(&big, &raw), prepare(&x, &raw));
            let ratio = a.lattice.determinant().abs() / b.lattice.determinant().abs();
            let mut found = 0;
            for k in 2..=10 {
                let s = (ratio / k as f64).cbrt();
                let stretched = candidate_supercells_stretched(&a, &b, &P, k, s);
                let rescaled = assemble(b.lattice * s, b.frac.clone(), b.species.clone(), 1.0);
                assert_eq!(stretched, candidate_supercells(&a, &rescaled, &P, k), "trial {trial}, k {k}");
                found += stretched.len();
            }
            assert!(found > 0);
        }
    }

    #[test]
    fn cached_points_are_sorted_and_within_radius() {
        let b = prepare(&rocksalt(), &OPT);
        assert!(!b.points.is_empty() && b.points_radius > 0.0);
        assert!(b.points.windows(2).all(|w| w[0].1 <= w[1].1));
        assert!(b.points.iter().all(|q| q.1 <= b.points_radius + 1e-12));
        assert!(b.minima.windows(2).all(|w| w[0] <= w[1]));
    }

}
