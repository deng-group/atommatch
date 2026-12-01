//! Lattice search: tolerances, the successive-minima pre-check, and the candidate
//! bases of one lattice that match another.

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
}

impl Default for MatchParams {
    fn default() -> Self {
        Self { ltol: 0.2, stol: 0.3, angle_tol: 5.0 }
    }
}

fn angle_deg(u: &Vector3<f64>, v: &Vector3<f64>) -> f64 {
    let c = u.dot(v) / (u.norm() * v.norm());
    c.clamp(-1.0, 1.0).acos().to_degrees()
}

/// Exact necessary condition for a lattice match: the matched B vectors are k independent
/// vectors no longer than (1 + ltol) * lambda_k(A), so lambda_k(B) <= (1 + ltol) * lambda_k(A).
/// Also, from Hadamard's inequality V_B <= l1 l2 l3 (B's reduced lengths),
/// l_k(B) >= V_B / prod_{j != k} l_j(B) >= V_B / prod_{j != k} (1 + ltol) l_j(A).
#[inline]
pub fn minima_compatible(a: &Prepared, b: &Prepared, p: &MatchParams) -> bool {
    let f = 1.0 + p.ltol;
    if !(0..3).all(|k| b.minima[k] <= f * a.minima[k] * (1.0 + 1e-12)) {
        return false;
    }
    let vb = b.lattice.determinant().abs();
    let pa = a.minima[0] * a.minima[1] * a.minima[2];
    (0..3).all(|k| b.minima[k] * f * f * pa >= vb * a.minima[k] * (1.0 - 1e-12))
}

/// Neighbour window for grouping and `Index` search, from `minima_compatible` with k = 1:
/// ln l1(B) <= ln l1(A) + ln(1 + ltol), and, for equal volumes,
/// ln l1(B) >= ln l1(A) - 2 ln(1 + ltol) - reach(A). Only valid when structures are scaled
/// to the same volume per atom (equal keys then mean equal volumes).
pub fn window(p: &MatchParams, opt: &crate::structure::PrepOptions) -> Option<crate::batch::Window> {
    if !opt.scale {
        return None;
    }
    let l = (1.0 + p.ltol).ln() + 1e-9;
    Some(crate::batch::Window { below: l, above: 2.0 * l })
}

/// Integer supercell matrices M (columns) such that `b.lattice * M` matches `a.lattice`
/// within the length/angle tolerances and |det M| == 1.
pub fn candidate_lattices(a: &Prepared, b: &Prepared, p: &MatchParams) -> Vec<Matrix3<i32>> {
    let la = [a.lattice.column(0).norm(), a.lattice.column(1).norm(), a.lattice.column(2).norm()];
    let ang_a = [
        angle_deg(&a.lattice.column(1).into(), &a.lattice.column(2).into()),
        angle_deg(&a.lattice.column(0).into(), &a.lattice.column(2).into()),
        angle_deg(&a.lattice.column(0).into(), &a.lattice.column(1).into()),
    ];
    let lmax = la.iter().cloned().fold(0.0, f64::max) * (1.0 + p.ltol);
    // B's lattice vectors up to lmax: from the per-structure cache when it reaches far
    // enough, otherwise enumerated now.
    let enumerated;
    let points: &[([i8; 3], f64)] = if lmax <= b.points_radius {
        let end = b.points.partition_point(|q| q.1 <= lmax);
        &b.points[..end]
    } else {
        enumerated = match crate::structure::lattice_points(&b.lattice, lmax) {
            Some(v) => v,
            None => return Vec::new(),
        };
        &enumerated
    };

    // (integer coeffs, vector, length) per target length
    let mut cands: [Vec<(Vector3<i32>, Vector3<f64>, f64)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for d in 0..3 {
        let (lo, hi) = (la[d] * (1.0 - p.ltol), la[d] * (1.0 + p.ltol));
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
                if det.abs() != 1 || !within(v1, *l1, v2, *l2, c12) || !within(v0, *l0, v2, *l2, c02) {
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
    use crate::structure::{prepare, PrepOptions, Xtal};
    use crate::testutil::*;

    const OPT: PrepOptions = PrepOptions { primitive: true, scale: true, symprec: None, stol: 0.3 };
    const P: MatchParams = MatchParams { ltol: 0.2, stol: 0.3, angle_tol: 5.0 };

    fn single_atom(rows: [[f64; 3]; 3]) -> Prepared {
        prepare(&Xtal::from_rows(rows, vec![[0.0; 3]], vec![1]), &PrepOptions { primitive: false, ..OPT })
    }

    #[test]
    fn cubic_lattice_has_48_candidates() {
        let c = single_atom([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]);
        let p = MatchParams { ltol: 0.05, stol: 0.3, angle_tol: 1.0 };
        assert_eq!(candidate_lattices(&c, &c, &p).len(), 48);
    }

    #[test]
    fn orthorhombic_lattice_has_8_candidates() {
        let o = single_atom([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]]);
        let p = MatchParams { ltol: 0.05, stol: 0.3, angle_tol: 1.0 };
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
    fn cached_points_are_sorted_and_within_radius() {
        let b = prepare(&rocksalt(), &OPT);
        assert!(!b.points.is_empty() && b.points_radius > 0.0);
        assert!(b.points.windows(2).all(|w| w[0].1 <= w[1].1));
        assert!(b.points.iter().all(|q| q.1 <= b.points_radius + 1e-12));
        assert!(b.minima.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn lattice_bounds_and_window_hold_under_large_strain() {
        // strains up to +-25 % per component, ltol 0.3: both sides of the minima condition
        // and the neighbour window must hold whenever a candidate lattice exists
        use crate::batch::Keyed;
        let p = MatchParams { ltol: 0.3, stol: 0.3, angle_tol: 10.0 };
        let w = window(&p, &OPT).unwrap();
        let mut rng = Rng(34);
        let mut with_candidates = 0;
        for trial in 0..400 {
            let x = random_xtal(&mut rng, 1 + trial % 3);
            let mut y = disguise(&x, &unimodular(trial), &mut rng, 0.0);
            let strain = Matrix3::identity() + Matrix3::from_fn(|_, _| 0.5 * (rng.f() - 0.5));
            y.lattice = strain * y.lattice;
            let (a, b) = (prepare(&x, &OPT), prepare(&y, &OPT));
            for (r, q) in [(&a, &b), (&b, &a)] {
                if !candidate_lattices(r, q, &p).is_empty() {
                    with_candidates += 1;
                    assert!(minima_compatible(r, q, &p), "trial {trial}");
                    let (cq, cr) = (q.coord(), r.coord());
                    assert!(cr >= cq - w.below && cr <= cq + w.above + r.reach(), "trial {trial}");
                }
            }
        }
        assert!(with_candidates >= 50, "only {with_candidates} pairs exercised the bounds");
    }

    #[test]
    fn no_window_without_scaling() {
        assert!(window(&P, &PrepOptions { scale: false, ..OPT }).is_none());
    }

    #[test]
    fn minima_prefilter_never_rejects_a_real_match() {
        // whenever a candidate lattice exists, the successive-minima condition must hold
        // (pairs are random structures and their 0-10 % strained copies, so many have candidates)
        let mut rng = Rng(32);
        let mut with_candidates = 0;
        for trial in 0..200 {
            let x = random_xtal(&mut rng, 1 + trial % 4);
            let mut y = disguise(&x, &unimodular(trial), &mut rng, 0.0);
            let strain = Matrix3::identity() + Matrix3::from_fn(|_, _| 0.2 * (rng.f() - 0.5)) * (trial as f64 / 200.0);
            y.lattice = strain * y.lattice;
            let (a, b) = (prepare(&x, &OPT), prepare(&y, &OPT));
            if !candidate_lattices(&a, &b, &P).is_empty() {
                with_candidates += 1;
                assert!(minima_compatible(&a, &b, &P), "trial {trial}");
            }
        }
        assert!(with_candidates >= 10, "only {with_candidates} pairs exercised the condition");
    }
}
