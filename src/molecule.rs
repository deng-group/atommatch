//! Matching of finite structures (molecules) by RMSD after optimal
//! rotation, translation and atom ordering within each element.
//!
//! Search: both molecules are centred on their centroids (this is the optimal
//! translation for any atom ordering). Rotation seeds come from mapping an anchor
//! atom pair of A onto every compatible atom pair of B. Each seed is refined by
//! alternating per-element assignment (Hungarian) and Kabsch rotation fits.
//!
//! Two exact lower bounds on n * RMSD^2 prune most non-matching pairs before any search:
//! - radial: sum_i (|a_i| - |b_s(i)|)^2 <= sum_i |a_i - R b_s(i)|^2, minimised by pairing
//!   each element's sorted centroid distances;
//! - shape (Mirsky): for each element block X (atoms x 3, centred on the molecule's
//!   centroid), sum_k (sigma_k(X_A) - sigma_k(X_B))^2 <= ||X_A - X_B R^T P||_F^2, because
//!   singular values are invariant to rotation and row permutation.

use crate::batch::{Key, Keyed};
use crate::lap;
use nalgebra::{Matrix3, Vector3};

#[derive(Clone, Debug)]
pub struct Molecule {
    pub pos: Vec<Vector3<f64>>,
    pub species: Vec<i32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MolParams {
    /// Accept a match when the RMSD (Å) is at most this.
    pub rmsd_tol: f64,
    /// Also try mirror images (treat enantiomers as the same).
    pub allow_reflection: bool,
}

/// Molecule centred on its centroid, sites sorted by species.
#[derive(Clone, Debug)]
pub struct PreparedMol {
    pub pos: Vec<Vector3<f64>>,
    pub species: Vec<i32>,
    pub groups: Vec<(i32, usize, usize)>,
    pub key: Key,
    /// Distances to the centroid, sorted ascending within each species group.
    pub radii: Vec<f64>,
    /// Singular values (descending) of each species block of `pos`.
    pub sing: Vec<[f64; 3]>,
    /// Radius of gyration sqrt(mean |r|^2) about the centroid.
    pub rg: f64,
}

impl Keyed for PreparedMol {
    fn key(&self) -> &Key {
        &self.key
    }
    fn coord(&self) -> f64 {
        self.rg
    }
}

/// Neighbour window for grouping and `Index` search: |Rg(A) - Rg(B)| <= RMSD, because
/// |(|x| - |y|)| <= |x - y| for the centred coordinate vectors (rotations and
/// permutations keep |y|).
pub fn mol_window(p: &MolParams) -> crate::batch::Window {
    let w = p.rmsd_tol * (1.0 + 1e-9) + 1e-12;
    crate::batch::Window { below: w, above: w }
}

pub fn prepare_mol(m: &Molecule) -> PreparedMol {
    let n = m.pos.len();
    let c = if n > 0 { m.pos.iter().fold(Vector3::zeros(), |a, p| a + p) / n as f64 } else { Vector3::zeros() };
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by_key(|&i| m.species[i]);
    let pos: Vec<Vector3<f64>> = idx.iter().map(|&i| m.pos[i] - c).collect();
    let species: Vec<i32> = idx.iter().map(|&i| m.species[i]).collect();
    assemble_mol(pos, species)
}

/// Build a `PreparedMol` from coordinates that are already centred and sorted by species.
pub fn assemble_mol(pos: Vec<Vector3<f64>>, species: Vec<i32>) -> PreparedMol {
    let n = pos.len();
    let mut groups = Vec::new();
    let mut s = 0;
    while s < n {
        let mut e = s;
        while e < n && species[e] == species[s] {
            e += 1;
        }
        groups.push((species[s], s, e));
        s = e;
    }
    let key = groups.iter().map(|&(z, s, e)| (z, (e - s) as u32)).collect();
    let mut radii: Vec<f64> = pos.iter().map(|p| p.norm()).collect();
    for &(_, s, e) in &groups {
        radii[s..e].sort_by(|a, b| a.total_cmp(b));
    }
    let sing = groups
        .iter()
        .map(|&(_, s, e)| {
            let mut g = Matrix3::zeros();
            for p in &pos[s..e] {
                g += p * p.transpose();
            }
            let mut ev: Vec<f64> = g.symmetric_eigenvalues().iter().map(|&x| x.max(0.0).sqrt()).collect();
            ev.sort_by(|x, y| y.total_cmp(x));
            [ev[0], ev[1], ev[2]]
        })
        .collect();
    let rg = if n > 0 { (pos.iter().map(|p| p.norm_squared()).sum::<f64>() / n as f64).sqrt() } else { 0.0 };
    PreparedMol { pos, species, groups, key, radii, sing, rg }
}

/// Lower bound on n * RMSD^2 over all rotations and orderings (max of two exact bounds).
pub fn rmsd_lower_bound_sq(a: &PreparedMol, b: &PreparedMol) -> f64 {
    let radial: f64 = a.radii.iter().zip(&b.radii).map(|(x, y)| (x - y) * (x - y)).sum();
    let shape: f64 = a
        .sing
        .iter()
        .zip(&b.sing)
        .map(|(x, y)| (0..3).map(|k| (x[k] - y[k]) * (x[k] - y[k])).sum::<f64>())
        .sum();
    radial.max(shape)
}

/// Proper rotation R minimising sum |a_i - R b_i|^2 (Kabsch).
fn kabsch(a: &[Vector3<f64>], b: &[Vector3<f64>]) -> Matrix3<f64> {
    let mut h = Matrix3::zeros();
    for (x, y) in a.iter().zip(b) {
        h += x * y.transpose();
    }
    let svd = h.svd(true, true);
    let (u, vt) = (svd.u.unwrap(), svd.v_t.unwrap());
    let d = (u * vt).determinant().signum();
    u * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, d)) * vt
}

/// Per-species optimal assignment of rotated B onto A. Returns perm[a_site] = b_site.
fn assign(a: &PreparedMol, bpos: &[Vector3<f64>], cost: &mut Vec<f64>) -> (Vec<usize>, f64) {
    let n = a.pos.len();
    let mut perm = vec![0usize; n];
    let mut total = 0.0;
    for &(_, s, e) in &a.groups {
        let m = e - s;
        cost.clear();
        cost.resize(m * m, 0.0);
        for i in 0..m {
            for j in 0..m {
                cost[i * m + j] = (a.pos[s + i] - bpos[s + j]).norm_squared();
            }
        }
        let mut asg: Vec<usize> = (0..m)
            .map(|i| (0..m).min_by(|&x, &y| cost[i * m + x].total_cmp(&cost[i * m + y])).unwrap())
            .collect();
        let mut seen = vec![false; m];
        if !asg.iter().all(|&c| !std::mem::replace(&mut seen[c], true)) {
            asg = lap::solve(cost, m);
        }
        for i in 0..m {
            total += cost[i * m + asg[i]];
            perm[s + i] = s + asg[i];
        }
    }
    (perm, total)
}

/// Alternate assignment and Kabsch from rotation `r0` until the ordering is stable.
fn refine(a: &PreparedMol, b: &[Vector3<f64>], r0: Matrix3<f64>, cost: &mut Vec<f64>) -> f64 {
    let n = a.pos.len();
    let mut r = r0;
    let mut last: Option<Vec<usize>> = None;
    let mut best = f64::INFINITY;
    for _ in 0..20 {
        let rb: Vec<Vector3<f64>> = b.iter().map(|p| r * p).collect();
        let (perm, ss) = assign(a, &rb, cost);
        best = best.min(ss);
        if last.as_ref() == Some(&perm) {
            break;
        }
        let bp: Vec<Vector3<f64>> = perm.iter().map(|&j| b[j]).collect();
        r = kabsch(&a.pos, &bp);
        // RMSD at the fitted rotation with this ordering
        let ss2: f64 = (0..n).map(|i| (a.pos[i] - r * bp[i]).norm_squared()).sum();
        best = best.min(ss2);
        last = Some(perm);
    }
    best
}

/// Orthonormal frame (columns) from two vectors; None if they are (nearly) collinear.
fn frame(u: &Vector3<f64>, v: &Vector3<f64>) -> Option<Matrix3<f64>> {
    let e1 = u.try_normalize(1e-9)?;
    let e2 = (v - e1 * v.dot(&e1)).try_normalize(1e-6)?;
    Some(Matrix3::from_columns(&[e1, e2, e1.cross(&e2)]))
}

/// Rotation taking unit direction of `from` onto that of `to`.
fn align(from: &Vector3<f64>, to: &Vector3<f64>) -> Matrix3<f64> {
    let (f, t) = match (from.try_normalize(1e-12), to.try_normalize(1e-12)) {
        (Some(f), Some(t)) => (f, t),
        _ => return Matrix3::identity(),
    };
    let v = f.cross(&t);
    let c = f.dot(&t);
    if v.norm() < 1e-12 {
        if c > 0.0 {
            return Matrix3::identity();
        }
        // 180 degrees about any axis perpendicular to f
        let p = if f.x.abs() < 0.9 { Vector3::x() } else { Vector3::y() };
        let ax = f.cross(&p).normalize();
        return 2.0 * ax * ax.transpose() - Matrix3::identity();
    }
    let k = v.cross_matrix();
    Matrix3::identity() + k + k * k * (1.0 / (1.0 + c))
}

/// Second anchor for `a1`: an atom giving a well-defined plane with it, from the
/// smallest species group that has one (None for linear molecules).
fn second_anchor(a: &PreparedMol, order: &[usize], a1: usize) -> Option<usize> {
    let e1 = a.pos[a1].try_normalize(1e-9)?;
    let perp = |i: usize| -> f64 { (a.pos[i] - e1 * a.pos[i].dot(&e1)).norm() };
    let pmax = (0..a.pos.len()).map(perp).fold(0.0, f64::max);
    if pmax < 1e-3 {
        return None;
    }
    for &g in order {
        let (_, s, e) = a.groups[g];
        if let Some(i) = (s..e).filter(|&i| i != a1).max_by(|&i, &j| perp(i).total_cmp(&perp(j))) {
            if perp(i) >= 0.5 * pmax {
                return Some(i);
            }
        }
    }
    None
}

/// Anchor pairs (a1, a2) in A, best first. a1 is an atom far from the centroid in a
/// small species group; alternatives use other far atoms so a bad seed in one pair
/// does not decide the result.
fn anchor_sets(a: &PreparedMol, max_sets: usize) -> Vec<(usize, Option<usize>)> {
    let mut order: Vec<usize> = (0..a.groups.len()).collect();
    order.sort_by_key(|&g| (a.groups[g].2 - a.groups[g].1, a.groups[g].0));
    let rmax = a.pos.iter().map(|p| p.norm()).fold(0.0, f64::max);
    let mut firsts: Vec<usize> = Vec::new();
    for &g in &order {
        let (_, s, e) = a.groups[g];
        let mut idx: Vec<usize> = (s..e).collect();
        idx.sort_by(|&i, &j| a.pos[j].norm().total_cmp(&a.pos[i].norm()));
        for i in idx.into_iter().take(2) {
            if a.pos[i].norm() >= 0.3 * rmax && firsts.len() < max_sets {
                firsts.push(i);
            }
        }
    }
    if firsts.is_empty() {
        let (_, s, e) = a.groups[order[0]];
        firsts.push((s..e).max_by(|&i, &j| a.pos[i].norm().total_cmp(&a.pos[j].norm())).unwrap());
    }
    firsts.into_iter().map(|a1| (a1, second_anchor(a, &order, a1))).collect()
}

fn group_of(a: &PreparedMol, i: usize) -> (usize, usize) {
    let g = a.groups.iter().find(|&&(_, s, e)| (s..e).contains(&i)).unwrap();
    (g.1, g.2)
}

/// Best RMSD found (Å). With `early_exit`, returns as soon as one is within tolerance.
/// Returns None if compositions differ or the lower bound already exceeds the tolerance
/// (only when `early_exit`).
pub fn match_mol(a: &PreparedMol, b: &PreparedMol, p: &MolParams, early_exit: bool) -> Option<f64> {
    if a.key != b.key {
        return None;
    }
    let n = a.pos.len();
    if n == 0 {
        return Some(0.0);
    }
    let nf = n as f64;
    let tol_ss = p.rmsd_tol * p.rmsd_tol * nf;
    if early_exit && rmsd_lower_bound_sq(a, b) > tol_ss * (1.0 + 1e-12) {
        return None;
    }
    let sets = anchor_sets(a, 3);
    // Exact windows: within tolerance, sum of squared deviations <= n*tol^2, so each
    // anchor deviates by <= sqrt(n)*tol and an anchor pair's distance changes by
    // <= d1 + d2 <= sqrt(2)*sqrt(n)*tol.
    let delta0 = p.rmsd_tol * nf.sqrt();
    let mut best = f64::INFINITY;
    // `fit` uses the window (a true match keeps every atom within sqrt(n)*tol);
    // `get_rmsd` searches all seeds so it is not biased by the tolerance.
    let windows: &[f64] = if early_exit { &[delta0] } else { &[f64::INFINITY] };
    for &delta in windows {
        for (k, &(a1, a2)) in sets.iter().enumerate() {
            // `fit`: the first anchor pair settles clear non-matches; further pairs are
            // only tried after a near miss (best RMSD within 1.5x the tolerance).
            if early_exit && k > 0 && best > 2.25 * tol_ss {
                break;
            }
            if let Some(r) = search(a, b, p, early_exit, a1, a2, delta, &mut best) {
                return Some(r);
            }
        }
    }
    if best.is_finite() {
        let rmsd = (best / nf).sqrt();
        if early_exit && rmsd > p.rmsd_tol {
            return None;
        }
        Some(rmsd)
    } else {
        None
    }
}

/// One pass over rotation seeds; returns early on an accepted match when `early_exit`.
#[allow(clippy::too_many_arguments)]
fn search(
    a: &PreparedMol,
    b: &PreparedMol,
    p: &MolParams,
    early_exit: bool,
    a1: usize,
    a2: Option<usize>,
    delta: f64,
    best: &mut f64,
) -> Option<f64> {
    let nf = a.pos.len() as f64;
    let tol_ss = p.rmsd_tol * p.rmsd_tol * nf;
    let (s1, e1) = group_of(a, a1);
    let mut cost = Vec::new();
    let mirrors: &[f64] = if p.allow_reflection { &[1.0, -1.0] } else { &[1.0] };
    for &sign in mirrors {
        let b_pos: Vec<Vector3<f64>> = b.pos.iter().map(|q| q * sign).collect();
        let r1 = a.pos[a1].norm();
        for j1 in s1..e1 {
            if (b_pos[j1].norm() - r1).abs() > delta {
                continue;
            }
            let seeds: Vec<Matrix3<f64>> = match a2 {
                None => vec![align(&b_pos[j1], &a.pos[a1])],
                Some(a2) => {
                    let fa = frame(&a.pos[a1], &a.pos[a2]).unwrap();
                    let (s2, e2) = group_of(a, a2);
                    let d12 = (a.pos[a1] - a.pos[a2]).norm();
                    let r2 = a.pos[a2].norm();
                    (s2..e2)
                        .filter(|&j2| j2 != j1)
                        .filter(|&j2| (b_pos[j2].norm() - r2).abs() <= delta)
                        .filter(|&j2| ((b_pos[j1] - b_pos[j2]).norm() - d12).abs() <= std::f64::consts::SQRT_2 * delta)
                        .filter_map(|j2| frame(&b_pos[j1], &b_pos[j2]).map(|fb| fa * fb.transpose()))
                        .collect()
                }
            };
            for r0 in seeds {
                let ss = refine(a, &b_pos, r0, &mut cost);
                if ss < *best {
                    *best = ss;
                }
                if early_exit && *best <= tol_ss {
                    return Some((*best / nf).sqrt());
                }
            }
        }
    }
    None
}

pub fn fit_mol(a: &PreparedMol, b: &PreparedMol, p: &MolParams) -> bool {
    match_mol(a, b, p, true).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rot(ax: Vector3<f64>, ang: f64) -> Matrix3<f64> {
        *nalgebra::Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(ax), ang).matrix()
    }

    fn ethanol() -> Molecule {
        let pos = [
            [1.1879, -0.3829, 0.0], [0.0, 0.5526, 0.0], [-1.1867, -0.2472, 0.0],
            [-1.9237, 0.3850, 0.0], [2.0985, 0.2306, 0.0], [1.1184, -1.0093, 0.8869],
            [1.1184, -1.0093, -0.8869], [-0.0227, 1.1812, 0.8852], [-0.0227, 1.1812, -0.8852],
        ];
        Molecule { pos: pos.iter().map(|p| Vector3::from(*p)).collect(), species: vec![6, 6, 8, 1, 1, 1, 1, 1, 1] }
    }

    #[test]
    fn rotated_permuted_copy_matches_with_zero_rmsd() {
        let m = ethanol();
        let r = rot(Vector3::new(0.3, -1.0, 0.7), 1.234);
        let perm = [8, 3, 1, 0, 6, 2, 7, 5, 4];
        let b = Molecule {
            pos: perm.iter().map(|&i| r * m.pos[i] + Vector3::new(3.0, -2.0, 1.0)).collect(),
            species: perm.iter().map(|&i| m.species[i]).collect(),
        };
        let p = MolParams { rmsd_tol: 0.1, allow_reflection: false };
        let rmsd = match_mol(&prepare_mol(&m), &prepare_mol(&b), &p, false).unwrap();
        assert!(rmsd < 1e-8, "{rmsd}");
    }

    #[test]
    fn lower_bound_is_a_bound() {
        // For random distortions, the bound must never exceed n * RMSD^2 of any alignment;
        // check against the identity ordering with the optimal (Kabsch) rotation.
        let m = ethanol();
        let mut seed = 7u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let p = MolParams { rmsd_tol: 0.1, allow_reflection: false };
        for trial in 0..200 {
            let scale = 0.05 + 1.5 * (trial as f64 / 200.0);
            let r = rot(Vector3::new(rnd(), rnd(), rnd()), 3.0 * rnd());
            let b = Molecule {
                pos: m.pos.iter().map(|q| r * (q + Vector3::new(rnd(), rnd(), rnd()) * scale)).collect(),
                species: m.species.clone(),
            };
            let (pa, pb) = (prepare_mol(&m), prepare_mol(&b));
            let lb = rmsd_lower_bound_sq(&pa, &pb);
            let found = match_mol(&pa, &pb, &p, false).unwrap();
            assert!(lb <= found * found * 9.0 * (1.0 + 1e-9) + 1e-12, "trial {trial}: {lb} > {}", found * found * 9.0);
        }
    }

    fn params(tol: f64) -> MolParams {
        MolParams { rmsd_tol: tol, allow_reflection: false }
    }

    fn rotated(m: &Molecule, r: &Matrix3<f64>, perm: &[usize]) -> Molecule {
        Molecule { pos: perm.iter().map(|&i| r * m.pos[i]).collect(), species: perm.iter().map(|&i| m.species[i]).collect() }
    }

    #[test]
    fn kabsch_recovers_a_proper_rotation() {
        let m = ethanol();
        let r = rot(Vector3::new(1.0, 2.0, -0.5), 0.8);
        let pm = prepare_mol(&m);
        let rb: Vec<Vector3<f64>> = pm.pos.iter().map(|p| r.transpose() * p).collect();
        let k = kabsch(&pm.pos, &rb);
        assert!((k - r).abs().max() < 1e-9);
        assert!((k.determinant() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn align_maps_direction_including_antiparallel() {
        for (f, t) in [
            (Vector3::new(1.0, 0.0, 0.0), Vector3::new(0.0, 2.0, 0.0)),
            (Vector3::new(0.3, -1.0, 2.0), Vector3::new(0.3, -1.0, 2.0)),
            (Vector3::new(1.0, 0.0, 0.0), Vector3::new(-3.0, 0.0, 0.0)),
            (Vector3::new(0.0, 0.0, 1.0), Vector3::new(0.0, 0.0, -1.0)),
        ] {
            let r = align(&f, &t);
            assert!(((r * f).normalize() - t.normalize()).norm() < 1e-9, "{f:?} -> {t:?}");
            assert!((r.determinant() - 1.0).abs() < 1e-9);
            assert!((r.transpose() * r - Matrix3::identity()).abs().max() < 1e-9);
        }
    }

    #[test]
    fn linear_molecule_matches_after_rotation() {
        let co2 = Molecule {
            pos: vec![Vector3::new(0.0, 0.0, 0.0), Vector3::new(1.16, 0.0, 0.0), Vector3::new(-1.16, 0.0, 0.0)],
            species: vec![6, 8, 8],
        };
        let pa = prepare_mol(&co2);
        assert!(anchor_sets(&pa, 3).iter().all(|(_, a2)| a2.is_none()), "linear: no second anchor");
        let b = rotated(&co2, &rot(Vector3::new(0.2, 1.0, 0.4), 2.1), &[2, 0, 1]);
        assert!(match_mol(&pa, &prepare_mol(&b), &params(0.01), false).unwrap() < 1e-9);
    }

    #[test]
    fn single_atom_and_empty_molecules() {
        let one = Molecule { pos: vec![Vector3::new(1.0, 2.0, 3.0)], species: vec![26] };
        let other = Molecule { pos: vec![Vector3::new(-5.0, 0.0, 0.0)], species: vec![26] };
        assert_eq!(match_mol(&prepare_mol(&one), &prepare_mol(&other), &params(0.1), true), Some(0.0));
        let empty = Molecule { pos: vec![], species: vec![] };
        assert_eq!(match_mol(&prepare_mol(&empty), &prepare_mol(&empty), &params(0.1), true), Some(0.0));
    }

    #[test]
    fn composition_mismatch_is_none() {
        let mut b = ethanol();
        b.species[0] = 7;
        assert!(match_mol(&prepare_mol(&ethanol()), &prepare_mol(&b), &params(1.0), false).is_none());
    }

    #[test]
    fn mirror_image_needs_allow_reflection() {
        // CHFClBr: chiral
        let m = Molecule {
            pos: vec![
                Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.63, 0.63, 0.63), Vector3::new(-0.75, -0.75, 0.75),
                Vector3::new(-0.9, 0.9, -0.9), Vector3::new(1.1, -1.1, -1.1),
            ],
            species: vec![6, 1, 9, 17, 35],
        };
        let mirror = Molecule { pos: m.pos.iter().map(|p| Vector3::new(-p.x, p.y, p.z)).collect(), species: m.species.clone() };
        let (pa, pb) = (prepare_mol(&m), prepare_mol(&mirror));
        assert!(!fit_mol(&pa, &pb, &params(0.1)));
        assert!(match_mol(&pa, &pb, &params(0.1), false).unwrap() > 0.1);
        let refl = MolParams { rmsd_tol: 0.1, allow_reflection: true };
        assert!(fit_mol(&pa, &pb, &refl));
        assert!(match_mol(&pa, &pb, &refl, false).unwrap() < 1e-9);
    }

    #[test]
    fn fit_agrees_with_rmsd_and_tolerance() {
        let m = ethanol();
        let mut rng = crate::testutil::Rng(9);
        for trial in 0..60 {
            let noise = 0.02 + 0.3 * (trial as f64 / 60.0);
            let b = Molecule { pos: m.pos.iter().map(|p| p + rng.vec() * (2.0 * noise)).collect(), species: m.species.clone() };
            let b = rotated(&b, &rot(rng.vec() + Vector3::new(0.0, 0.0, 0.1), 3.0 * rng.f()), &rng.perm(9));
            let (pa, pb) = (prepare_mol(&m), prepare_mol(&b));
            let rmsd = match_mol(&pa, &pb, &params(0.1), false).unwrap();
            assert_eq!(fit_mol(&pa, &pb, &params(0.1)), rmsd <= 0.1 + 1e-12, "trial {trial}: rmsd {rmsd}");
        }
    }

    #[test]
    fn radius_of_gyration_window_never_rejects_a_match() {
        use crate::batch::Keyed;
        let m = ethanol();
        let mut rng = crate::testutil::Rng(10);
        let mut matched = 0;
        for trial in 0..200 {
            let noise = 0.4 * (trial as f64 / 200.0);
            let b = Molecule { pos: m.pos.iter().map(|p| p + rng.vec() * (2.0 * noise)).collect(), species: m.species.clone() };
            let (pa, pb) = (prepare_mol(&m), prepare_mol(&b));
            let p = params(0.1);
            let w = mol_window(&p);
            if let Some(r) = match_mol(&pa, &pb, &p, false) {
                assert!((pa.coord() - pb.coord()).abs() <= r + 1e-12, "trial {trial}");
            }
            if fit_mol(&pa, &pb, &p) {
                matched += 1;
                assert!(pb.coord() >= pa.coord() - w.below && pb.coord() <= pa.coord() + w.above);
            }
        }
        assert!(matched >= 20, "only {matched} matches");
    }

    #[test]
    fn prepared_molecule_is_centred_and_sorted() {
        let p = prepare_mol(&ethanol());
        let c = p.pos.iter().fold(Vector3::zeros(), |a, x| a + x) / p.pos.len() as f64;
        assert!(c.norm() < 1e-12);
        assert!(p.species.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(p.key, vec![(1, 6), (6, 2), (8, 1)]);
        for &(_, s, e) in &p.groups {
            assert!(p.radii[s..e].windows(2).all(|w| w[0] <= w[1]));
        }
    }
}
