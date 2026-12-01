//! Pairwise matching of two prepared structures.

use crate::lap;
use crate::structure::{Prepared, Symmetry};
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchResult {
    /// RMS site displacement, in units of (V/N)^(1/3).
    pub rms: f64,
    /// Largest site displacement, in units of (V/N)^(1/3).
    pub max_dist: f64,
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

/// Tolerances for "exact" symmetry: lattice lengths (relative), angles (degrees) and
/// positions (in units of (V/N)^(1/3)). Tight, so that skipping symmetry-equivalent
/// lattices changes results only for structures that are symmetric to about 1e-4.
const SYM_LTOL: f64 = 1e-5;
const SYM_ANGLE: f64 = 1e-3;
const SYM_POS: f64 = 1e-4;

/// Point group of `a` as integer matrices S in its prepared basis: `a.lattice * S` is a
/// rotation of `a.lattice`, and x -> S x + t maps the sites onto themselves (same species)
/// for some t. Computed once per structure, on first use.
pub fn symmetry(a: &Prepared) -> &Symmetry {
    a.symmetry.get_or_init(|| find_symmetry(a))
}

fn find_symmetry(a: &Prepared) -> Symmetry {
    let p = MatchParams { ltol: SYM_LTOL, stol: 0.0, angle_tol: SYM_ANGLE };
    let ops = candidate_lattices(a, a, &p);
    let Some((as_, ae)) = a.anchor() else {
        return Symmetry { ops, anchor_orbit: Vec::new() };
    };
    let tol = SYM_POS * a.length_scale;
    let tol2 = tol * tol;
    let g = a.lattice.transpose() * a.lattice;
    let dist2 = |d: Vector3<f64>| -> f64 {
        let d = d.map(|e| e - e.round());
        (d.transpose() * g * d)[0]
    };
    let mut out = Vec::new();
    let mut orbit = Vec::new();
    for s in ops {
        let sf = s.map(|e| e as f64);
        let image: Vec<Vector3<f64>> = a.frac.iter().map(|f| sf * f).collect();
        // Translations taking the anchor's image to each atom of the anchor species.
        let hits: Vec<usize> = (as_..ae)
            .filter(|&j| {
                let t = a.frac[j] - image[as_];
                a.groups.iter().all(|&(_, gs, ge)| {
                    (gs..ge).all(|i| (gs..ge).any(|k| dist2(image[i] + t - a.frac[k]) <= tol2))
                })
            })
            .collect();
        if !hits.is_empty() {
            out.push(s);
            orbit.extend(hits);
        }
    }
    orbit.sort_unstable();
    orbit.dedup();
    Symmetry { ops: out, anchor_orbit: orbit }
}

/// Keep one candidate lattice per orbit of `a`'s point group. Lattice M*S with anchor x_0
/// is the same comparison as lattice M with anchor S x_0 + t, so trying every image of
/// the anchor on M covers M*S exactly. Returns the kept lattices and the anchors to try
/// (`None`: the default anchor only).
fn distinct_lattices(lattices: Vec<Matrix3<i32>>, a: &Prepared) -> (Vec<Matrix3<i32>>, Option<&[usize]>) {
    let sym = symmetry(a);
    if sym.ops.len() <= 1 || lattices.len() <= 1 {
        return (lattices, None);
    }
    let mut seen: std::collections::HashSet<Matrix3<i32>> = std::collections::HashSet::new();
    let mut out = Vec::new();
    for m in lattices {
        if seen.contains(&m) {
            continue;
        }
        for s in &sym.ops {
            seen.insert(m * s);
        }
        out.push(m);
    }
    (out, Some(&sym.anchor_orbit))
}

/// Minimum-image squared distance of fractional displacement `df` under basis `u`.
/// Starts from rounding and only scans neighbour images when the rounded image is
/// further than `screen2` (where exactness matters for the accept/reject decision).
#[inline]
fn min_image(df: &Vector3<f64>, u: &Matrix3<f64>, screen2: f64, exact: bool) -> (f64, Vector3<f64>) {
    let r = df.map(|e| e - e.round());
    let c = u * r;
    let mut best = c.norm_squared();
    let mut best_r = r;
    if !exact && best > screen2 {
        for i in -1..=1 {
            for j in -1..=1 {
                for k in -1..=1 {
                    if i == 0 && j == 0 && k == 0 {
                        continue;
                    }
                    let rr = r + Vector3::new(i as f64, j as f64, k as f64);
                    let d = (u * rr).norm_squared();
                    if d < best {
                        best = d;
                        best_r = rr;
                    }
                }
            }
        }
    }
    (best, best_r)
}

struct Frame<'a> {
    a: &'a Prepared,
    bf: &'a [Vector3<f64>],
    u: Matrix3<f64>,
    tol2: f64,
    screen2: f64,
    /// Rounding already yields the minimum image for anything within the screen radius.
    exact: bool,
}

/// Buffers reused across all lattices and translations of one comparison, so the hot
/// loop does not allocate.
#[derive(Default)]
struct Scratch {
    cost: Vec<f64>,
    col_ok: Vec<bool>,
    asg: Vec<usize>,
    seen: Vec<bool>,
    perm: Vec<usize>,
    disp: Vec<Vector3<f64>>,
    bf: Vec<Vector3<f64>>,
}

impl Frame<'_> {
    /// Assign B sites to A sites under translation `t` (added to B coords) into `sc.perm`
    /// (per A site, the index of its B site). Returns false if infeasible within `screen2`.
    fn assign(&self, t: &Vector3<f64>, order: &[usize], sc: &mut Scratch) -> bool {
        let n = self.a.frac.len();
        sc.perm.clear();
        sc.perm.resize(n, 0);
        for &g in order {
            let (_, s, e) = self.a.groups[g];
            let m = e - s;
            sc.cost.clear();
            sc.cost.resize(m * m, 0.0);
            sc.col_ok.clear();
            sc.col_ok.resize(m, false);
            for i in 0..m {
                let fa = self.a.frac[s + i];
                let mut row_ok = false;
                for j in 0..m {
                    let df = self.bf[s + j] + t - fa;
                    let (d2, _) = min_image(&df, &self.u, self.screen2, self.exact);
                    let ok = d2 <= self.screen2;
                    row_ok |= ok;
                    sc.col_ok[j] |= ok;
                    sc.cost[i * m + j] = if ok { d2 } else { 1e6 + d2 };
                }
                if !row_ok {
                    return false;
                }
            }
            if sc.col_ok.iter().any(|&c| !c) {
                return false;
            }
            // If every row's minimum is in a distinct column, that is the optimal assignment.
            sc.asg.clear();
            for i in 0..m {
                let row = &sc.cost[i * m..(i + 1) * m];
                sc.asg.push((0..m).min_by(|&x, &y| row[x].total_cmp(&row[y])).unwrap());
            }
            sc.seen.clear();
            sc.seen.resize(m, false);
            let seen = &mut sc.seen;
            if !sc.asg.iter().all(|&c| !std::mem::replace(&mut seen[c], true)) {
                sc.asg = lap::solve(&sc.cost, m);
            }
            for i in 0..m {
                if sc.cost[i * m + sc.asg[i]] > self.screen2 {
                    return false;
                }
                sc.perm[s + i] = s + sc.asg[i];
            }
        }
        true
    }

    /// Given the assignment in `sc.perm`, refine the translation to the mean displacement
    /// and score.
    fn score(&self, t: &Vector3<f64>, sc: &mut Scratch) -> (Vector3<f64>, f64, f64) {
        let n = sc.perm.len();
        sc.disp.clear();
        for i in 0..n {
            sc.disp.push(min_image(&(self.bf[sc.perm[i]] + t - self.a.frac[i]), &self.u, self.screen2, self.exact).1);
        }
        let mean = sc.disp.iter().fold(Vector3::zeros(), |acc, d| acc + d) / n as f64;
        let mut sum2 = 0.0;
        let mut max2: f64 = 0.0;
        for d in &sc.disp {
            let d2 = (self.u * (d - mean)).norm_squared();
            sum2 += d2;
            max2 = max2.max(d2);
        }
        (t - mean, (sum2 / n as f64).sqrt(), max2.sqrt())
    }
}

/// Match `b` onto `a`. With `early_exit`, returns the first match found;
/// otherwise the match with the smallest RMS displacement.
pub fn match_prepared(a: &Prepared, b: &Prepared, p: &MatchParams, early_exit: bool) -> Option<MatchResult> {
    if a.key != b.key || !minima_compatible(a, b, p) {
        return None;
    }
    let n = a.frac.len();
    if n == 0 {
        return Some(MatchResult { rms: 0.0, max_dist: 0.0 });
    }
    let lattices = candidate_lattices(a, b, p);
    if lattices.is_empty() {
        return None;
    }
    let (lattices, orbit) = distinct_lattices(lattices, a);
    let ls = 0.5 * (a.length_scale + b.length_scale);
    let tol = p.stol * ls;
    let tol2 = tol * tol;
    let screen2 = 4.0 * tol2;
    let ga = a.lattice.transpose() * a.lattice;

    // Anchor on the least-populated species; check small groups first for early rejection.
    let anchor_g = (0..a.groups.len()).min_by_key(|&g| a.groups[g].2 - a.groups[g].1).unwrap();
    let mut order: Vec<usize> = (0..a.groups.len()).collect();
    order.sort_by_key(|&g| a.groups[g].2 - a.groups[g].1);
    let (_, as_, ae) = a.groups[anchor_g];
    let default_anchor = [as_];
    let anchors: &[usize] = orbit.unwrap_or(&default_anchor);

    let mut best: Option<MatchResult> = None;
    let mut sc = Scratch::default();
    for m in lattices {
        let mf = m.map(|e| e as f64);
        let minv = match mf.try_inverse() {
            Some(x) => x,
            None => continue,
        };
        let lb = b.lattice * mf;
        let gb = lb.transpose() * lb;
        let gavg = (ga + gb) * 0.5;
        let u = match gavg.cholesky() {
            Some(c) => c.l().transpose(),
            None => continue,
        };
        // |x| <= screen and screen <= h_min/2 imply |r_i| <= 1/2, i.e. rounding is exact.
        let exact = match u.try_inverse() {
            Some(ui) => {
                let rmax = (0..3).map(|i| ui.row(i).norm()).fold(0.0, f64::max);
                screen2 * 4.0 * rmax * rmax <= 1.0
            }
            None => false,
        };
        let mut bf = std::mem::take(&mut sc.bf);
        bf.clear();
        bf.extend(b.frac.iter().map(|f| minv * f));
        let frame = Frame { a, bf: &bf, u, tol2, screen2, exact };
        for (&k, j) in anchors.iter().flat_map(|k| std::iter::repeat(k).zip(as_..ae)) {
            let t0 = a.frac[k] - frame.bf[j];
            if !frame.assign(&t0, &order, &mut sc) {
                continue;
            }
            let (t1, mut rms, mut maxd) = frame.score(&t0, &mut sc);
            if maxd * maxd > frame.tol2 {
                // One re-assignment pass at the refined translation.
                if frame.assign(&t1, &order, &mut sc) {
                    let (_, r2, m2) = frame.score(&t1, &mut sc);
                    rms = r2;
                    maxd = m2;
                }
            }
            if maxd * maxd <= frame.tol2 {
                let res = MatchResult { rms: rms / ls, max_dist: maxd / ls };
                if early_exit {
                    return Some(res);
                }
                if best.map_or(true, |b| res.rms < b.rms) {
                    best = Some(res);
                }
            }
        }
        sc.bf = bf;
    }
    best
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

    /// Same structure, but with symmetry pruning disabled (identity only).
    fn without_symmetry(x: &Prepared) -> Prepared {
        let y = prepare(&Xtal { lattice: x.lattice, frac: x.frac.clone(), species: x.species.clone() },
                        &PrepOptions { primitive: false, ..OPT });
        let anchor = y.anchor().unwrap().0;
        y.symmetry.set(Symmetry { ops: vec![Matrix3::identity()], anchor_orbit: vec![anchor] }).unwrap();
        y
    }

    #[test]
    fn point_group_orders() {
        let rs = symmetry(&prepare(&rocksalt(), &OPT)).clone();
        assert_eq!((rs.ops.len(), rs.anchor_orbit.len()), (48, 1));
        assert_eq!(symmetry(&prepare(&zincblende(), &OPT)).ops.len(), 24);
        // spinel: the rarest species has 2 sites in the primitive cell, related by symmetry
        let sp = symmetry(&prepare(&spinel(), &OPT)).clone();
        assert_eq!((sp.ops.len(), sp.anchor_orbit.len()), (48, 2));
        let mut rng = Rng(31);
        for _ in 0..5 {
            let s = symmetry(&prepare(&random_xtal(&mut rng, 6), &OPT)).ops.clone();
            assert!(s.contains(&Matrix3::identity()));
            assert!(s.len() <= 2, "random structure has at most inversion, got {}", s.len());
        }
    }

    #[test]
    fn point_group_preserves_metric_and_is_closed() {
        for x in [rocksalt(), zincblende()] {
            let a = prepare(&x, &OPT);
            let sym = &symmetry(&a).ops;
            let g = a.lattice.transpose() * a.lattice;
            for s in sym {
                let sf = s.map(|e| e as f64);
                assert!((sf.transpose() * g * sf - g).norm() < 1e-9);
                for t in sym {
                    assert!(sym.contains(&(s * t)), "not closed under composition");
                }
            }
        }
    }

    #[test]
    fn noisy_copy_has_no_exact_symmetry() {
        let mut rng = Rng(32);
        let a = prepare(&disguise(&rocksalt(), &unimodular(1), &mut rng, 0.05), &OPT);
        assert_eq!(symmetry(&a).ops.len(), 1);
    }

    #[test]
    fn symmetry_pruning_keeps_results() {
        // Symmetric reference structures against noisy copies, polymorphs and unrelated
        // cells: the pruned search gives the same verdicts and RMS as the full one.
        let mut rng = Rng(33);
        let refs = [rocksalt(), zincblende(), spinel()];
        let mut checked = 0;
        for (i, x) in refs.iter().enumerate() {
            let a = prepare(x, &OPT);
            assert!(symmetry(&a).ops.len() > 1);
            let a0 = without_symmetry(&a);
            let mut others = vec![prepare(&refs[(i + 1) % 3], &OPT)];
            for k in 0..6 {
                let noise = [0.0, 0.05, 0.15, 0.3, 0.5, 0.8][k];
                others.push(prepare(&disguise(x, &unimodular(k), &mut rng, noise), &OPT));
            }
            for b in &others {
                for early in [true, false] {
                    let r = match_prepared(&a, b, &P, early);
                    let r0 = match_prepared(&a0, b, &P, early);
                    assert_eq!(r.is_some(), r0.is_some());
                    if let (Some(r), Some(r0)) = (r, r0) {
                        if !early {
                            assert!((r.rms - r0.rms).abs() < 1e-9, "{} vs {}", r.rms, r0.rms);
                        }
                    }
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 42);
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
    fn min_image_matches_brute_force() {
        let mut rng = Rng(17);
        let red = moyo::base::Lattice { basis: random_xtal(&mut rng, 1).lattice }.niggli_reduce().unwrap().0.basis;
        for _ in 0..500 {
            let df = rng.vec() * 6.0;
            let (d2, r) = min_image(&df, &red, 0.0, false); // screen 0: always scan neighbours
            let mut brute = f64::INFINITY;
            for i in -3..=3 {
                for j in -3..=3 {
                    for k in -3..=3 {
                        let v = df + Vector3::new(i as f64, j as f64, k as f64);
                        brute = brute.min((red * v).norm_squared());
                    }
                }
            }
            assert!((d2 - brute).abs() < 1e-9, "{d2} vs {brute}");
            assert!(((red * r).norm_squared() - d2).abs() < 1e-9);
            assert!((r - df).iter().all(|e| (e - e.round()).abs() < 1e-9), "image differs by a lattice vector");
        }
    }

    #[test]
    fn identical_and_disguised_copies_match_with_zero_rms() {
        let mut rng = Rng(21);
        for n in [1, 3, 6] {
            let x = random_xtal(&mut rng, n);
            let a = prepare(&x, &OPT);
            for k in 0..3 {
                let b = prepare(&disguise(&x, &unimodular(k), &mut rng, 0.0), &OPT);
                let r = match_prepared(&a, &b, &P, false).expect("disguised copy must match");
                assert!(r.rms < 1e-6 && r.max_dist < 1e-6, "n={n} k={k}: {r:?}");
            }
        }
    }

    #[test]
    fn noisy_copy_matches_within_stol() {
        let mut rng = Rng(22);
        let x = random_xtal(&mut rng, 6);
        let a = prepare(&x, &OPT);
        let b = prepare(&disguise(&x, &unimodular(2), &mut rng, 0.05), &OPT);
        let r = match_prepared(&a, &b, &P, false).unwrap();
        assert!(r.rms > 0.0 && r.max_dist <= P.stol);
    }

    #[test]
    fn full_search_is_at_least_as_good_as_early_exit() {
        let mut rng = Rng(23);
        let x = rocksalt();
        let a = prepare(&x, &OPT);
        let b = prepare(&disguise(&x, &unimodular(1), &mut rng, 0.05), &OPT);
        let early = match_prepared(&a, &b, &P, true).unwrap();
        let full = match_prepared(&a, &b, &P, false).unwrap();
        assert!(full.rms <= early.rms + 1e-12);
    }

    #[test]
    fn polymorphs_do_not_match() {
        assert!(match_prepared(&prepare(&rocksalt(), &OPT), &prepare(&zincblende(), &OPT), &P, false).is_none());
    }

    #[test]
    fn composition_mismatch_does_not_match() {
        let mut x = rocksalt();
        x.species[0] = 19;
        assert!(match_prepared(&prepare(&rocksalt(), &OPT), &prepare(&x, &OPT), &P, false).is_none());
    }

    #[test]
    fn large_displacement_does_not_match() {
        let x = rocksalt();
        let a = prepare(&x, &PrepOptions { primitive: false, ..OPT });
        let mut y = x.clone();
        y.frac[1] += Vector3::new(0.2, 0.0, 0.0); // 1.1 Å shift of one Cl in an 8-atom cell
        let b = prepare(&y, &PrepOptions { primitive: false, ..OPT });
        assert!(match_prepared(&a, &b, &MatchParams { stol: 0.1, ..P }, false).is_none());
        assert!(match_prepared(&a, &b, &MatchParams { stol: 0.6, ..P }, false).is_some());
    }

    #[test]
    fn supercell_matches_primitive_cell() {
        let mut rng = Rng(24);
        let x = random_xtal(&mut rng, 3);
        // 2x1x1 supercell
        let lattice = x.lattice * Matrix3::from_diagonal(&Vector3::new(2.0, 1.0, 1.0));
        let mut frac = Vec::new();
        let mut species = Vec::new();
        for (f, &s) in x.frac.iter().zip(&x.species) {
            for t in [0.0, 1.0] {
                frac.push(Vector3::new((f[0] + t) / 2.0, f[1], f[2]));
                species.push(s);
            }
        }
        let sc = Xtal { lattice, frac, species };
        let r = match_prepared(&prepare(&x, &OPT), &prepare(&sc, &OPT), &P, false).unwrap();
        assert!(r.rms < 1e-6);
        let no_prim = PrepOptions { primitive: false, ..OPT };
        assert!(match_prepared(&prepare(&x, &no_prim), &prepare(&sc, &no_prim), &P, false).is_none());
    }

    #[test]
    fn empty_structures_match_trivially() {
        let e = Xtal::from_rows([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]], vec![], vec![]);
        let p = prepare(&e, &OPT);
        assert_eq!(match_prepared(&p, &p, &P, true), Some(MatchResult { rms: 0.0, max_dist: 0.0 }));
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
