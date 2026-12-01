//! Pairwise matching of two prepared structures.

use crate::lap;
use crate::structure::Prepared;
use nalgebra::{Matrix3, Vector3};

#[derive(Clone, Copy, Debug)]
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
    let recip = match b.lattice.try_inverse() {
        Some(r) => r,
        None => return Vec::new(),
    };
    let range: Vec<i32> = (0..3).map(|i| (lmax * recip.row(i).norm()).floor() as i32 + 1).collect();

    // (integer coeffs, vector, length) per target length
    let mut cands: [Vec<(Vector3<i32>, Vector3<f64>, f64)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for i in -range[0]..=range[0] {
        for j in -range[1]..=range[1] {
            for k in -range[2]..=range[2] {
                if i == 0 && j == 0 && k == 0 {
                    continue;
                }
                let n = Vector3::new(i, j, k);
                let v = b.lattice * n.map(|e| e as f64);
                let l = v.norm();
                for d in 0..3 {
                    if l >= la[d] * (1.0 - p.ltol) && l <= la[d] * (1.0 + p.ltol) {
                        cands[d].push((n, v, l));
                    }
                }
            }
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
    bf: Vec<Vector3<f64>>,
    u: Matrix3<f64>,
    tol2: f64,
    screen2: f64,
    /// Rounding already yields the minimum image for anything within the screen radius.
    exact: bool,
}

impl Frame<'_> {
    /// Assign B sites to A sites under translation `t` (added to B coords).
    /// Returns per-A-site the index of the B site, or None if infeasible within `screen2`.
    fn assign(&self, t: &Vector3<f64>, order: &[usize], cost: &mut Vec<f64>) -> Option<Vec<usize>> {
        let n = self.a.frac.len();
        let mut perm = vec![0usize; n];
        for &g in order {
            let (_, s, e) = self.a.groups[g];
            let m = e - s;
            cost.clear();
            cost.resize(m * m, 0.0);
            let mut col_ok = vec![false; m];
            for i in 0..m {
                let fa = self.a.frac[s + i];
                let mut row_ok = false;
                for j in 0..m {
                    let df = self.bf[s + j] + t - fa;
                    let (d2, _) = min_image(&df, &self.u, self.screen2, self.exact);
                    let ok = d2 <= self.screen2;
                    row_ok |= ok;
                    col_ok[j] |= ok;
                    cost[i * m + j] = if ok { d2 } else { 1e6 + d2 };
                }
                if !row_ok {
                    return None;
                }
            }
            if col_ok.iter().any(|&c| !c) {
                return None;
            }
            // If every row's minimum is in a distinct column, that is the optimal assignment.
            let mut asg: Vec<usize> = (0..m)
                .map(|i| {
                    let row = &cost[i * m..(i + 1) * m];
                    (0..m).min_by(|&x, &y| row[x].total_cmp(&row[y])).unwrap()
                })
                .collect();
            let mut seen = vec![false; m];
            if !asg.iter().all(|&c| !std::mem::replace(&mut seen[c], true)) {
                asg = lap::solve(cost, m);
            }
            for i in 0..m {
                if cost[i * m + asg[i]] > self.screen2 {
                    return None;
                }
                perm[s + i] = s + asg[i];
            }
        }
        Some(perm)
    }

    /// Given an assignment, refine the translation to the mean displacement and score.
    fn score(&self, t: &Vector3<f64>, perm: &[usize]) -> (Vector3<f64>, f64, f64) {
        let n = perm.len();
        let disp: Vec<Vector3<f64>> = (0..n)
            .map(|i| min_image(&(self.bf[perm[i]] + t - self.a.frac[i]), &self.u, self.screen2, self.exact).1)
            .collect();
        let mean = disp.iter().fold(Vector3::zeros(), |acc, d| acc + d) / n as f64;
        let mut sum2 = 0.0;
        let mut max2: f64 = 0.0;
        for d in &disp {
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
    if a.key != b.key {
        return None;
    }
    let n = a.frac.len();
    if n == 0 {
        return Some(MatchResult { rms: 0.0, max_dist: 0.0 });
    }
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

    let mut best: Option<MatchResult> = None;
    let mut cost = Vec::new();
    for m in candidate_lattices(a, b, p) {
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
        let frame = Frame {
            a,
            bf: b.frac.iter().map(|f| minv * f).collect(),
            u,
            tol2,
            screen2,
            exact,
        };
        let fa0 = a.frac[as_];
        for j in as_..ae {
            let t0 = fa0 - frame.bf[j];
            let perm = match frame.assign(&t0, &order, &mut cost) {
                Some(p) => p,
                None => continue,
            };
            let (t1, mut rms, mut maxd) = frame.score(&t0, &perm);
            if maxd * maxd > frame.tol2 {
                // One re-assignment pass at the refined translation.
                if let Some(perm2) = frame.assign(&t1, &order, &mut cost) {
                    let (_, r2, m2) = frame.score(&t1, &perm2);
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
    }
    best
}
