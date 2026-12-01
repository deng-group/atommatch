//! Site matching of two prepared structures over the candidate lattices.

use crate::ablation::{Disabled, Technique};
use crate::lap;
pub use crate::lattice::MatchParams;
use crate::lattice::{candidate_lattices, minima_compatible};
use crate::structure::Prepared;
use crate::symmetry::distinct_lattices;
use nalgebra::{Matrix3, Vector3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchResult {
    /// RMS site displacement, in units of (V/N)^(1/3).
    pub rms: f64,
    /// Largest site displacement, in units of (V/N)^(1/3).
    pub max_dist: f64,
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
    screen2: f64,
    /// Rounding already yields the minimum image for anything within the screen radius.
    exact: bool,
    disabled: Disabled,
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

/// Optimal assignment of the `m` x `m` matrix `cost` (row-major) into `asg`.
fn optimal_assignment(cost: &[f64], m: usize, asg: &mut Vec<usize>, seen: &mut Vec<bool>, disabled: Disabled) {
    if disabled.has(Technique::GreedyAssignment) {
        *asg = lap::solve(cost, m);
        return;
    }
    // If every row's minimum is in a distinct column, that is the optimal assignment.
    asg.clear();
    for i in 0..m {
        let row = &cost[i * m..(i + 1) * m];
        asg.push((0..m).min_by(|&x, &y| row[x].total_cmp(&row[y])).unwrap());
    }
    seen.clear();
    seen.resize(m, false);
    if !asg.iter().all(|&c| !std::mem::replace(&mut seen[c], true)) {
        *asg = lap::solve(cost, m);
    }
}

impl Frame<'_> {
    /// Assign B sites to A sites under translation `t` (added to B coords) into `sc.perm`
    /// (per A site, the index of its B site). Returns false if infeasible.
    fn assign(&self, t: &Vector3<f64>, order: &[usize], sc: &mut Scratch) -> bool {
        if self.disabled.has(Technique::Screen) {
            self.assign_plain(t, order, sc)
        } else {
            self.assign_screened(t, order, sc)
        }
    }

    /// `assign` without the screen: exact minimum-image costs and an optimal assignment
    /// for every species; the caller's tolerance test decides.
    fn assign_plain(&self, t: &Vector3<f64>, order: &[usize], sc: &mut Scratch) -> bool {
        sc.perm.clear();
        sc.perm.resize(self.a.frac.len(), 0);
        for &g in order {
            let (_, s, e) = self.a.groups[g];
            let m = e - s;
            sc.cost.clear();
            for i in 0..m {
                for j in 0..m {
                    let df = self.bf[s + j] + t - self.a.frac[s + i];
                    sc.cost.push(min_image(&df, &self.u, 0.0, false).0);
                }
            }
            optimal_assignment(&sc.cost, m, &mut sc.asg, &mut sc.seen, self.disabled);
            for i in 0..m {
                sc.perm[s + i] = s + sc.asg[i];
            }
        }
        true
    }

    /// `assign` that gives up as soon as some site has no partner within `screen2`, which
    /// no translation refinement could bring within the tolerance.
    fn assign_screened(&self, t: &Vector3<f64>, order: &[usize], sc: &mut Scratch) -> bool {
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
            optimal_assignment(&sc.cost, m, &mut sc.asg, &mut sc.seen, self.disabled);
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

/// Everything about one comparison that does not depend on the candidate lattice.
struct Pair<'a> {
    a: &'a Prepared,
    b: &'a Prepared,
    /// Metric tensor of A's lattice.
    ga: Matrix3<f64>,
    /// Length unit of the reported distances: mean (V/N)^(1/3) of the two cells.
    ls: f64,
    tol2: f64,
    screen2: f64,
    /// Species groups of A, smallest first, so that infeasible translations fail early.
    order: Vec<usize>,
    /// Site range of the anchor species (the least populated one).
    anchor_range: (usize, usize),
    disabled: Disabled,
}

impl<'a> Pair<'a> {
    fn new(a: &'a Prepared, b: &'a Prepared, p: &MatchParams) -> Self {
        let ls = 0.5 * (a.length_scale + b.length_scale);
        let tol = p.stol * ls;
        let mut order: Vec<usize> = (0..a.groups.len()).collect();
        order.sort_by_key(|&g| a.groups[g].2 - a.groups[g].1);
        let (_, s, e) = a.groups[order[0]];
        Pair {
            a,
            b,
            ga: a.lattice.transpose() * a.lattice,
            ls,
            tol2: tol * tol,
            screen2: 4.0 * tol * tol,
            order,
            anchor_range: (s, e),
            disabled: p.disabled,
        }
    }

    /// Distance frame for B expressed in basis `m` (B's fractional coordinates go to
    /// `bf`); None if the basis is degenerate.
    fn frame<'s>(&'s self, m: &Matrix3<i32>, bf: &'s mut Vec<Vector3<f64>>) -> Option<Frame<'s>> {
        let mf = m.map(|e| e as f64);
        let minv = mf.try_inverse()?;
        let lb = self.b.lattice * mf;
        let gavg = (self.ga + lb.transpose() * lb) * 0.5;
        let u = gavg.cholesky()?.l().transpose();
        // |x| <= screen and screen <= h_min/2 imply |r_i| <= 1/2, i.e. rounding is exact.
        let exact = !self.disabled.has(Technique::ExactRounding) && match u.try_inverse() {
            Some(ui) => {
                let rmax = (0..3).map(|i| ui.row(i).norm()).fold(0.0, f64::max);
                self.screen2 * 4.0 * rmax * rmax <= 1.0
            }
            None => false,
        };
        bf.clear();
        bf.extend(self.b.frac.iter().map(|f| minv * f));
        Some(Frame { a: self.a, bf, u, screen2: self.screen2, exact, disabled: self.disabled })
    }

    /// Assign, refine and test one anchored translation `t0`.
    fn try_translation(&self, frame: &Frame, t0: &Vector3<f64>, sc: &mut Scratch) -> Option<MatchResult> {
        if !frame.assign(t0, &self.order, sc) {
            return None;
        }
        let (t1, mut rms, mut maxd) = frame.score(t0, sc);
        if maxd * maxd > self.tol2 {
            // One re-assignment pass at the refined translation.
            if frame.assign(&t1, &self.order, sc) {
                let (_, r2, m2) = frame.score(&t1, sc);
                rms = r2;
                maxd = m2;
            }
        }
        (maxd * maxd <= self.tol2).then(|| MatchResult { rms: rms / self.ls, max_dist: maxd / self.ls })
    }

    /// All translations that put an `anchors` site of A on an anchor-species site of B,
    /// on lattice `m`. With `early_exit`, returns the first match; otherwise keeps the
    /// lowest-RMS match in `best` and returns None.
    fn search_lattice(
        &self,
        m: &Matrix3<i32>,
        anchors: &[usize],
        early_exit: bool,
        sc: &mut Scratch,
        best: &mut Option<MatchResult>,
    ) -> Option<MatchResult> {
        let mut bf = std::mem::take(&mut sc.bf);
        let mut found = None;
        if let Some(frame) = self.frame(m, &mut bf) {
            let (s, e) = self.anchor_range;
            for (&k, j) in anchors.iter().flat_map(|k| std::iter::repeat(k).zip(s..e)) {
                let Some(res) = self.try_translation(&frame, &(self.a.frac[k] - frame.bf[j]), sc) else {
                    continue;
                };
                if early_exit {
                    found = Some(res);
                    break;
                }
                if best.map_or(true, |b| res.rms < b.rms) {
                    *best = Some(res);
                }
            }
        }
        sc.bf = bf;
        found
    }
}

/// Match `b` onto `a`. With `early_exit`, returns the first match found;
/// otherwise the match with the smallest RMS displacement.
pub fn match_prepared(a: &Prepared, b: &Prepared, p: &MatchParams, early_exit: bool) -> Option<MatchResult> {
    if a.key != b.key || (!p.disabled.has(Technique::MinimaFilter) && !minima_compatible(a, b, p)) {
        return None;
    }
    if a.frac.is_empty() {
        return Some(MatchResult { rms: 0.0, max_dist: 0.0 });
    }
    let lattices = candidate_lattices(a, b, p);
    if lattices.is_empty() {
        return None;
    }
    let pair = Pair::new(a, b, p);
    let default_anchor = [pair.anchor_range.0];
    let mut best = None;
    let mut sc = Scratch::default();
    // A matching pair usually matches on the first lattice, so `fit` tries it before the
    // symmetry analysis, which only pays off when many lattices have to be searched.
    if early_exit && lattices.len() > 1 {
        if let Some(r) = pair.search_lattice(&lattices[0], &default_anchor, true, &mut sc, &mut best) {
            return Some(r);
        }
    }
    let (lattices, orbit) = if p.disabled.has(Technique::Symmetry) { (lattices, None) } else { distinct_lattices(lattices, a) };
    let anchors: &[usize] = orbit.unwrap_or(&default_anchor);
    for m in &lattices {
        if let Some(r) = pair.search_lattice(m, anchors, early_exit, &mut sc, &mut best) {
            return Some(r);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::{prepare, PrepOptions, Symmetry, Xtal};
    use crate::symmetry::symmetry;
    use crate::testutil::*;

    const OPT: PrepOptions = PrepOptions { primitive: true, scale: true, symprec: None, stol: 0.3, disabled: Disabled::NONE };
    const P: MatchParams = MatchParams { ltol: 0.2, stol: 0.3, angle_tol: 5.0, disabled: Disabled::NONE };

    /// Same structure, but with symmetry pruning disabled (identity only).
    fn without_symmetry(x: &Prepared) -> Prepared {
        let y = prepare(&Xtal { lattice: x.lattice, frac: x.frac.clone(), species: x.species.clone() },
                        &PrepOptions { primitive: false, ..OPT });
        let anchor = y.anchor().unwrap().0;
        y.symmetry.set(Symmetry { ops: vec![Matrix3::identity()], anchor_orbit: vec![anchor] }).unwrap();
        y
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

}
