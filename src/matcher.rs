//! Site matching of two prepared structures over the candidate lattices.

use crate::ablation::{Disabled, Technique};
use crate::lap;
pub use crate::lattice::MatchParams;
use crate::lattice::{candidate_lattices, candidate_supercells};
use crate::structure::{supercell_factor, Prepared};
use crate::symmetry::distinct_lattices;
use crate::xtal::shifts;
use nalgebra::{Matrix3, Vector3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchResult {
    /// RMS site displacement, in units of (V/N)^(1/3).
    pub rms: f64,
    /// Largest site displacement, in units of (V/N)^(1/3).
    pub max_dist: f64,
}

/// Cost added to pairs outside the screen. It exceeds any squared distance inside the
/// screen, so the assignment uses such a pair only when no permutation avoids it (and the
/// translation is then rejected).
const OUTSIDE_SCREEN: f64 = 1e6;

/// Minimum-image squared distance of fractional displacement `df` under basis `u`.
/// Starts from rounding and only scans neighbour images when the rounded image is
/// further than `screen2` (where exactness matters for the accept/reject decision).
#[inline]
pub fn min_image(df: &Vector3<f64>, u: &Matrix3<f64>, screen2: f64, exact: bool) -> (f64, Vector3<f64>) {
    let r = df.map(|e| e - e.round());
    let c = u * r;
    let mut best = c.norm_squared();
    let mut best_r = r;
    if !exact && best > screen2 {
        // The zero shift reproduces `best` and is never taken (strict <).
        for rr in shifts(1).map(|s| r + s) {
            let d = (u * rr).norm_squared();
            if d < best {
                best = d;
                best_r = rr;
            }
        }
    }
    (best, best_r)
}

/// Whether rounding fractional displacements gives the minimum image for every
/// displacement of squared length up to `screen2` under basis `u`.
pub fn rounding_is_exact(u: &Matrix3<f64>, screen2: f64) -> bool {
    // |x| <= screen and screen <= h_min/2 imply |r_i| <= 1/2, i.e. rounding is exact.
    match u.try_inverse() {
        Some(ui) => {
            let rmax = (0..3).map(|i| ui.row(i).norm()).fold(0.0, f64::max);
            screen2 * 4.0 * rmax * rmax <= 1.0
        }
        None => false,
    }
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
            if !self.screened_costs(t, s, m, sc) {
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

    /// Costs of the species group at sites `s..s + m` into `sc.cost`. Returns false as soon
    /// as some A site, or in the end some B site, has no partner within `screen2`.
    fn screened_costs(&self, t: &Vector3<f64>, s: usize, m: usize, sc: &mut Scratch) -> bool {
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
                sc.cost[i * m + j] = if ok { d2 } else { OUTSIDE_SCREEN + d2 };
            }
            if !row_ok {
                return false;
            }
        }
        sc.col_ok.iter().all(|&c| c)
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

/// Lattice vectors of B (integer, in B's basis) inside the supercell spanned by the
/// columns of `m`: one per coset of the supercell lattice, |det m| of them.
pub fn cell_translations(m: &Matrix3<i32>, minv: &Matrix3<f64>) -> Vec<Vector3<f64>> {
    // The cell m [0,1)^3 lies within [lo, hi] on each axis.
    let lo: [i32; 3] = std::array::from_fn(|i| m.row(i).iter().filter(|&&e| e < 0).sum());
    let hi: [i32; 3] = std::array::from_fn(|i| m.row(i).iter().filter(|&&e| e > 0).sum());
    // Inside the cell: fractional coordinates in [0, 1); they are multiples of 1/|det m|.
    const EPS: f64 = 1e-9;
    let inside = |n: &Vector3<f64>| (minv * n).iter().all(|&y| (-EPS..1.0 - EPS).contains(&y));
    let mut out = Vec::new();
    for i in lo[0]..=hi[0] {
        for j in lo[1]..=hi[1] {
            let row = (lo[2]..=hi[2]).map(|k| Vector3::new(i as f64, j as f64, k as f64));
            out.extend(row.filter(&inside));
        }
    }
    out
}

/// A match, with the lattice and starting translation that produced it (enough to redo it).
#[derive(Clone, Copy)]
struct Found {
    res: MatchResult,
    m: Matrix3<i32>,
    t0: Vector3<f64>,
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
    /// A has `k` times the sites of B; B is searched as supercells of volume k.
    k: usize,
    disabled: Disabled,
}

impl<'a> Pair<'a> {
    fn new(a: &'a Prepared, b: &'a Prepared, p: &MatchParams, k: usize) -> Self {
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
            k,
            disabled: p.disabled,
        }
    }

    /// Distance frame for B expressed in basis `m` (B's fractional coordinates go to
    /// `bf`, with the `k` images of each site in the supercell next to each other, so
    /// that B's species groups line up with A's); None if the basis is degenerate.
    fn frame<'s>(&'s self, m: &Matrix3<i32>, bf: &'s mut Vec<Vector3<f64>>) -> Option<Frame<'s>> {
        let mf = m.map(|e| e as f64);
        let minv = mf.try_inverse()?;
        let lb = self.b.lattice * mf;
        let gavg = (self.ga + lb.transpose() * lb) * 0.5;
        let u = gavg.cholesky()?.l().transpose();
        let exact = !self.disabled.has(Technique::ExactRounding) && rounding_is_exact(&u, self.screen2);
        bf.clear();
        if self.k == 1 {
            bf.extend(self.b.frac.iter().map(|f| minv * f));
        } else {
            let cosets = cell_translations(m, &minv);
            if cosets.len() != self.k {
                return None;
            }
            bf.extend(self.b.frac.iter().flat_map(|f| cosets.iter().map(move |c| minv * (f + c))));
        }
        Some(Frame { a: self.a, bf, u, screen2: self.screen2, exact, disabled: self.disabled })
    }

    /// Assign, refine and test one anchored translation `t0`.
    /// On a match, also returns the refined translation, and `sc.perm` holds the assignment
    /// (a failed re-assignment leaves the first pass's result, which is then rejected).
    fn try_translation(&self, frame: &Frame, t0: &Vector3<f64>, sc: &mut Scratch) -> Option<(MatchResult, Vector3<f64>)> {
        if !frame.assign(t0, &self.order, sc) {
            return None;
        }
        let (mut t, mut rms, mut maxd) = frame.score(t0, sc);
        if maxd * maxd > self.tol2 {
            // One re-assignment pass at the refined translation.
            let t1 = t;
            if frame.assign(&t1, &self.order, sc) {
                (t, rms, maxd) = frame.score(&t1, sc);
            }
        }
        (maxd * maxd <= self.tol2).then(|| (MatchResult { rms: rms / self.ls, max_dist: maxd / self.ls }, t))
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
        best: &mut Option<Found>,
    ) -> Option<Found> {
        let mut bf = std::mem::take(&mut sc.bf);
        let mut found = None;
        if let Some(frame) = self.frame(m, &mut bf) {
            // The k images of a B site differ by lattice vectors of B, which map B's
            // supercell onto itself: one image per site gives every distinct translation.
            let (s, e) = self.anchor_range;
            let targets = (s..e).step_by(self.k);
            for (&k, j) in anchors.iter().flat_map(|k| std::iter::repeat(k).zip(targets.clone())) {
                let t0 = self.a.frac[k] - frame.bf[j];
                let Some((res, _)) = self.try_translation(&frame, &t0, sc) else {
                    continue;
                };
                let hit = Found { res, m: *m, t0 };
                if early_exit {
                    found = Some(hit);
                    break;
                }
                if best.is_none_or(|b| res.rms < b.res.rms) {
                    *best = Some(hit);
                }
            }
        }
        sc.bf = bf;
        found
    }
}

/// Match `b` onto `a`. With `early_exit`, returns the first match found;
/// otherwise the match with the smallest RMS displacement. With `p.attempt_supercell`,
/// cells whose compositions differ by an integer factor are matched too, the larger
/// against supercells of the smaller.
pub fn match_prepared(a: &Prepared, b: &Prepared, p: &MatchParams, early_exit: bool) -> Option<MatchResult> {
    let found = if a.key == b.key {
        match_cells(a, b, p, early_exit, 1)
    } else if !p.attempt_supercell {
        None
    } else if let Some(k) = supercell_factor(&a.key, &b.key) {
        match_cells(a, b, p, early_exit, k)
    } else {
        match_cells(b, a, p, early_exit, supercell_factor(&b.key, &a.key)?)
    };
    found.map(|f| f.res)
}

/// The lowest-RMS match of `b` onto `a`, and how the two cells line up.
#[derive(Clone, Debug, PartialEq)]
pub struct Alignment {
    pub result: MatchResult,
    /// B's lattice times `m` spans the cell matched to A's lattice (a supercell of B when k > 1).
    pub m: Matrix3<i32>,
    /// A has `k` times as many sites as B.
    pub k: usize,
    /// `a.frac[i] ≈ m⁻¹ (b.frac[perm[i] / k] + n) + t` modulo A's lattice, for some
    /// lattice vector n of B.
    pub t: Vector3<f64>,
    /// `perm[i] / k`: the B site matched to A site `i` (`perm[i] % k`: which of its images).
    pub perm: Vec<usize>,
}

/// Like `match_prepared` without early exit, for `a` with k >= 1 times the sites of `b`
/// (supercells are tried whatever `p.attempt_supercell` says), returning the alignment.
pub fn align(a: &Prepared, b: &Prepared, p: &MatchParams) -> Option<Alignment> {
    let k = supercell_factor(&a.key, &b.key)?;
    let found = match_cells(a, b, p, false, k)?;
    if a.frac.is_empty() {
        return Some(Alignment { result: found.res, m: found.m, k, t: found.t0, perm: Vec::new() });
    }
    // Redo the best translation to recover its assignment and refined translation.
    let pair = Pair::new(a, b, p, k);
    let (mut bf, mut sc) = (Vec::new(), Scratch::default());
    let frame = pair.frame(&found.m, &mut bf)?;
    let (result, t) = pair.try_translation(&frame, &found.t0, &mut sc)?;
    Some(Alignment { result, m: found.m, k, t, perm: sc.perm })
}

/// Match `b`, as supercells of volume `k`, onto `a` (which has k times B's sites).
fn match_cells(a: &Prepared, b: &Prepared, p: &MatchParams, early_exit: bool, k: usize) -> Option<Found> {
    if a.frac.is_empty() {
        let res = MatchResult { rms: 0.0, max_dist: 0.0 };
        return Some(Found { res, m: Matrix3::identity(), t0: Vector3::zeros() });
    }
    let lattices = if k == 1 { candidate_lattices(a, b, p) } else { candidate_supercells(a, b, p, k) };
    if lattices.is_empty() {
        return None;
    }
    let pair = Pair::new(a, b, p, k);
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
    use crate::structure::{prepare, PrepOptions, Symmetry};
    use crate::xtal::Xtal;
    use crate::symmetry::symmetry;
    use crate::testutil::*;

    const OPT: PrepOptions = PrepOptions::DEFAULT;
    const P: MatchParams = MatchParams::DEFAULT;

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
            for (b, early) in others.iter().flat_map(|b| [(b, true), (b, false)]) {
                let r = match_prepared(&a, b, &P, early);
                let r0 = match_prepared(&a0, b, &P, early);
                assert_eq!(r.is_some(), r0.is_some());
                if let (Some(r), Some(r0), false) = (r, r0, early) {
                    assert!((r.rms - r0.rms).abs() < 1e-9, "{} vs {}", r.rms, r0.rms);
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 42);
    }

    /// Supercell matrices of volume 2 and 3, as column matrices.
    fn supercell_matrices() -> [Matrix3<f64>; 4] {
        [
            Matrix3::new(2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            Matrix3::new(1.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            Matrix3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 3.0),
            Matrix3::new(1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
        ]
    }

    #[test]
    fn cell_translations_are_one_per_coset() {
        for m in supercell_matrices() {
            let mi = m.map(|e| e as i32);
            let t = cell_translations(&mi, &m.try_inverse().unwrap());
            assert_eq!(t.len() as f64, m.determinant().abs().round());
            assert!(t.contains(&Vector3::zeros()));
        }
    }

    #[test]
    fn attempt_supercell_matches_cells_that_do_not_reduce() {
        // A tight symprec keeps the noisy supercells from reducing to the primitive cell.
        let tight = PrepOptions { symprec: Some(0.01), ..OPT };
        let unreduced = PrepOptions { primitive: false, ..OPT };
        let sp = MatchParams { attempt_supercell: true, ..P };
        let mut rng = Rng(23);
        for (trial, m) in supercell_matrices().iter().cycle().take(12).enumerate() {
            let x = random_xtal(&mut rng, 2 + trial % 3);
            let k = m.determinant().abs().round() as usize;
            let noisy = disguise(&supercell(&x, m, 0.1, &mut rng), &unimodular(trial), &mut rng, 0.0);
            let (small, big) = (prepare(&x, &tight), prepare(&noisy, &tight));
            assert_eq!(big.frac.len(), k * small.frac.len(), "trial {trial}");
            assert!(match_prepared(&small, &big, &P, false).is_none());
            let r = match_prepared(&small, &big, &sp, false).expect("supercell match");
            assert_eq!(match_prepared(&big, &small, &sp, false), Some(r), "order of the arguments");
            assert!(match_prepared(&small, &big, &sp, true).is_some());
            // Reference: the same supercell built explicitly, matched cell to cell. The
            // supercell search also tries other supercells of volume k, so it can only do better.
            let explicit = prepare(&supercell(&x, m, 0.0, &mut rng), &unreduced);
            let r1 = match_prepared(&explicit, &prepare(&noisy, &unreduced), &P, false).expect("explicit match");
            assert!(r.rms <= r1.rms + 1e-9, "trial {trial}: {} > {}", r.rms, r1.rms);
        }
    }

    #[test]
    fn attempt_supercell_verdict_equals_cell_to_cell_verdict() {
        // Against an exact supercell of `other`, `x` matches iff it matches `other` itself.
        let sp = MatchParams { attempt_supercell: true, ..P };
        let mut rng = Rng(29);
        let mut matched = 0;
        for trial in 0..24 {
            let m = supercell_matrices()[trial % 4];
            let x = random_xtal(&mut rng, 2 + trial % 4);
            let other = if trial % 3 == 0 { disguise(&x, &unimodular(trial), &mut rng, 0.05) } else { random_xtal(&mut rng, 2 + trial % 4) };
            let big = prepare(&supercell(&other, &m, 0.0, &mut rng), &PrepOptions { primitive: false, ..OPT });
            let direct = match_prepared(&prepare(&x, &OPT), &prepare(&other, &OPT), &P, true).is_some();
            assert_eq!(match_prepared(&prepare(&x, &OPT), &big, &sp, true).is_some(), direct, "trial {trial}");
            matched += direct as usize;
        }
        assert!((8..24).contains(&matched), "both verdicts must occur ({matched} matches)");
        // Compositions that are not multiples of each other are never compared.
        let a = prepare(&rocksalt(), &OPT);
        let b = prepare(&random_xtal(&mut rng, 3), &OPT);
        assert!(match_prepared(&a, &b, &sp, false).is_none());
    }

    #[test]
    fn min_image_matches_brute_force() {
        let mut rng = Rng(17);
        let red = moyo::base::Lattice { basis: random_xtal(&mut rng, 1).lattice }.niggli_reduce().unwrap().0.basis;
        for _ in 0..500 {
            let df = rng.vec() * 6.0;
            let (d2, r) = min_image(&df, &red, 0.0, false); // screen 0: always scan neighbours
            let brute = shifts(3).map(|s| (red * (df + s)).norm_squared()).fold(f64::INFINITY, f64::min);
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
