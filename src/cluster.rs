//! Which sites of a reference cluster (or molecule) a finite structure occupies:
//! vacancies, substitutions and interstitials, or the decoration of a partially occupied
//! reference.
//!
//! Missing and extra atoms move the centroid, so unlike `molecule` the search cannot
//! centre both sides. Instead it puts up to three widely spaced anchor atoms of the
//! structure on every tuple of reference sites with the same distances (within the
//! screen), and refines the rigid fit on the atoms that then sit on sites.

use crate::molecule::{kabsch, Molecule};
use crate::occupancy::{accepted, assign, score, Best, Bound, Fit, Near, Occupation, Score, SiteKinds};
use crate::xtal::shifts;
use nalgebra::{Matrix3, Vector3};

/// A reference cluster: its sites (Cartesian, Å) and what each allows.
#[derive(Clone, Debug)]
pub struct ClusterReference {
    pub pos: Vec<Vector3<f64>>,
    pub kinds: SiteKinds,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterParams {
    /// Site tolerance as a fraction of the reference's median nearest-neighbour distance.
    pub stol: f64,
    /// Also try the mirror image of the structure.
    pub allow_reflection: bool,
}

/// Translation and rotation refinements after the first assignment (see `defects`).
const MAX_REFINE: usize = 4;

/// Anchor sets tried (see `defects`); later sets avoid the atoms of earlier ones.
const MAX_ANCHORS: usize = 4;

/// A third anchor closer than this fraction of the first two's distance to their line
/// leaves the rotation about that line poorly defined; it is then left out.
const MIN_SPREAD: f64 = 0.2;

/// Neighbours of an atom: those within this many nearest-neighbour spacings (between the
/// first and second neighbour shells of close-packed structures).
const NEIGHBOUR_SHELL: f64 = 1.2;

/// Spacing assumed when neither side has two atoms; any length works, since a single
/// atom is always placed exactly on a site.
const SINGLE_ATOM_SPACING: f64 = 1.0;

/// Assignment of `x`'s atoms to the sites of `r` after the best rigid motion (and mirror,
/// if allowed). None if fewer than half of the atoms sit on sites.
pub fn cluster_occupation(x: &Molecule, r: &ClusterReference, p: &ClusterParams) -> Option<Occupation> {
    if x.pos.is_empty() || r.pos.is_empty() {
        return None;
    }
    let spacing = median_nn(&r.pos).or_else(|| median_nn(&x.pos)).unwrap_or(SINGLE_ATOM_SPACING);
    let tol = p.stol * spacing;
    let mirrors: &[f64] = if p.allow_reflection { &[1.0, -1.0] } else { &[1.0] };
    let grid = CubeGrid::new(&r.pos, 2.0 * tol);
    let firsts = orbit_representatives(r, spacing);
    let mut best: Option<(f64, Placement)> = None;
    for &sign in mirrors {
        let xs: Vec<Vector3<f64>> = x.pos.iter().map(|q| q * sign).collect();
        let search = Search { xs: &xs, species: &x.species, r, grid: &grid, firsts: &firsts, spacing, tol2: tol * tol, screen2: 4.0 * tol * tol };
        if let Some(pl) = search.best() {
            if best.as_ref().is_none_or(|b| pl.score < b.1.score) {
                best = Some((sign, pl));
            }
        }
    }
    let (sign, pl) = best?;
    accepted(&pl.score, x.pos.len()).then(|| report(x, r, sign, &pl))
}

/// Tolerance of "exact" symmetry of a reference, as a fraction of its spacing: tight, so
/// that only references symmetric to about this precision are treated as symmetric.
const SYM_TOL: f64 = 1e-4;

/// One site per orbit of the reference's proper rotations that keep site kinds. Seeds
/// whose first anchor sits on sites of the same orbit give the same placements, rotated,
/// so the first anchor needs only these sites.
fn orbit_representatives(r: &ClusterReference, spacing: f64) -> Vec<usize> {
    let tol = SYM_TOL * spacing;
    let same = |i: usize, j: usize| r.kinds.allowed[i] == r.kinds.allowed[j] && r.kinds.vacancy_ok[i] == r.kinds.vacancy_ok[j];
    let grid = CubeGrid::new(&r.pos, spacing);
    // Rotations taking the reference's own anchors onto tuples of sites at their distances.
    let probe = Search { xs: &r.pos, species: &[], r, grid: &grid, firsts: &[], spacing, tol2: tol * tol, screen2: tol * tol };
    let Some(anchors) = probe.anchors(&[]) else { return Vec::new() };
    let ax: Vec<Vector3<f64>> = anchors.iter().map(|&a| r.pos[a]).collect();
    let mut least: Vec<usize> = (0..r.pos.len()).collect();
    for (_, t) in probe.site_tuples(&anchors, None) {
        let t = &t[..anchors.len()];
        if !anchors.iter().zip(t).all(|(&a, &j)| same(a, j)) {
            continue;
        }
        let g = Rigid::fit(&ax, &t.iter().map(|&j| r.pos[j]).collect::<Vec<_>>());
        let image = |i: usize| {
            let mut hit = None;
            probe.sites_near(&g, i, tol * tol, |j, _| hit = hit.or(same(i, j).then_some(j)));
            hit
        };
        if let Some(perm) = (0..r.pos.len()).map(image).collect::<Option<Vec<usize>>>() {
            least.iter_mut().zip(&perm).for_each(|(l, &j)| *l = (*l).min(j));
        }
    }
    // The operations form a group, so the least image of a site is the least of its orbit.
    (0..r.pos.len()).filter(|&i| least[i] == i).collect()
}

/// The item with the largest `f` (the last of equals).
fn arg_best(items: impl Iterator<Item = usize>, f: impl Fn(usize) -> f64) -> Option<usize> {
    items.max_by(|&i, &j| f(i).total_cmp(&f(j)))
}

/// Median distance from each point to its nearest neighbour; None for fewer than two.
fn median_nn(pos: &[Vector3<f64>]) -> Option<f64> {
    let nn = |i: usize| (0..pos.len()).filter(|&j| j != i).map(|j| (pos[i] - pos[j]).norm()).fold(f64::INFINITY, f64::min);
    let mut d: Vec<f64> = (0..pos.len()).map(nn).collect();
    d.sort_by(f64::total_cmp);
    (pos.len() >= 2).then(|| d[d.len() / 2])
}

/// Rigid motion `y = rot * x + t` taking the structure into the reference's frame.
#[derive(Clone, Copy, Debug)]
struct Rigid {
    rot: Matrix3<f64>,
    t: Vector3<f64>,
}

impl Rigid {
    fn apply(&self, x: &Vector3<f64>) -> Vector3<f64> {
        self.rot * x + self.t
    }

    /// Least-squares proper motion taking `xs[k]` onto `ps[k]`.
    fn fit(xs: &[Vector3<f64>], ps: &[Vector3<f64>]) -> Self {
        let centroid = |v: &[Vector3<f64>]| v.iter().sum::<Vector3<f64>>() / v.len() as f64;
        let (cx, cp) = (centroid(xs), centroid(ps));
        let a: Vec<Vector3<f64>> = ps.iter().map(|p| p - cp).collect();
        let b: Vec<Vector3<f64>> = xs.iter().map(|x| x - cx).collect();
        let rot = kabsch(&a, &b);
        Rigid { rot, t: cp - rot * cx }
    }

    /// Proper motion taking the frame of three points `x` (origin `x[0]`, axes along
    /// `x[1] - x[0]` and in the plane of all three) onto that of `p`: exact when the
    /// triangles are congruent, and much cheaper than `fit`; seeds only need it roughly.
    fn from_frames(x: &[Vector3<f64>; 3], p: &[Vector3<f64>; 3]) -> Option<Self> {
        let frame = |v: &[Vector3<f64>; 3]| -> Option<Matrix3<f64>> {
            let e1 = (v[1] - v[0]).try_normalize(1e-9)?;
            let w = v[2] - v[0];
            let e2 = (w - e1 * w.dot(&e1)).try_normalize(1e-9)?;
            Some(Matrix3::from_columns(&[e1, e2, e1.cross(&e2)]))
        };
        let rot = frame(p)? * frame(x)?.transpose();
        let (cx, cp) = ((x[0] + x[1] + x[2]) / 3.0, (p[0] + p[1] + p[2]) / 3.0);
        Some(Rigid { rot, t: cp - rot * cx })
    }
}

struct Placement {
    motion: Rigid,
    site_of: Vec<Option<usize>>,
    score: Score,
}

/// Points binned in a box of cubes at least the screen radius wide, so that every point
/// within that radius of a query is in the 27 cubes around the query's cube.
struct CubeGrid {
    origin: Vector3<f64>,
    size: f64,
    dims: [usize; 3],
    bins: Vec<Vec<usize>>,
}

/// Most cubes per point: sparse inputs (molecules far apart) get larger cubes instead of
/// a huge, mostly empty box.
const CUBES_PER_POINT: f64 = 8.0;

impl CubeGrid {
    fn new(pos: &[Vector3<f64>], size: f64) -> Self {
        let lo = pos.iter().fold(Vector3::repeat(f64::INFINITY), |a, p| a.inf(p));
        let hi = pos.iter().fold(Vector3::repeat(f64::NEG_INFINITY), |a, p| a.sup(p));
        let extent = if pos.is_empty() { Vector3::zeros() } else { hi - lo };
        let volume = (extent.x + size) * (extent.y + size) * (extent.z + size);
        let size = size.max((volume / (CUBES_PER_POINT * pos.len().max(1) as f64)).cbrt());
        let dims = std::array::from_fn(|i| (extent[i] / size) as usize + 1);
        let origin = if pos.is_empty() { Vector3::zeros() } else { lo };
        let mut grid = CubeGrid { origin, size, dims, bins: vec![Vec::new(); dims.iter().product()] };
        for (j, p) in pos.iter().enumerate() {
            let c = grid.cell(p).expect("inside its own box");
            grid.bins[c].push(j);
        }
        grid
    }

    /// Cube coordinates of `p` (may be outside the box).
    fn coords(&self, p: &Vector3<f64>) -> [i64; 3] {
        std::array::from_fn(|i| ((p[i] - self.origin[i]) / self.size).floor() as i64)
    }

    fn index(&self, c: [i64; 3]) -> Option<usize> {
        let inside = (0..3).all(|i| c[i] >= 0 && (c[i] as usize) < self.dims[i]);
        inside.then(|| (c[0] as usize * self.dims[1] + c[1] as usize) * self.dims[2] + c[2] as usize)
    }

    fn cell(&self, p: &Vector3<f64>) -> Option<usize> {
        self.index(self.coords(p))
    }

    fn around(&self, p: &Vector3<f64>, mut visit: impl FnMut(usize)) {
        let c = self.coords(p);
        for d in shifts(1) {
            if let Some(b) = self.index([c[0] + d.x as i64, c[1] + d.y as i64, c[2] + d.z as i64]) {
                self.bins[b].iter().for_each(|&j| visit(j));
            }
        }
    }
}

struct Search<'a> {
    xs: &'a [Vector3<f64>],
    species: &'a [i32],
    r: &'a ClusterReference,
    grid: &'a CubeGrid,
    /// Sites the first anchor is put on (see `orbit_representatives`).
    firsts: &'a [usize],
    /// Typical nearest-neighbour distance of the reference.
    spacing: f64,
    tol2: f64,
    screen2: f64,
}

impl Search<'_> {
    fn fit(&self, i: usize, j: usize) -> Fit {
        self.r.kinds.fit(j, self.species[i])
    }

    /// The best placement over anchor sets.
    fn best(&self) -> Option<Placement> {
        let n = self.xs.len();
        let score = |p: &Placement| p.score;
        let mut best = Best { placement: None };
        let mut used = Vec::new();
        for _ in 0..MAX_ANCHORS {
            let Some(anchors) = self.anchors(&used) else { break };
            used.extend(&anchors);
            best.search_split(n, self.seeds(&anchors), |m, limit| self.bound(m, limit), |m| self.evaluate(*m), score);
            // Anchors are well-coordinated atoms, rarely interstitials: once all of them sit
            // on sites in an accepted placement, the seeds included the optimum's.
            let anchored = |b: &Placement| accepted(&b.score, n) && anchors.iter().all(|&a| b.site_of[a].is_some());
            if best.done(score) || best.placement.as_ref().is_some_and(anchored) {
                break;
            }
        }
        best.placement
    }

    /// Up to three widely spaced, well-coordinated atoms not in `used`: the one nearest the
    /// centroid, the one farthest from it, and the one farthest from the line through both.
    fn anchors(&self, used: &[usize]) -> Option<Vec<usize>> {
        let xs = self.xs;
        let embedded = self.embedded();
        let pool: Vec<usize> = (0..xs.len()).filter(|i| !used.contains(i) && embedded[*i]).collect();
        let pool = if pool.is_empty() { (0..xs.len()).filter(|i| !used.contains(i)).collect() } else { pool };
        let c = xs.iter().sum::<Vector3<f64>>() / xs.len() as f64;
        let a1 = arg_best(pool.iter().copied(), |i| -(xs[i] - c).norm())?;
        let Some(a2) = arg_best(pool.iter().copied().filter(|&i| i != a1), |i| (xs[i] - xs[a1]).norm()) else {
            return Some(vec![a1]);
        };
        let axis = (xs[a2] - xs[a1]).normalize();
        let off_line = |i: usize| (xs[i] - xs[a1]).cross(&axis).norm();
        let a3 = arg_best(pool.iter().copied().filter(|&i| i != a1 && i != a2), off_line);
        match a3 {
            Some(a3) if off_line(a3) >= MIN_SPREAD * (xs[a2] - xs[a1]).norm() => Some(vec![a1, a2, a3]),
            _ => Some(vec![a1, a2]),
        }
    }

    /// Atoms with at least the median number of neighbours within `NEIGHBOUR_SHELL`
    /// spacings. Adatoms and other outliers, likely interstitials, are left out, so that
    /// anchors are likely on sites.
    fn embedded(&self) -> Vec<bool> {
        let xs = self.xs;
        let r2 = (NEIGHBOUR_SHELL * self.spacing).powi(2);
        let count = |i: usize| xs.iter().filter(|y| (*y - xs[i]).norm_squared() <= r2).count();
        let counts: Vec<usize> = (0..xs.len()).map(count).collect();
        let mut sorted = counts.clone();
        sorted.sort_unstable();
        let median = sorted[sorted.len() / 2];
        counts.iter().map(|&c| c >= median).collect()
    }

    /// Distinct reference sites, one per anchor, whose distances differ from the anchors'
    /// by at most the screen radius (each anchor within the tolerance of its site), the
    /// first from `firsts` if given; with the number of anchors on a site that does not
    /// allow their element.
    fn site_tuples(&self, anchors: &[usize], firsts: Option<&[usize]>) -> Vec<(usize, [usize; 3])> {
        let (xs, ps) = (self.xs, &self.r.pos);
        let screen = self.screen2.sqrt();
        let all: Vec<usize> = (0..ps.len()).collect();
        let mut tuples: Vec<(usize, [usize; 3])> = vec![(0, [0; 3])];
        for (l, &a) in anchors.iter().enumerate() {
            let sites = if l == 0 { firsts.unwrap_or(&all) } else { &all };
            let want: Vec<f64> = (0..l).map(|q| (xs[a] - xs[anchors[q]]).norm()).collect();
            let fits = |t: &[usize; 3], j: usize| (0..l).all(|q| t[q] != j && ((ps[j] - ps[t[q]]).norm() - want[q]).abs() <= screen);
            let wrong = |j: usize| usize::from(self.species.get(a).is_some_and(|&z| !self.r.kinds.allows(j, z)));
            let mut next = Vec::new();
            for (c, t) in &tuples {
                for &j in sites.iter().filter(|&&j| fits(t, j)) {
                    let mut u = *t;
                    u[l] = j;
                    next.push((c + wrong(j), u));
                }
            }
            tuples = next;
        }
        tuples
    }

    /// Motions putting the anchors on site tuples, with the number of anchors on a site
    /// that does not allow their element.
    fn seeds(&self, anchors: &[usize]) -> Vec<(usize, Rigid)> {
        let ax: Vec<Vector3<f64>> = anchors.iter().map(|&a| self.xs[a]).collect();
        let motion = |t: &[usize; 3]| {
            let ps: Vec<Vector3<f64>> = t[..ax.len()].iter().map(|&j| self.r.pos[j]).collect();
            let three = |v: &[Vector3<f64>]| [v[0], v[1], v[2]];
            let quick = (ax.len() == 3).then(|| Rigid::from_frames(&three(&ax), &three(&ps))).flatten();
            quick.unwrap_or_else(|| Rigid::fit(&ax, &ps))
        };
        let firsts = (!self.firsts.is_empty()).then_some(self.firsts);
        self.site_tuples(anchors, firsts).iter().map(|(c, t)| (*c, motion(t))).collect()
    }

    /// Reference sites within squared radius `r2` of atom `i` under `motion`, with squared
    /// distances.
    fn sites_near(&self, motion: &Rigid, i: usize, r2: f64, mut visit: impl FnMut(usize, f64)) {
        let y = motion.apply(&self.xs[i]);
        self.grid.around(&y, |j| {
            let d2 = (self.r.pos[j] - y).norm_squared();
            if d2 <= r2 {
                visit(j, d2);
            }
        });
    }

    /// Screen counts of `motion` (see `Bound`); None once more than `limit` atoms are
    /// off-site.
    fn bound(&self, motion: &Rigid, limit: usize) -> Option<Bound> {
        Bound::count(self.xs.len(), limit, self.r.kinds.sites(1), |i| {
            let (mut any, mut allowed) = (false, false);
            self.sites_near(motion, i, self.screen2, |j, _| {
                any = true;
                allowed |= !self.fit(i, j).substitution;
            });
            (any, allowed)
        })
    }

    fn near(&self, motion: &Rigid, r2: f64) -> Near {
        let near_one = |i: usize| {
            let mut c = Vec::new();
            self.sites_near(motion, i, r2, |j, d2| c.push((j, d2)));
            c
        };
        (0..self.xs.len()).map(near_one).collect()
    }

    /// Assign at the screen radius, then refit the motion on the atoms on sites and
    /// reassign within the tolerance until the assignment is stable.
    fn evaluate(&self, mut motion: Rigid) -> Placement {
        let fit = |i: usize, j: usize| self.fit(i, j);
        let mut r2 = self.screen2;
        let mut last: Option<Vec<Option<usize>>> = None;
        for _ in 0..MAX_REFINE {
            let site_of = assign(&self.near(&motion, r2), r2, &fit);
            if r2 == self.tol2 && last.as_ref() == Some(&site_of) {
                break;
            }
            let pairs: Vec<(Vector3<f64>, Vector3<f64>)> =
                site_of.iter().zip(self.xs).filter_map(|(s, x)| s.map(|j| (*x, self.r.pos[j]))).collect();
            if !pairs.is_empty() {
                let (xs, ps): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
                motion = Rigid::fit(&xs, &ps);
            }
            (last, r2) = (Some(site_of), self.tol2);
        }
        let near = self.near(&motion, self.tol2);
        let site_of = assign(&near, self.tol2, &fit);
        Placement { motion, score: score(&near, &site_of, &fit, self.r.kinds.sites(1)), site_of }
    }
}

/// Reference sites in the structure's frame (undoing the motion and the mirror `sign`).
fn report(x: &Molecule, r: &ClusterReference, sign: f64, pl: &Placement) -> Occupation {
    let m = pl.motion;
    let site_pos = r.pos.iter().map(|p| m.rot.transpose() * (p - m.t) * sign).collect();
    let distance = (0..x.pos.len()).map(|i| pl.site_of[i].map_or(f64::NAN, |j| (m.apply(&(x.pos[i] * sign)) - r.pos[j]).norm())).collect();
    Occupation { site_ref: (0..r.pos.len()).collect(), site_pos, site_of: pl.site_of.clone(), distance }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Rng;

    const P: ClusterParams = ClusterParams { stol: 0.3, allow_reflection: false };

    /// Fcc points (a = 4 Å) within `radius` of the origin, randomly Cu, Ag or Au (so that
    /// the mapping is unique).
    fn fcc_cluster(radius: f64, rng: &mut Rng) -> ClusterReference {
        let mut pos = Vec::new();
        for v in shifts(4) {
            if (v.x + v.y + v.z) as i32 % 2 == 0 && (v * 2.0).norm() <= radius {
                pos.push(v * 2.0);
            }
        }
        let species: Vec<i32> = pos.iter().map(|_| [29, 47, 79][(rng.f() * 3.0) as usize]).collect();
        ClusterReference { pos, kinds: SiteKinds::ordered(&species) }
    }

    /// The reference's sites as a structure (minus `gone`), moved rigidly, re-ordered and
    /// with noise; returns it and, per atom, its reference site.
    fn moved(r: &ClusterReference, gone: &[usize], rng: &mut Rng, noise: f64) -> (Molecule, Vec<usize>) {
        let rot = *nalgebra::Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(rng.vec() + Vector3::new(0.2, 0.0, 0.0)), 6.0 * rng.f()).matrix();
        let shift = rng.vec() * 10.0;
        let keep: Vec<usize> = (0..r.pos.len()).filter(|j| !gone.contains(j)).collect();
        let order: Vec<usize> = rng.perm(keep.len()).into_iter().map(|i| keep[i]).collect();
        let pos = order.iter().map(|&j| rot * r.pos[j] + shift + rng.vec() * (2.0 * noise)).collect();
        let species = order.iter().map(|&j| r.kinds.allowed[j][0]).collect();
        (Molecule { pos, species }, order)
    }

    #[test]
    fn cube_grid_finds_every_point_within_its_size() {
        let mut rng = Rng(41);
        let pos: Vec<Vector3<f64>> = (0..200).map(|_| rng.vec() * 20.0).collect();
        let grid = CubeGrid::new(&pos, 1.7);
        for _ in 0..200 {
            let q = rng.vec() * 22.0;
            let mut seen = Vec::new();
            grid.around(&q, |j| seen.push(j));
            let within: Vec<usize> = (0..pos.len()).filter(|&j| (pos[j] - q).norm() <= 1.7).collect();
            assert!(within.iter().all(|j| seen.contains(j)));
            let n = seen.len();
            seen.dedup();
            assert_eq!(seen.len(), n);
        }
    }

    #[test]
    fn vacancies_in_a_moved_cluster_are_the_removed_sites() {
        let mut rng = Rng(23);
        let r = fcc_cluster(4.1, &mut rng); // 19 atoms
        for trial in 0..6 {
            let gone = [trial * 7 % r.pos.len(), (trial * 7 + 3) % r.pos.len()];
            let (x, truth) = moved(&r, &gone, &mut rng, 0.05);
            let o = cluster_occupation(&x, &r, &P).expect("a defective copy");
            let got: Vec<usize> = o.site_of.iter().map(|e| e.expect("on a site")).collect();
            assert_eq!(got, truth, "trial {trial}");
            assert!(o.distance.iter().all(|&d| d < 0.15));
            for i in 0..x.pos.len() {
                assert!((x.pos[i] - o.site_pos[got[i]]).norm() - o.distance[i] < 1e-9);
            }
        }
    }

    #[test]
    fn adatoms_and_substitutions_are_found() {
        let mut rng = Rng(29);
        let r = fcc_cluster(5.7, &mut rng); // 55 atoms
        let (mut x, truth) = moved(&r, &[], &mut rng, 0.03);
        x.species[5] = 3; // Li on a metal site
        // An adatom 3 Å outside the outermost atom.
        let far = (0..x.pos.len()).max_by(|&i, &j| x.pos[i].norm_squared().total_cmp(&x.pos[j].norm_squared())).unwrap();
        let c = x.pos.iter().sum::<Vector3<f64>>() / x.pos.len() as f64;
        x.pos.push(x.pos[far] + (x.pos[far] - c).normalize() * 3.0);
        x.species.push(29);
        let o = cluster_occupation(&x, &r, &P).expect("a defective copy");
        assert_eq!(o.site_of[..truth.len()].iter().map(|e| e.unwrap()).collect::<Vec<_>>(), truth);
        assert_eq!(o.site_of[truth.len()], None, "the adatom");
        let wrong: Vec<usize> = (0..truth.len()).filter(|&i| !r.kinds.allows(truth[i], x.species[i])).collect();
        assert_eq!(wrong, vec![5]);
    }

    #[test]
    fn mirror_images_need_allow_reflection() {
        // A chiral, irregular cluster.
        let mut rng = Rng(31);
        let pos: Vec<Vector3<f64>> = (0..12).map(|_| rng.vec() * 8.0).collect();
        let species: Vec<i32> = (0..12).map(|i| [6, 7, 8][i % 3]).collect();
        let r = ClusterReference { pos: pos.clone(), kinds: SiteKinds::ordered(&species) };
        let x = Molecule { pos: pos.iter().map(|p| -p).collect(), species };
        let mirror = ClusterParams { allow_reflection: true, ..P };
        let o = cluster_occupation(&x, &r, &mirror).expect("the mirror image");
        assert_eq!(o.site_of, (0..12).map(Some).collect::<Vec<_>>());
        assert!(cluster_occupation(&x, &r, &P).is_none_or(|o| o.site_of.iter().any(Option::is_none)));
    }

    #[test]
    fn small_structures_and_partial_occupancy() {
        let r = ClusterReference { pos: vec![Vector3::zeros(), Vector3::new(2.0, 0.0, 0.0)], kinds: SiteKinds { allowed: vec![vec![1], vec![1, 3]], vacancy_ok: vec![false, true] } };
        let one = Molecule { pos: vec![Vector3::new(5.0, 5.0, 5.0)], species: vec![1] };
        let o = cluster_occupation(&one, &r, &P).unwrap();
        assert!(o.site_of[0].is_some() && o.distance[0] < 1e-12);
        let two = Molecule { pos: vec![Vector3::new(0.0, 2.0, 0.0), Vector3::zeros()], species: vec![3, 1] };
        let o = cluster_occupation(&two, &r, &P).unwrap();
        assert_eq!(o.site_of, vec![Some(1), Some(0)], "Li only allowed on site 1");
        assert!(cluster_occupation(&Molecule { pos: vec![], species: vec![] }, &r, &P).is_none());
    }
}
