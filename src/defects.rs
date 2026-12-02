//! Which sites of a reference crystal a structure occupies: vacancies, substitutions and
//! interstitials relative to an ideal parent, or the decoration of a partially occupied
//! reference.
//!
//! The structure's cell must be a supercell of the reference cell (k = volume ratio).
//! Sites are matched by position: the lattice search of the matcher (supercells of the
//! reference with k times its volume), then translations that put one atom of the
//! structure on an ideal site. Elements only decide between assignments that place
//! equally many atoms (see `occupancy::Score`).

use crate::lattice::{candidate_supercells, MatchParams};
use crate::matcher::{cell_translations, min_image, rounding_is_exact};
use crate::occupancy::{accepted, assign, score, Best, Bound, Fit, Near, Occupation, Score, SiteKinds};
use crate::structure::{assemble, prepare_cell, PrepOptions, Prepared, Reduced};
use crate::symmetry::symmetry;
use crate::xtal::{integer_inverse, wrap, Xtal};
use nalgebra::{Matrix3, Vector3};

/// A reference crystal: its cell, and what each site allows (`cell.species` is unused).
#[derive(Clone, Debug)]
pub struct Reference {
    pub cell: Xtal,
    pub kinds: SiteKinds,
}

/// The reference's ideal sites in a structure, and which atom sits on each.
#[derive(Clone, Debug, PartialEq)]
pub struct CrystalOccupation {
    /// Integer matrix C (columns): `reference.lattice * C` spans the structure's cell.
    pub supercell: Matrix3<i32>,
    /// Ideal sites in the structure's fractional coordinates, ordered by reference site.
    pub occupation: Occupation,
}

/// Translation refinements after the first assignment: the assignment settles within a
/// pass or two once the translation is centred on the atoms that sit on sites.
const MAX_REFINE: usize = 4;

/// Atoms tried as the anchor that is put on an ideal site: the search finds the optimum
/// if one of them is on a site in it, which fails only if all of them are interstitials.
const MAX_ANCHORS: usize = 4;

/// Assignment of `x`'s atoms to the ideal sites of `r` (cells as given, no primitive
/// reduction). None if no supercell of the reference fits `x`'s lattice within the
/// tolerances, or fewer than half of the atoms sit on sites.
pub fn occupation(x: &Xtal, r: &Reference, opt: &PrepOptions, p: &MatchParams) -> Option<CrystalOccupation> {
    occupation_over(x, r, (opt, p), true)
}

/// `occupation`, searching one lattice per symmetry class (`distinct`) or all of them.
fn occupation_over(x: &Xtal, r: &Reference, (opt, p): (&PrepOptions, &MatchParams), distinct: bool) -> Option<CrystalOccupation> {
    let framework = PrepOptions { primitive: false, scale: false, ignore_species: true, ..*opt };
    let (rs, rr) = (prepare_cell(x, &framework), prepare_cell(&r.cell, &framework));
    if rs.prepared.frac.is_empty() || rr.prepared.frac.is_empty() {
        return None;
    }
    let vs = rs.prepared.lattice.determinant().abs();
    let ratio = vs / rr.prepared.lattice.determinant().abs();
    if ratio.round() < 1.0 {
        return None;
    }
    let k = ratio.round() as usize;
    // Scaling: the reference supercell gets the structure's volume.
    let reference = if opt.scale { rescaled(&rr.prepared, (ratio / k as f64).cbrt()) } else { rr.prepared.clone() };
    let mut lattices = candidate_supercells(&rs.prepared, &reference, p, k);
    if distinct {
        lattices = distinct_placements(lattices, r, &framework, &rr);
    }
    let search = Search::new(x, r, (&rs, &rr), p, k);
    let frames: Vec<Frame> = lattices.iter().filter_map(|m| search.frame(m)).collect();
    let (l, best) = search.best(&frames)?;
    accepted(&best.score, x.natoms()).then(|| search.report(&frames[l], &best))?
}

/// One lattice per class of `lattices` that differ by a symmetry operation S of the
/// reference (site kinds included): the ideal sites of S·M are those of M, translated, and
/// every lattice is searched with the anchor on every reference site, so S·M adds nothing.
fn distinct_placements(lattices: Vec<Matrix3<i32>>, r: &Reference, framework: &PrepOptions, rr: &Reduced) -> Vec<Matrix3<i32>> {
    let mut kinds: Vec<(&Vec<i32>, bool)> = r.kinds.allowed.iter().zip(r.kinds.vacancy_ok.iter().copied()).collect();
    kinds.sort_unstable();
    kinds.dedup();
    let class = |j: usize| kinds.binary_search(&(&r.kinds.allowed[j], r.kinds.vacancy_ok[j])).unwrap_or(0) as i32;
    let labelled = Xtal { species: (0..r.cell.natoms()).map(class).collect(), ..r.cell.clone() };
    let rk = prepare_cell(&labelled, &PrepOptions { ignore_species: false, ..*framework });
    if rk.basis != rr.basis {
        return lattices;
    }
    let ops = &symmetry(&rk.prepared).ops;
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for m in lattices {
        if seen.insert(m) {
            seen.extend(ops.iter().map(|s| s * m));
            out.push(m);
        }
    }
    out
}

/// `p` with its lattice multiplied by `f`.
fn rescaled(p: &Prepared, f: f64) -> Prepared {
    assemble(p.lattice * f, p.frac.clone(), p.species.clone(), p.length_scale)
}

/// One candidate lattice: the reference supercell `m` and its ideal sites in the
/// structure's (prepared) fractional coordinates, binned for neighbour queries.
struct Frame {
    m: Matrix3<i32>,
    /// Number of images of each reference site: the volume ratio of `m`.
    k: usize,
    ideal: Vec<Vector3<f64>>,
    grid: SiteGrid,
}

/// Sites binned by fractional coordinates (periodically), with bins at least the screen
/// radius wide, so that every site within that radius of a point is in the bins around
/// the point's bin.
struct SiteGrid {
    dims: [usize; 3],
    bins: Vec<Vec<usize>>,
}

impl SiteGrid {
    /// Bins at least `r` wide (Cartesian, perpendicular to the faces) in `lattice`.
    fn new(sites: &[Vector3<f64>], lattice: &Matrix3<f64>, r: f64) -> Option<Self> {
        let inv = lattice.try_inverse()?;
        // Fractional extent of a sphere of radius r along axis i: r * |row i of inv|.
        let dims: [usize; 3] = std::array::from_fn(|i| ((1.0 / (r * inv.row(i).norm())).floor() as usize).max(1));
        let mut grid = SiteGrid { dims, bins: vec![Vec::new(); dims.iter().product()] };
        for (e, y) in sites.iter().enumerate() {
            let b = grid.bin(y);
            grid.bins[b].push(e);
        }
        Some(grid)
    }

    fn cell(&self, f: &Vector3<f64>) -> [usize; 3] {
        std::array::from_fn(|i| ((wrap(f[i]) * self.dims[i] as f64) as usize).min(self.dims[i] - 1))
    }

    fn bin(&self, f: &Vector3<f64>) -> usize {
        let c = self.cell(f);
        (c[0] * self.dims[1] + c[1]) * self.dims[2] + c[2]
    }

    /// Calls `visit` for every site in the bins around fractional point `q` (each once).
    fn around(&self, q: &Vector3<f64>, mut visit: impl FnMut(usize)) {
        let c = self.cell(q);
        let axis = |i: usize| -> Vec<usize> {
            let d = self.dims[i];
            if d < 3 { (0..d).collect() } else { vec![(c[i] + d - 1) % d, c[i], (c[i] + 1) % d] }
        };
        let (a0, a1, a2) = (axis(0), axis(1), axis(2));
        for (&i, &j) in a0.iter().flat_map(|i| a1.iter().map(move |j| (i, j))) {
            for &k in &a2 {
                self.bins[(i * self.dims[1] + j) * self.dims[2] + k].iter().for_each(|&e| visit(e));
            }
        }
    }
}

/// One way of placing the ideal sites: the translation and the resulting assignment.
struct Placement {
    t: Vector3<f64>,
    site_of: Vec<Option<usize>>,
    score: Score,
}

/// The structure and reference (both Niggli-reduced, in their prepared order) and the
/// tolerances; distances are measured with the structure's own metric, in Å.
struct Search<'a> {
    x: &'a Xtal,
    r: &'a Reference,
    cells: (&'a Reduced, &'a Reduced),
    k: usize,
    tol2: f64,
    screen2: f64,
    exact: bool,
}

impl<'a> Search<'a> {
    fn new(x: &'a Xtal, r: &'a Reference, cells: (&'a Reduced, &'a Reduced), p: &MatchParams, k: usize) -> Self {
        let s = &cells.0.prepared;
        // Site tolerance in units of the ideal site spacing (V/N)^(1/3) of the reference.
        let n_ideal = (k * cells.1.prepared.frac.len()) as f64;
        let tol = p.stol * (s.lattice.determinant().abs() / n_ideal).cbrt();
        let screen2 = 4.0 * tol * tol;
        Search { x, r, cells, k, tol2: tol * tol, screen2, exact: rounding_is_exact(&s.lattice, screen2) }
    }

    fn atoms(&self) -> &[Vector3<f64>] {
        &self.cells.0.prepared.frac
    }

    /// The frame of reference supercell `m`: the k images of reference site j are ideal
    /// sites j*k .. j*k + k.
    fn frame(&self, m: &Matrix3<i32>) -> Option<Frame> {
        let minv = m.map(f64::from).try_inverse()?;
        let cosets = cell_translations(m, &minv);
        if cosets.len() != self.k {
            return None;
        }
        let refs = &self.cells.1.prepared.frac;
        let ideal: Vec<Vector3<f64>> = refs.iter().flat_map(|f| cosets.iter().map(move |c| minv * (f + c))).collect();
        let grid = SiteGrid::new(&ideal, &self.cells.0.prepared.lattice, self.screen2.sqrt())?;
        Some(Frame { m: *m, k: cosets.len(), ideal, grid })
    }

    /// How atom `i` (prepared order) on ideal site `e` counts.
    fn fit(&self, f: &Frame, i: usize, e: usize) -> Fit {
        self.r.kinds.fit(self.cells.1.order[e / f.k], self.x.species[self.cells.0.order[i]])
    }

    /// Minimum-image squared distance and fractional displacement of `y - x`.
    fn image(&self, y: &Vector3<f64>, x: &Vector3<f64>) -> (f64, Vector3<f64>) {
        min_image(&(y - x), &self.cells.0.prepared.lattice, self.screen2, self.exact)
    }

    /// Ideal sites within squared radius `r2` of atom `i` under translation `t`, with
    /// squared distances.
    fn sites_near(&self, f: &Frame, t: &Vector3<f64>, i: usize, r2: f64, mut visit: impl FnMut(usize, f64)) {
        let x = &self.atoms()[i];
        f.grid.around(&(x - t), |e| {
            let d2 = self.image(&(f.ideal[e] + t), x).0;
            if d2 <= r2 {
                visit(e, d2);
            }
        });
    }

    /// Screen counts of translation `t` (see `Bound`); None once more than `limit` atoms
    /// are off-site.
    fn bound(&self, f: &Frame, t: &Vector3<f64>, limit: usize) -> Option<Bound> {
        Bound::count(self.atoms().len(), limit, |i| {
            let (mut any, mut allowed) = (false, false);
            self.sites_near(f, t, i, self.screen2, |e, _| {
                any = true;
                allowed |= !self.fit(f, i, e).substitution;
            });
            (any, allowed)
        })
    }

    /// The best placement over all lattices (index into `frames`) and anchors.
    fn best(&self, frames: &[Frame]) -> Option<(usize, Placement)> {
        let n = self.atoms().len();
        let score = |p: &(usize, Placement)| p.1.score;
        let mut best = Best { placement: None };
        for anchor in (0..MAX_ANCHORS).map(|a| a * n / MAX_ANCHORS).filter(|&a| a < n) {
            let bound = |&(l, t): &(usize, Vector3<f64>), limit| self.bound(&frames[l], &t, limit);
            best.search_split(n, self.seeds(frames, anchor), bound, |&(l, t)| (l, self.evaluate(&frames[l], t)), score);
            if best.done(score) {
                break;
            }
        }
        best.placement
    }

    /// Translations putting atom `anchor` on an ideal site (one image per reference site:
    /// the others differ by lattice vectors of the reference), as (frame, translation),
    /// with 1 if the site does not allow the anchor's element.
    fn seeds(&self, frames: &[Frame], anchor: usize) -> Vec<(usize, (usize, Vector3<f64>))> {
        let x = self.atoms()[anchor];
        let mut out = Vec::new();
        for (l, f) in frames.iter().enumerate() {
            for e in (0..f.ideal.len()).step_by(f.k) {
                out.push((usize::from(self.fit(f, anchor, e).substitution), (l, x - f.ideal[e])));
            }
        }
        out
    }

    /// Candidate sites of every atom within squared radius `r2` under translation `t`.
    fn near(&self, f: &Frame, t: &Vector3<f64>, r2: f64) -> Near {
        let near_one = |i: usize| {
            let mut c = Vec::new();
            self.sites_near(f, t, i, r2, |e, d2| c.push((e, d2)));
            c
        };
        (0..self.atoms().len()).map(near_one).collect()
    }

    /// Assign at the screen radius, then centre the translation on the atoms on sites and
    /// reassign within the tolerance until the assignment is stable.
    fn evaluate(&self, f: &Frame, t0: Vector3<f64>) -> Placement {
        let fit = |i: usize, e: usize| self.fit(f, i, e);
        let (mut t, mut r2) = (t0, self.screen2);
        let mut last: Option<Vec<Option<usize>>> = None;
        for _ in 0..MAX_REFINE {
            let site_of = assign(&self.near(f, &t, r2), r2, &fit);
            if r2 == self.tol2 && last.as_ref() == Some(&site_of) {
                break;
            }
            let disp: Vec<Vector3<f64>> = site_of
                .iter()
                .zip(self.atoms())
                .filter_map(|(s, x)| s.map(|e| self.image(&(f.ideal[e] + t), x).1))
                .collect();
            if !disp.is_empty() {
                t -= disp.iter().sum::<Vector3<f64>>() / disp.len() as f64;
            }
            (last, r2) = (Some(site_of), self.tol2);
        }
        let near = self.near(f, &t, self.tol2);
        let site_of = assign(&near, self.tol2, &fit);
        Placement { t, score: score(&near, &site_of, &fit, self.r.kinds.sites(f.k)), site_of }
    }

    /// The placement in the input's terms: input atom and reference site indices, ideal
    /// sites in the input cell's fractional coordinates, ordered by reference site.
    fn report(&self, Frame { m, k, ideal, .. }: &Frame, pl: &Placement) -> Option<CrystalOccupation> {
        let (rs, rr) = self.cells;
        let basis = rs.basis.map(f64::from);
        let site_ref: Vec<usize> = (0..ideal.len()).map(|e| rr.order[e / k]).collect();
        let pos: Vec<Vector3<f64>> = ideal.iter().map(|y| (basis * (y + pl.t)).map(wrap)).collect();
        let mut order: Vec<usize> = (0..ideal.len()).collect();
        order.sort_by(|&a, &b| site_ref[a].cmp(&site_ref[b]).then(lex(&pos[a], &pos[b])));
        let mut rank = vec![0; order.len()];
        for (new, &old) in order.iter().enumerate() {
            rank[old] = new;
        }
        let n = self.atoms().len();
        let (mut site_of, mut distance) = (vec![None; n], vec![f64::NAN; n]);
        for (i, s) in pl.site_of.iter().enumerate() {
            if let Some(e) = *s {
                site_of[rs.order[i]] = Some(rank[e]);
                distance[rs.order[i]] = self.image(&(ideal[e] + pl.t), &self.atoms()[i]).0.sqrt();
            }
        }
        let occupation = Occupation {
            site_ref: order.iter().map(|&e| site_ref[e]).collect(),
            site_pos: order.iter().map(|&e| pos[e]).collect(),
            site_of,
            distance,
        };
        Some(CrystalOccupation { supercell: rr.basis * m * integer_inverse(&rs.basis)?, occupation })
    }
}

fn lex(a: &Vector3<f64>, b: &Vector3<f64>) -> std::cmp::Ordering {
    a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)).then(a.z.total_cmp(&b.z))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    const OPT: PrepOptions = PrepOptions::DEFAULT;
    const P: MatchParams = MatchParams::DEFAULT;

    fn ordered(x: &Xtal) -> Reference {
        Reference { cell: x.clone(), kinds: SiteKinds::ordered(&x.species) }
    }

    /// A noisy 2x1x2 supercell of a random crystal, in a different basis.
    fn defect_cell(rng: &mut Rng, x: &Xtal, noise: f64) -> Xtal {
        let m = Matrix3::new(2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0);
        disguise(&supercell(x, &m, noise, rng), &unimodular(1), rng, 0.0)
    }

    /// Cartesian distance (Å) between fractional positions of cell `x`.
    fn dist(x: &Xtal, a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
        (x.lattice * (a - b).map(|e| e - e.round())).norm()
    }

    fn remove(x: &Xtal, gone: &[usize]) -> Xtal {
        let keep: Vec<usize> = (0..x.natoms()).filter(|i| !gone.contains(i)).collect();
        Xtal { lattice: x.lattice, frac: keep.iter().map(|&i| x.frac[i]).collect(), species: keep.iter().map(|&i| x.species[i]).collect() }
    }

    #[test]
    fn grid_finds_every_site_within_the_radius() {
        let mut rng = Rng(19);
        for trial in 0..20 {
            let x = disguise(&random_xtal(&mut rng, 6), &unimodular(trial), &mut rng, 0.0);
            let sites: Vec<Vector3<f64>> = (0..40).map(|_| Vector3::new(rng.f(), rng.f(), rng.f()) * 3.0 - Vector3::repeat(1.0)).collect();
            let r = 0.5 + 2.0 * rng.f();
            let grid = SiteGrid::new(&sites, &x.lattice, r).unwrap();
            for _ in 0..20 {
                let q = Vector3::new(rng.f(), rng.f(), rng.f()) * 4.0 - Vector3::repeat(2.0);
                let mut seen = Vec::new();
                grid.around(&q, |e| seen.push(e));
                let n = seen.len();
                seen.sort_unstable();
                seen.dedup();
                assert_eq!(seen.len(), n, "a site visited twice");
                let within = |e: &usize| min_image(&(sites[*e] - q), &x.lattice, 0.0, false).0 <= r * r;
                assert!((0..sites.len()).filter(within).all(|e| seen.contains(&e)), "trial {trial}: a site missed");
            }
        }
    }

    #[test]
    fn symmetry_pruning_gives_the_same_scores() {
        let mut rng = Rng(43);
        let sym = Xtal::from_rows([[0.0, 2.82, 2.82], [2.82, 0.0, 2.82], [2.82, 2.82, 0.0]], vec![[0.0; 3], [0.5; 3]], vec![11, 17]);
        for trial in 0..12 {
            let x = if trial % 2 == 0 { sym.clone() } else { random_xtal(&mut rng, 3) };
            let full = defect_cell(&mut rng, &x, 0.04);
            let mut s = remove(&full, &[trial % full.natoms()]);
            s.species[0] = 19;
            s.frac.push(Vector3::new(rng.f(), rng.f(), rng.f()));
            s.species.push(3);
            let (a, b) = (occupation_over(&s, &ordered(&x), (&OPT, &P), true), occupation_over(&s, &ordered(&x), (&OPT, &P), false));
            let counts = |o: &Option<CrystalOccupation>| {
                o.as_ref().map(|o| {
                    let d = &o.occupation.distance;
                    let sum2: f64 = d.iter().filter(|v| !v.is_nan()).map(|v| v * v).sum();
                    (o.occupation.site_of.iter().filter(|e| e.is_none()).count(), (sum2 * 1e6).round())
                })
            };
            assert_eq!(counts(&a), counts(&b), "trial {trial}");
        }
    }

    #[test]
    fn perfect_supercell_fills_every_site_once() {
        let mut rng = Rng(3);
        for trial in 0..8 {
            let x = random_xtal(&mut rng, 3 + trial % 4);
            let s = defect_cell(&mut rng, &x, 0.05);
            let o = occupation(&s, &ordered(&x), &OPT, &P).expect("a supercell").occupation;
            assert_eq!(o.site_ref.len(), 4 * x.natoms());
            let mut used: Vec<usize> = o.site_of.iter().map(|e| e.expect("on a site")).collect();
            used.sort_unstable();
            assert_eq!(used, (0..o.site_ref.len()).collect::<Vec<_>>(), "trial {trial}");
            for (i, e) in o.site_of.iter().enumerate() {
                let e = e.unwrap();
                assert_eq!(s.species[i], x.species[o.site_ref[e]]);
                assert!((dist(&s, &s.frac[i], &o.site_pos[e]) - o.distance[i]).abs() < 1e-9);
                assert!(o.distance[i] < 0.2, "trial {trial}: {}", o.distance[i]);
            }
        }
    }

    #[test]
    fn vacancies_leave_the_removed_sites_empty() {
        let mut rng = Rng(7);
        for trial in 0..8 {
            let x = random_xtal(&mut rng, 3 + trial % 4);
            let full = defect_cell(&mut rng, &x, 0.03);
            let gone = [trial % full.natoms(), (trial + 5) % full.natoms()];
            let s = remove(&full, &gone);
            let o = occupation(&s, &ordered(&x), &OPT, &P).expect("a defective supercell").occupation;
            assert!(o.site_of.iter().all(Option::is_some), "trial {trial}");
            let empty: Vec<usize> = (0..o.site_ref.len()).filter(|e| !o.site_of.contains(&Some(*e))).collect();
            assert_eq!(empty.len(), 2);
            // Each removed atom was close to one of the empty sites.
            for &g in &gone {
                assert!(empty.iter().any(|&e| dist(&full, &full.frac[g], &o.site_pos[e]) < 0.2), "trial {trial}");
            }
        }
    }

    #[test]
    fn interstitials_and_substitutions_are_found() {
        let mut rng = Rng(11);
        let prim = Xtal::from_rows([[0.0, 2.82, 2.82], [2.82, 0.0, 2.82], [2.82, 2.82, 0.0]], vec![[0.0; 3], [0.5; 3]], vec![11, 17]);
        // Conventional rock salt with K on a Na site and Li on a tetrahedral interstice.
        let mut x = rocksalt();
        x.species[0] = 19;
        x.frac.push(Vector3::new(0.25, 0.25, 0.25));
        x.species.push(3);
        let s = disguise(&x, &unimodular(2), &mut rng, 0.02);
        let o = occupation(&s, &ordered(&prim), &OPT, &P).expect("rock salt").occupation;
        assert_eq!(o.site_ref.len(), 8);
        let off: Vec<usize> = (0..s.natoms()).filter(|&i| o.site_of[i].is_none()).collect();
        assert_eq!(off.iter().map(|&i| s.species[i]).collect::<Vec<_>>(), vec![3], "Li is the interstitial");
        assert!(o.distance[off[0]].is_nan());
        let wrong = |i: usize| o.site_of[i].is_some_and(|e| s.species[i] != prim.species[o.site_ref[e]]);
        let substituted: Vec<i32> = (0..s.natoms()).filter(|&i| wrong(i)).map(|i| s.species[i]).collect();
        assert_eq!(substituted, vec![19], "only K is on a site of another element");
    }

    #[test]
    fn partial_occupancy_reference_accepts_its_decorations() {
        // Reference: one site shared by Na and K, half empty; the anion site is full.
        let mut rng = Rng(13);
        let prim = Xtal::from_rows([[0.0, 2.82, 2.82], [2.82, 0.0, 2.82], [2.82, 2.82, 0.0]], vec![[0.0; 3], [0.5; 3]], vec![0, 17]);
        let r = Reference { cell: prim, kinds: SiteKinds { allowed: vec![vec![11, 19], vec![17]], vacancy_ok: vec![true, false] } };
        let mut x = rocksalt();
        x.species[2] = 19;
        let x = remove(&x, &[4]); // a cation
        let s = disguise(&x, &unimodular(1), &mut rng, 0.02);
        let o = occupation(&s, &r, &OPT, &P).expect("a decoration").occupation;
        assert!(o.site_of.iter().all(Option::is_some));
        assert!((0..s.natoms()).all(|i| r.kinds.allows(o.site_ref[o.site_of[i].unwrap()], s.species[i])));
        let empty: Vec<usize> = (0..8).filter(|e| !o.site_of.contains(&Some(*e))).collect();
        assert_eq!(empty.len(), 1);
        assert!(r.kinds.vacancy_ok[o.site_ref[empty[0]]], "the empty site may be empty");
    }

    #[test]
    fn unrelated_lattice_or_mostly_off_site_atoms_give_none() {
        let mut rng = Rng(17);
        let x = random_xtal(&mut rng, 4);
        // A long thin cell: no supercell of the reference has its shape.
        let long = Xtal { lattice: Matrix3::from_diagonal(&Vector3::new(2.5, 2.5, 20.0)), ..random_xtal(&mut rng, 8) };
        assert!(occupation(&long, &ordered(&x), &OPT, &P).is_none());
        // Four atoms for one ideal site: at most one of them is on a site.
        let r = Reference { cell: Xtal { frac: vec![Vector3::zeros()], species: vec![3], ..x.clone() }, kinds: SiteKinds::ordered(&[3]) };
        assert!(occupation(&x, &r, &OPT, &P).is_none());
        // A structure smaller than the reference cell.
        let half = Xtal { lattice: x.lattice * 0.5, ..x.clone() };
        assert!(occupation(&half, &ordered(&x), &PrepOptions { scale: false, ..OPT }, &P).is_none());
    }
}
