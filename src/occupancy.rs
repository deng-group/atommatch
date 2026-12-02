//! Assignment of a structure's atoms to the ideal sites of a reference when the two need
//! not correspond one to one: sites may stay empty (vacancies), atoms may sit on no site
//! (interstitials) or on a site that does not allow their element (substitutions).
//! Shared by crystals (`defects`) and clusters (`cluster`), which find the alignment.

use crate::lap;

/// What each site of a reference allows.
#[derive(Clone, Debug, PartialEq)]
pub struct SiteKinds {
    /// Elements (atomic numbers) allowed on each site.
    pub allowed: Vec<Vec<i32>>,
    /// Whether each site may be empty (occupancies summing to less than one).
    pub vacancy_ok: Vec<bool>,
}

impl SiteKinds {
    /// An ordered reference: one element per site, no vacancies.
    pub fn ordered(species: &[i32]) -> Self {
        Self { allowed: species.iter().map(|&z| vec![z]).collect(), vacancy_ok: vec![false; species.len()] }
    }

    pub fn allows(&self, site: usize, z: i32) -> bool {
        self.allowed[site].contains(&z)
    }
}

/// How an atom on a site counts in the `Score`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit {
    /// The site does not allow the atom's element.
    pub substitution: bool,
    /// The site may be empty: filling it rather than a site that must be filled leaves a
    /// vacancy elsewhere.
    pub optional_site: bool,
}

impl SiteKinds {
    /// How an atom of element `z` on `site` counts.
    pub fn fit(&self, site: usize, z: i32) -> Fit {
        Fit { substitution: !self.allows(site, z), optional_site: self.vacancy_ok[site] }
    }

    /// Site counts of `copies` images of every site.
    pub fn sites(&self, copies: usize) -> Sites {
        let must = self.vacancy_ok.iter().filter(|&&ok| !ok).count();
        Sites { must: copies * must, total: copies * self.vacancy_ok.len() }
    }
}

/// Quality of a placement, compared lexicographically: fewest atoms on no site, then
/// fewest substitutions, then fewest empty sites that must be filled (vacancies), then
/// fewest empty sites, then smallest sum of squared distances. For a given set of ideal
/// sites, fewer vacancies means fewer atoms on sites that may be empty, which `assign`
/// minimises; the empty-site counts also compare placements with different site sets.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Score {
    pub unmatched: usize,
    pub substituted: usize,
    pub vacancies: usize,
    pub empty: usize,
    pub sum_d2: f64,
}

/// Numbers of ideal sites: those that must be filled, and all of them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sites {
    pub must: usize,
    pub total: usize,
}

/// Per atom, its candidate sites (within the matching radius) with squared distances.
pub type Near = Vec<Vec<(usize, f64)>>;

/// The best assignment (in the sense of `Score`) of atoms to candidate sites, at most one
/// atom per site: `site_of[i]` is atom i's site, or None. `r2` bounds every distance in
/// `near`; `fit(i, j)` says how atom i on site j counts.
pub fn assign(near: &Near, r2: f64, fit: &impl Fn(usize, usize) -> Fit) -> Vec<Option<usize>> {
    let w = Weights::new(near.len());
    let cost = |i: usize, j: usize, d2: f64| {
        let f = fit(i, j);
        d2 / r2 + if f.substitution { w.substitution } else { 0.0 } + if f.optional_site { w.optional } else { 0.0 }
    };
    // Every atom on its cheapest site, all sites distinct: no assignment does better.
    let greedy: Vec<Option<usize>> = near
        .iter()
        .enumerate()
        .map(|(i, c)| c.iter().min_by(|x, y| cost(i, x.0, x.1).total_cmp(&cost(i, y.0, y.1))).map(|x| x.0))
        .collect();
    let mut taken = std::collections::HashSet::new();
    if greedy.iter().flatten().all(|&j| taken.insert(j)) {
        return greedy;
    }
    let mut site_of = greedy;
    for atoms in components(near) {
        assign_component(near, &atoms, &cost, &mut site_of);
    }
    site_of
}

/// Costs that make the sum over `n` atoms order assignments as `Score` does: each term
/// exceeds the largest possible total of all lower-priority terms (distance terms are
/// below 1 per atom).
struct Weights {
    optional: f64,
    substitution: f64,
    unmatched: f64,
}

impl Weights {
    fn new(n: usize) -> Self {
        let n1 = (n + 1) as f64;
        let optional = n1;
        let substitution = n1 * (optional + 1.0);
        Weights { optional, substitution, unmatched: n1 * (substitution + optional + 1.0) }
    }
}

/// Groups of atoms that compete for sites (connected through shared candidate sites).
/// Atoms without candidates are left out.
fn components(near: &Near) -> Vec<Vec<usize>> {
    let n = near.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut first_on_site = std::collections::HashMap::new();
    for (i, c) in near.iter().enumerate() {
        for &(j, _) in c {
            let other = *first_on_site.entry(j).or_insert(i);
            let (ri, ro) = (root(&mut parent, i), root(&mut parent, other));
            parent[ri] = ro;
        }
    }
    let mut groups: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for i in (0..n).filter(|&i| !near[i].is_empty()) {
        groups.entry(root(&mut parent, i)).or_default().push(i);
    }
    groups.into_values().collect()
}

/// Optimal assignment of one component by a square assignment problem: rows are its atoms
/// and one "empty" row per site, columns its sites and one "no site" column per atom.
fn assign_component(near: &Near, atoms: &[usize], cost: &impl Fn(usize, usize, f64) -> f64, site_of: &mut [Option<usize>]) {
    let mut sites: Vec<usize> = atoms.iter().flat_map(|&i| near[i].iter().map(|x| x.0)).collect();
    sites.sort_unstable();
    sites.dedup();
    let (a, s) = (atoms.len(), sites.len());
    let size = a + s;
    let off = Weights::new(near.len()).unmatched;
    // A pair that is not a candidate costs more than leaving the atom on no site, so the
    // optimum never uses it (a "no site" column is always free for it).
    let mut m = vec![0.0; size * size];
    for (r, &i) in atoms.iter().enumerate() {
        let row = &mut m[r * size..(r + 1) * size];
        row[..s].fill(off + 1.0);
        row[s..].fill(off);
        for &(j, d2) in &near[i] {
            row[sites.binary_search(&j).unwrap()] = cost(i, j, d2);
        }
    }
    let cols = lap::solve(&m, size);
    for (&i, &c) in atoms.iter().zip(&cols) {
        site_of[i] = (c < s).then(|| sites[c]);
    }
}

/// Score of `site_of` (see `assign`) over the ideal sites counted by `sites`.
pub fn score(near: &Near, site_of: &[Option<usize>], fit: &impl Fn(usize, usize) -> Fit, sites: Sites) -> Score {
    let (mut unmatched, mut substituted, mut must_filled, mut sum_d2) = (0, 0, 0, 0.0);
    for (i, s) in site_of.iter().enumerate() {
        match s {
            None => unmatched += 1,
            Some(j) => {
                let f = fit(i, *j);
                substituted += usize::from(f.substitution);
                must_filled += usize::from(!f.optional_site);
                sum_d2 += near[i].iter().find(|x| x.0 == *j).map_or(0.0, |x| x.1);
            }
        }
    }
    let filled = site_of.len() - unmatched;
    Score { unmatched, substituted, vacancies: sites.must - must_filled, empty: sites.total - filled, sum_d2 }
}

/// Fraction of a structure's atoms that must sit on reference sites for the reference to
/// describe it: below one half, most atoms would be "defects" and the alignment is
/// arbitrary.
pub const MIN_ON_SITE: f64 = 0.5;

/// Whether an assignment of `n` atoms with score `s` describes the structure.
pub fn accepted(s: &Score, n: usize) -> bool {
    n > 0 && s.unmatched <= max_unmatched(n)
}

/// Most atoms of `n` that may be off-site in an accepted assignment.
pub fn max_unmatched(n: usize) -> usize {
    ((1.0 - MIN_ON_SITE) * n as f64).floor() as usize
}

/// What the screen says about a seed (an alignment that puts an anchor atom exactly on a
/// site): `off` atoms have no site within the screen radius (or are more than there are
/// sites), `bad` have no site allowing their element within it; `vacancies` and `empty`
/// are the fewest empty sites (that must be filled, and in all) with `off` atoms off-site.
///
/// For the seed whose anchor sits on its site in an optimal placement, every atom on a site
/// there is within the screen radius (its own tolerance plus the anchor's), so the optimum
/// has at least `off` atoms off-site and at least `bad` off-site or substituted. With
/// exactly `off` off-site, `n - off` atoms are on sites, which leaves at least `vacancies`
/// and exactly `empty` sites empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Bound {
    pub off: usize,
    pub bad: usize,
    pub vacancies: usize,
    pub empty: usize,
}

impl Bound {
    /// Screen counts over `n` atoms and the ideal sites counted by `sites`, where `atom(i)`
    /// says whether atom i has a site, and a site allowing its element, within the screen
    /// radius. None once more than `limit` atoms are off-site.
    pub fn count(n: usize, limit: usize, sites: Sites, mut atom: impl FnMut(usize) -> (bool, bool)) -> Option<Self> {
        let floor = Self::floor(n, sites).off;
        let (mut off, mut bad) = (0, 0);
        for i in 0..n {
            let (any, allowed) = atom(i);
            off += usize::from(!any);
            bad += usize::from(!allowed);
            if off.max(floor) > limit {
                return None;
            }
        }
        Some(Self::with_sites(n, off, bad, sites))
    }

    /// The counts every seed has with `n` atoms and the ideal sites counted by `sites`,
    /// whatever the screen says.
    pub fn floor(n: usize, sites: Sites) -> Self {
        Self::with_sites(n, 0, 0, sites)
    }

    fn with_sites(n: usize, off: usize, bad: usize, sites: Sites) -> Self {
        let off = off.max(n.saturating_sub(sites.total));
        let on = n - off;
        Bound { off, bad: bad.max(off), vacancies: sites.must.saturating_sub(on), empty: sites.total - on }
    }

    /// Whether a placement from this seed may beat (or tie) score `s` on the counts.
    pub fn can_beat(&self, s: &Score) -> bool {
        (self.off, self.bad - self.off, self.vacancies, self.empty) <= (s.unmatched, s.substituted, s.vacancies, s.empty)
    }
}

/// Off-site limit of the first screening round. Most structures have few defects, so
/// screening with a small limit lets wrong seeds fail after a few atoms; the limit grows
/// (by `LIMIT_GROWTH`) only while the best placement has more atoms off-site than it.
const FIRST_LIMIT: usize = 2;
const LIMIT_GROWTH: usize = 4;

/// Search state over anchors: the best placement so far.
pub struct Best<P> {
    pub placement: Option<P>,
}

impl<P> Best<P> {
    /// Largest off-site count a seed may have to be worth evaluating: no more than the
    /// best placement's unmatched atoms, nor than an accepted placement may have.
    fn cap(&self, n: usize, score: &impl Fn(&P) -> Score) -> usize {
        self.placement.as_ref().map_or(max_unmatched(n), |b| score(b).unmatched.min(max_unmatched(n)))
    }

    /// Screen `seeds` (alignments that put an anchor exactly on a site; `bound(seed,
    /// limit)` gives its screen counts, None if more than `limit` atoms are off-site) and
    /// evaluate the promising ones, keeping the best placement of `n` atoms.
    ///
    /// Rounds with growing limits: a seed left out has more atoms off-site than the limit,
    /// and the rounds stop once the limit reaches the best placement's unmatched count,
    /// so no seed left out could have beaten it.
    pub fn search<S>(&mut self, n: usize, seeds: &[S], bound: impl Fn(&S, usize) -> Option<Bound>, evaluate: impl Fn(&S) -> P, score: &impl Fn(&P) -> Score) {
        let mut limit = FIRST_LIMIT.min(self.cap(n, score));
        let mut pending: Vec<&S> = seeds.iter().collect();
        loop {
            let (mut ranked, mut rest) = (Vec::new(), Vec::new());
            for s in pending {
                match bound(s, limit) {
                    Some(b) => ranked.push((b, s)),
                    None => rest.push(s),
                }
            }
            self.update(ranked, &evaluate, score);
            let cap = self.cap(n, score);
            if limit >= cap || rest.is_empty() {
                break;
            }
            (limit, pending) = ((limit * LIMIT_GROWTH).min(cap), rest);
        }
    }

    /// `search` over seeds `(c, seed)` whose `c` anchors sit on sites that do not allow their
    /// element: first those with c = 0, then, unless the best placement has no atom
    /// off-site or substituted, the others. The optimum a seed stands for has its anchors
    /// on the seed's sites, hence at least c substitutions and at least `off + c` atoms
    /// off-site or substituted.
    pub fn search_split<S>(&mut self, n: usize, seeds: Vec<(usize, S)>, bound: impl Fn(&S, usize) -> Option<Bound>, evaluate: impl Fn(&S) -> P, score: impl Fn(&P) -> Score) {
        let (clean, rest): (Vec<_>, Vec<_>) = seeds.into_iter().partition(|s| s.0 == 0);
        self.search(n, &clean, |s, l| bound(&s.1, l), |s| evaluate(&s.1), &score);
        if self.placement.as_ref().is_some_and(|b| score(b).unmatched == 0 && score(b).substituted == 0) {
            return;
        }
        let with_anchors = |s: &(usize, S), l| bound(&s.1, l).map(|b| Bound { bad: b.bad.max(b.off + s.0), ..b });
        self.search(n, &rest, with_anchors, |s| evaluate(&s.1), &score);
    }

    /// Evaluate seeds in order of their bounds until no remaining seed can beat the best
    /// placement (see `Bound`; bounds only grow along the order).
    fn update<S>(&mut self, mut seeds: Vec<(Bound, S)>, evaluate: &impl Fn(S) -> P, score: &impl Fn(&P) -> Score) {
        seeds.sort_by_key(|s| s.0);
        for (bound, seed) in seeds {
            if self.placement.as_ref().is_some_and(|b| !bound.can_beat(&score(b))) {
                break;
            }
            let pl = evaluate(seed);
            if self.placement.as_ref().is_none_or(|b| score(&pl) < score(b)) {
                self.placement = Some(pl);
            }
        }
    }

    /// Whether more anchors are needed. An anchor that is an interstitial in the optimum
    /// may still sit on a site in a worse placement, so only a placement with every atom on
    /// a site (which no other can beat on that count, and whose seeds included the right
    /// one, as the anchor is on a site in it) ends the search early.
    pub fn done(&self, score: impl Fn(&P) -> Score) -> bool {
        self.placement.as_ref().is_some_and(|b| score(b).unmatched == 0)
    }
}

/// Ideal sites of a reference placed in a structure, and which atom sits where.
#[derive(Clone, Debug, PartialEq)]
pub struct Occupation {
    /// For each ideal site, the index of the reference site it is an image of.
    pub site_ref: Vec<usize>,
    /// Position of each ideal site in the structure's frame (fractional coordinates for
    /// crystals, Cartesian Å for clusters).
    pub site_pos: Vec<nalgebra::Vector3<f64>>,
    /// For each atom of the structure, its ideal site (None: an interstitial).
    pub site_of: Vec<Option<usize>>,
    /// For each atom, its distance (Å) from its site; NaN for interstitials.
    pub distance: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Rng;

    /// Enough sites for every random problem below (only differences of counts matter).
    const SITES: Sites = Sites { must: 100, total: 100 };

    /// Random candidate lists: `n` atoms, `m` sites, each atom near a few sites.
    fn random_near(rng: &mut Rng, n: usize, m: usize) -> Near {
        (0..n)
            .map(|_| {
                let mut c = Vec::new();
                for j in 0..m {
                    if rng.f() < 0.3 {
                        c.push((j, rng.f()));
                    }
                }
                c
            })
            .collect()
    }

    /// Best score over every assignment (small cases only).
    fn brute(near: &Near, wrong: &impl Fn(usize, usize) -> Fit) -> Score {
        fn rec(near: &Near, wrong: &dyn Fn(usize, usize) -> Fit, i: usize, used: &mut Vec<usize>, cur: &mut Vec<Option<usize>>, best: &mut Option<Score>) {
            if i == near.len() {
                let s = score(near, cur, &wrong, SITES);
                if best.is_none_or(|b| s < b) {
                    *best = Some(s);
                }
                return;
            }
            cur.push(None);
            rec(near, wrong, i + 1, used, cur, best);
            cur.pop();
            for &(j, _) in &near[i] {
                if !used.contains(&j) {
                    used.push(j);
                    cur.push(Some(j));
                    rec(near, wrong, i + 1, used, cur, best);
                    cur.pop();
                    used.pop();
                }
            }
        }
        let mut best = None;
        rec(near, wrong, 0, &mut Vec::new(), &mut Vec::new(), &mut best);
        best.unwrap()
    }

    #[test]
    fn assignment_is_optimal_on_random_problems() {
        let mut rng = Rng(5);
        for trial in 0..300 {
            let (n, m) = (1 + trial % 6, 1 + (trial / 6) % 6);
            let near = random_near(&mut rng, n, m);
            let wrong = |i: usize, j: usize| Fit { substitution: (i + j + trial).is_multiple_of(3), optional_site: (j * 7 + trial).is_multiple_of(4) };
            let site_of = assign(&near, 1.0, &wrong);
            let mut used: Vec<usize> = site_of.iter().flatten().copied().collect();
            used.sort_unstable();
            assert!(used.windows(2).all(|w| w[0] != w[1]), "a site used twice");
            let (got, want) = (score(&near, &site_of, &wrong, SITES), brute(&near, &wrong));
            assert_eq!((got.unmatched, got.substituted, got.vacancies), (want.unmatched, want.substituted, want.vacancies), "trial {trial}");
            assert!((got.sum_d2 - want.sum_d2).abs() < 1e-9, "trial {trial}");
        }
    }

    #[test]
    fn more_atoms_on_sites_beat_fewer_substitutions() {
        // Atom 0 can only take site 0 (wrongly); atom 1 prefers site 0 but may take site 1.
        let near: Near = vec![vec![(0, 0.9)], vec![(0, 0.0), (1, 0.9)]];
        let wrong = |i: usize, _: usize| Fit { substitution: i == 0, optional_site: false };
        assert_eq!(assign(&near, 1.0, &wrong), vec![Some(0), Some(1)]);
        // One atom, two sites: the one that must be filled wins even if it is further.
        let near: Near = vec![vec![(0, 0.1), (1, 0.9)]];
        let fit = |_: usize, j: usize| Fit { substitution: false, optional_site: j == 0 };
        assert_eq!(assign(&near, 1.0, &fit), vec![Some(1)]);
    }

    #[test]
    fn bounds_admit_exactly_the_scores_they_allow() {
        // A seed with bound b can reach (unmatched u, substituted s) iff u >= off and
        // u + s >= bad; it can beat or tie a best score iff some reachable (u, s) is <= it.
        // With n atoms and the sites below, u atoms off-site leave n - u on sites, so at
        // least must - (n - u) vacancies and exactly total - (n - u) empty sites.
        let (n, sites) = (6, Sites { must: 5, total: 7 });
        let empty = |u: usize| sites.total - (n - u);
        for c in 0..3usize.pow(5) {
            let (off, extra, u, s, v) = (c / 81, c / 27 % 3, c / 9 % 3, c / 3 % 3, c % 3);
            let b = Bound::count(n, n, sites, |i| (i >= off, i >= off + extra)).unwrap();
            let best = Score { unmatched: u, substituted: s, vacancies: v, empty: empty(u), sum_d2: 0.0 };
            let reachable = (0..=n).flat_map(|uu| (0..=n).flat_map(move |ss| (0..=n).map(move |vv| (uu, ss, vv))));
            let beats = reachable
                .filter(|&(uu, ss, vv)| uu >= off && uu + ss >= off + extra && vv >= sites.must.saturating_sub(n - uu))
                .any(|(uu, ss, vv)| (uu, ss, vv, empty(uu)) <= (u, s, v, empty(u)));
            assert_eq!(b.can_beat(&best), beats, "{b:?} vs ({u}, {s}, {v})");
        }
        // More atoms than sites: the surplus is off-site whatever the screen says.
        let b = Bound::count(4, 4, Sites { must: 0, total: 3 }, |_| (true, true)).unwrap();
        assert_eq!((b.off, b.bad, b.empty), (1, 1, 0));
    }

    #[test]
    fn acceptance_needs_half_the_atoms_on_sites() {
        let s = |unmatched| Score { unmatched, substituted: 0, vacancies: 0, empty: 0, sum_d2: 0.0 };
        assert!(accepted(&s(2), 4) && !accepted(&s(3), 4) && !accepted(&s(0), 0));
    }
}
