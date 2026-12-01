//! Batch grouping and database-style querying, generic over the prepared item type.

use rayon::prelude::*;
use std::collections::HashMap;

pub type Key = Vec<(i32, u32)>;

/// Anything with a composition key; only items with equal keys are compared.
///
/// `coord` and `reach` describe a necessary condition for a match, used to skip most
/// pairs without comparing them (see [`Window`]). The defaults disable it.
pub trait Keyed: Sync + Send {
    fn key(&self) -> &Key;
    /// A scalar invariant of the item.
    fn coord(&self) -> f64 {
        0.0
    }
    /// Item-specific extra width of the window above `coord` (see [`Window`]).
    fn reach(&self) -> f64 {
        0.0
    }
}

impl<T: Keyed> Keyed for std::sync::Arc<T> {
    fn key(&self) -> &Key {
        (**self).key()
    }
    fn coord(&self) -> f64 {
        (**self).coord()
    }
    fn reach(&self) -> f64 {
        (**self).reach()
    }
}

impl Keyed for crate::structure::Prepared {
    fn key(&self) -> &Key {
        &self.key
    }
    /// ln of the shortest lattice vector.
    fn coord(&self) -> f64 {
        self.minima[0].ln()
    }
    /// Orthogonality defect ln(l1 l2 l3 / V) >= 0.
    fn reach(&self) -> f64 {
        let v = self.lattice.determinant().abs();
        ((self.minima[0] * self.minima[1] * self.minima[2]) / v).ln().max(0.0)
    }
}

/// Necessary condition for `matches(stored, query)`:
/// `coord(query) - below <= coord(stored) <= coord(query) + above + reach(stored)`.
/// Stored items are kept sorted by `coord`, so only those in this range are compared.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub below: f64,
    pub above: f64,
}

/// Map f64 to u64 preserving order (total order, -0.0 < +0.0).
#[inline]
fn ordered_bits(x: f64) -> u64 {
    let b = x.to_bits();
    if b >> 63 == 1 {
        !b
    } else {
        b | (1 << 63)
    }
}

/// Items of one composition: in insertion (= index) order and, when searched by
/// window, also sorted by `coord`.
#[derive(Default)]
struct Bucket {
    /// Item indices, ascending.
    order: Vec<usize>,
    /// (ordered coord bits, item index); maintained only for windowed search.
    sorted: std::collections::BTreeSet<(u64, usize)>,
    max_reach: f64,
    /// A stored item has a NaN coord or reach (bad input): search without pruning.
    has_nan: bool,
}

impl Bucket {
    fn insert<T: Keyed>(&mut self, item: &T, i: usize, windowed: bool) {
        debug_assert!(self.order.last().map_or(true, |&l| l < i));
        self.order.push(i);
        if windowed {
            let (c, r) = (item.coord(), item.reach());
            self.has_nan |= c.is_nan() || r.is_nan();
            self.sorted.insert((ordered_bits(c), i));
            self.max_reach = self.max_reach.max(r);
        }
    }

    /// Stored items that may match `q`, ascending, plus whether the window must still
    /// be checked. A narrow window gives a short sorted list; a wide one returns every
    /// item (no sorting) and leaves the cheap window test to the parallel search.
    fn candidates<T: Keyed>(&self, items: &[T], q: &T, w: Option<&Window>) -> (std::borrow::Cow<'_, [usize]>, bool) {
        let Some(w) = w else {
            return (std::borrow::Cow::Borrowed(&self.order), false);
        };
        let c = q.coord();
        let (lo, hi) = (c - w.below, c + w.above + self.max_reach);
        if self.has_nan || !(lo <= hi) {
            // NaN coordinates: no pruning
            return (std::borrow::Cow::Borrowed(&self.order), false);
        }
        let limit = self.order.len() / 8;
        let mut out = Vec::new();
        for &(_, r) in self.sorted.range((ordered_bits(lo), 0)..=(ordered_bits(hi), usize::MAX)) {
            if out.len() > limit {
                return (std::borrow::Cow::Borrowed(&self.order), true);
            }
            if items[r].coord() <= c + w.above + items[r].reach() {
                out.push(r);
            }
        }
        out.sort_unstable();
        (std::borrow::Cow::Owned(out), false)
    }
}

/// Necessary condition of `w` for `matches(stored, q)`.
#[inline]
fn in_window<T: Keyed>(stored: &T, q: &T, w: &Window) -> bool {
    let (rc, c) = (stored.coord(), q.coord());
    rc >= c - w.below && rc <= c + w.above + stored.reach()
}

/// First stored item (lowest index) with `matches(stored, q)`.
fn bucket_first<T: Keyed, F: Fn(&T, &T) -> bool + Sync>(
    b: &Bucket,
    items: &[T],
    q: &T,
    w: Option<&Window>,
    matches: &F,
) -> Option<usize> {
    let (cands, check) = b.candidates(items, q, w);
    match (check, w) {
        (true, Some(w)) => first_hit(&cands, |r| in_window(&items[r], q, w) && matches(&items[r], q)),
        _ => first_hit(&cands, |r| matches(&items[r], q)),
    }
}

fn buckets<T: Keyed>(items: &[T]) -> HashMap<Key, Vec<usize>> {
    let mut map: HashMap<Key, Vec<usize>> = HashMap::new();
    for (i, p) in items.iter().enumerate() {
        map.entry(p.key().clone()).or_default().push(i);
    }
    map
}

/// First of `cands` (in order) for which `test` holds; parallel for long lists.
fn first_hit<F: Fn(usize) -> bool + Sync>(cands: &[usize], test: F) -> Option<usize> {
    let k = if cands.len() > 4 {
        cands.par_iter().position_first(|&r| test(r))
    } else {
        cands.iter().position(|&r| test(r))
    };
    k.map(|k| cands[k])
}

/// Greedy grouping: each item joins the first earlier representative it matches
/// (`matches(rep, item)`). Returns, for each item, the index of its group's representative.
/// With a `window`, representatives outside it are skipped without calling `matches`;
/// the result is the same as without it, provided the window is a necessary condition.
pub fn group<T, F>(items: &[T], matches: F, window: Option<Window>) -> Vec<usize>
where
    T: Keyed,
    F: Fn(&T, &T) -> bool + Sync,
{
    let bucket_list: Vec<Vec<usize>> = buckets(items).into_values().collect();
    let results: Vec<Vec<(usize, usize)>> = bucket_list
        .par_iter()
        .map(|members| {
            let mut out = Vec::with_capacity(members.len());
            let mut reps = Bucket::default();
            for &i in members {
                match bucket_first(&reps, items, &items[i], window.as_ref(), &matches) {
                    Some(r) => out.push((i, r)),
                    None => {
                        reps.insert(&items[i], i, window.is_some());
                        out.push((i, i));
                    }
                }
            }
            out
        })
        .collect();
    let mut labels = vec![0usize; items.len()];
    for (i, r) in results.into_iter().flatten() {
        labels[i] = r;
    }
    labels
}

/// A searchable collection of prepared items, bucketed by composition and sorted
/// by `coord` within each bucket.
pub struct Index<T: Keyed> {
    pub items: Vec<T>,
    map: HashMap<Key, Bucket>,
    window: Option<Window>,
}

impl<T: Keyed> Default for Index<T> {
    fn default() -> Self {
        Self::new(None)
    }
}

impl<T: Keyed> Index<T> {
    pub fn new(window: Option<Window>) -> Self {
        Self { items: Vec::new(), map: HashMap::new(), window }
    }

    pub fn add(&mut self, new: Vec<T>) {
        for p in new {
            let i = self.items.len();
            self.map.entry(p.key().clone()).or_default().insert(&p, i, self.window.is_some());
            self.items.push(p);
        }
    }

    /// All stored indices matching `q` (`matches(stored, q)`), ascending.
    pub fn query<F: Fn(&T, &T) -> bool + Sync>(&self, q: &T, matches: F) -> Vec<usize> {
        let Some(b) = self.map.get(q.key()) else {
            return Vec::new();
        };
        let w = self.window.as_ref();
        let (cands, check) = b.candidates(&self.items, q, w);
        cands
            .par_iter()
            .copied()
            .filter(|&i| {
                let s = &self.items[i];
                (!check || in_window(s, q, w.unwrap())) && matches(s, q)
            })
            .collect()
    }

    /// Lowest stored index matching `q`, if any.
    pub fn query_first<F: Fn(&T, &T) -> bool + Sync>(&self, q: &T, matches: F) -> Option<usize> {
        let b = self.map.get(q.key())?;
        bucket_first(b, &self.items, q, self.window.as_ref(), &matches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Toy item: composition key plus a value; two items "match" if values differ by < 1.
    struct Item {
        key: Key,
        v: f64,
    }

    impl Keyed for Item {
        fn key(&self) -> &Key {
            &self.key
        }
        fn coord(&self) -> f64 {
            self.v
        }
    }

    /// `close` implies |v_a - v_b| < 1.
    const W: Window = Window { below: 1.0, above: 1.0 };

    fn scattered(n: usize, seed: u64) -> Vec<Item> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = (s >> 11) as f64 / (1u64 << 53) as f64;
                item(1 + (s % 3) as i32, 100.0 * u)
            })
            .collect()
    }

    #[test]
    fn window_gives_the_same_groups_with_fewer_comparisons() {
        let items = scattered(2000, 7);
        let count = std::sync::atomic::AtomicUsize::new(0);
        let counted = |a: &Item, b: &Item| {
            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            close(a, b)
        };
        let plain = group(&items, counted, None);
        let n_plain = count.swap(0, std::sync::atomic::Ordering::Relaxed);
        let windowed = group(&items, counted, Some(W));
        let n_win = count.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(plain, windowed);
        assert!(n_win * 10 < n_plain, "{n_win} vs {n_plain} comparisons");
    }

    #[test]
    fn windowed_index_answers_like_a_plain_one() {
        let stored = scattered(500, 8);
        let queries = scattered(200, 9);
        let mut plain: Index<Item> = Index::new(None);
        let mut win: Index<Item> = Index::new(Some(W));
        let copy = |v: &[Item]| v.iter().map(|i| Item { key: i.key.clone(), v: i.v }).collect::<Vec<_>>();
        plain.add(copy(&stored[..250]));
        plain.add(copy(&stored[250..]));
        win.add(copy(&stored[..250]));
        win.add(copy(&stored[250..]));
        for q in &queries {
            assert_eq!(plain.query(q, close), win.query(q, close));
            assert_eq!(plain.query_first(q, close), win.query_first(q, close));
        }
    }

    /// An item whose window extends further above by its own `reach`.
    struct Reach(Key, f64, f64);

    impl Keyed for Reach {
        fn key(&self) -> &Key {
            &self.0
        }
        fn coord(&self) -> f64 {
            self.1
        }
        fn reach(&self) -> f64 {
            self.2
        }
    }

    #[test]
    fn window_respects_per_item_reach() {
        // matches(stored, q) iff q.coord >= stored.coord - 1 - stored.reach
        let m = |s: &Reach, q: &Reach| q.1 >= s.1 - 1.0 - s.2 && q.1 <= s.1;
        let mut idx: Index<Reach> = Index::new(Some(Window { below: 0.0, above: 1.0 }));
        idx.add(vec![Reach(vec![(1, 1)], 10.0, 0.0), Reach(vec![(1, 1)], 10.0, 5.0)]);
        assert_eq!(idx.query(&Reach(vec![(1, 1)], 6.0, 0.0), m), vec![1]);
        assert_eq!(idx.query(&Reach(vec![(1, 1)], 9.5, 0.0), m), vec![0, 1]);
    }

    fn item(z: i32, v: f64) -> Item {
        Item { key: vec![(z, 1)], v }
    }

    fn close(a: &Item, b: &Item) -> bool {
        (a.v - b.v).abs() < 1.0
    }

    #[test]
    fn group_uses_first_matching_representative() {
        // 0.0 founds a group; 0.5 joins it; 1.2 does not match rep 0.0 (even though it is
        // close to 0.5) so it founds a new group; 1.9 joins 1.2.
        let items = vec![item(1, 0.0), item(1, 0.5), item(1, 1.2), item(1, 1.9)];
        assert_eq!(group(&items, close, None), vec![0, 0, 2, 2]);
    }

    #[test]
    fn group_never_compares_across_keys() {
        let items = vec![item(1, 0.0), item(2, 0.0), item(1, 0.1), item(2, 0.1)];
        let labels = group(
            &items,
            |a, b| {
                assert_eq!(a.key, b.key, "compared items with different keys");
                close(a, b)
            },
            None,
        );
        assert_eq!(labels, vec![0, 1, 0, 1]);
    }

    #[test]
    fn group_is_deterministic_with_many_representatives() {
        // > 4 representatives switches to the parallel search; result must equal the
        // sequential greedy rule.
        let items: Vec<Item> = (0..200).map(|i| item(1, (i % 40) as f64 * 3.0 + (i / 40) as f64 * 0.1)).collect();
        let labels = group(&items, close, None);
        for (i, &l) in labels.iter().enumerate() {
            assert_eq!(l, i % 40, "item {i}");
        }
        assert_eq!(group(&items, close, None), labels);
    }

    #[test]
    fn group_handles_empty_input() {
        let items: Vec<Item> = Vec::new();
        assert!(group(&items, close, None).is_empty());
    }

    #[test]
    fn nan_coordinates_disable_pruning() {
        let all = |_: &Item, _: &Item| true;
        let mut idx: Index<Item> = Index::new(Some(W));
        idx.add(vec![item(1, f64::NAN), item(1, 0.0)]);
        assert_eq!(idx.query(&item(1, 50.0), all), vec![0, 1]);
        assert_eq!(idx.query_first(&item(1, 50.0), all), Some(0));
        assert_eq!(idx.query(&item(1, f64::NAN), all), vec![0, 1]);
        let items = vec![item(1, f64::NAN), item(1, 0.0), item(1, 50.0)];
        assert_eq!(group(&items, all, Some(W)), vec![0, 0, 0]);
    }

    #[test]
    fn ordered_bits_preserves_order() {
        let xs = [f64::NEG_INFINITY, -1e300, -2.5, -1e-300, -0.0, 0.0, 1e-300, 3.0, 1e300, f64::INFINITY];
        for w in xs.windows(2) {
            assert!(ordered_bits(w[0]) < ordered_bits(w[1]), "{} {}", w[0], w[1]);
        }
    }

    #[test]
    fn index_query_and_query_first() {
        let mut idx: Index<Item> = Index::default();
        idx.add(vec![item(1, 0.0), item(2, 0.0), item(1, 5.0)]);
        idx.add(vec![item(1, 0.4)]);
        assert_eq!(idx.items.len(), 4);
        assert_eq!(idx.query(&item(1, 0.2), close), vec![0, 3]);
        assert_eq!(idx.query_first(&item(1, 0.2), close), Some(0));
        assert_eq!(idx.query_first(&item(1, 5.5), close), Some(2));
        assert_eq!(idx.query_first(&item(1, 9.0), close), None);
        assert!(idx.query(&item(3, 0.0), close).is_empty(), "unknown key");
        assert_eq!(idx.query_first(&item(3, 0.0), close), None);
    }
}
