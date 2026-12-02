//! Batch grouping and database-style querying, generic over the prepared item type.

use rayon::prelude::*;
use std::collections::HashMap;

pub use crate::structure::Key;
use crate::structure::formula_unit;

/// Which items are compared at all: those with equal compositions, or, when supercells
/// are attempted, those with equal compositions per formula unit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Buckets {
    #[default]
    Composition,
    FormulaUnit,
}

impl Buckets {
    pub fn key(self, k: &Key) -> Key {
        match self {
            Buckets::Composition => k.clone(),
            Buckets::FormulaUnit => formula_unit(k),
        }
    }
}

/// Anything with a composition key; only items with equal keys are compared.
pub trait Keyed: Sync + Send {
    fn key(&self) -> &Key;
}

impl<T: Keyed> Keyed for std::sync::Arc<T> {
    fn key(&self) -> &Key {
        (**self).key()
    }
}

impl Keyed for crate::structure::Prepared {
    fn key(&self) -> &Key {
        &self.key
    }
}

impl Keyed for crate::molecule::PreparedMol {
    fn key(&self) -> &Key {
        &self.key
    }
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

fn buckets<T: Keyed>(items: &[T], by: Buckets) -> HashMap<Key, Vec<usize>> {
    let mut map: HashMap<Key, Vec<usize>> = HashMap::new();
    for (i, p) in items.iter().enumerate() {
        map.entry(by.key(p.key())).or_default().push(i);
    }
    map
}

/// Items of one composition handled per round of `group_bucket`.
const ROUND: usize = 256;

/// Buckets with fewer items are grouped in a plain sequential pass: their total work is
/// below the cost of waking the thread pool for each parallel step. (Rounds also compare
/// some items with non-representatives, so they only pay off with several threads.)
const SMALL_BUCKET: usize = 64;

/// Greedy grouping of one composition's `members` (ascending): (item, representative).
///
/// Items are taken in rounds. In parallel, each item of a round scans the
/// representatives founded in earlier rounds, in order; the items without a hit are then
/// grouped among themselves (`group_among`). Earlier-round representatives precede the
/// others, so every item joins the first representative it matches, exactly as in a
/// sequential pass. One task per item keeps the parallel tasks large even when a single
/// comparison takes well under a microsecond.
fn group_bucket<T, F>(items: &[T], members: &[usize], matches: &F) -> Vec<(usize, usize)>
where
    T: Sync,
    F: Fn(&T, &T) -> bool + Sync,
{
    let mut out = Vec::with_capacity(members.len());
    let mut reps: Vec<usize> = Vec::new();
    let first_match = |reps: &[usize], i: usize| reps.iter().copied().find(|&r| matches(&items[r], &items[i]));
    if members.len() < SMALL_BUCKET || rayon::current_num_threads() == 1 {
        for &i in members {
            let r = first_match(&reps, i).unwrap_or(i);
            if r == i {
                reps.push(i);
            }
            out.push((i, r));
        }
        return out;
    }
    for round in members.chunks(ROUND) {
        let known = reps.len();
        let hits: Vec<Option<usize>> = if known == 0 {
            vec![None; round.len()]
        } else {
            round.par_iter().map(|&i| first_match(&reps[..known], i)).collect()
        };
        let missed: Vec<usize> = round.iter().zip(&hits).filter(|(_, h)| h.is_none()).map(|(&i, _)| i).collect();
        let mut founders = group_among(items, &missed, matches).into_iter();
        for (&i, hit) in round.iter().zip(hits) {
            let r = hit.unwrap_or_else(|| founders.next().unwrap());
            if r == i {
                reps.push(i);
            }
            out.push((i, r));
        }
    }
    out
}

/// Greedy grouping of `missed` (ascending) among themselves: each item's representative.
/// In parallel, each item finds the first earlier item it matches; then, in order, that
/// item is its representative if it founded a group, otherwise the scan continues from
/// there. The result is that of a sequential pass.
fn group_among<T, F>(items: &[T], missed: &[usize], matches: &F) -> Vec<usize>
where
    T: Sync,
    F: Fn(&T, &T) -> bool + Sync,
{
    let m = |a: usize, b: usize| matches(&items[missed[a]], &items[missed[b]]);
    let first: Vec<Option<usize>> = (0..missed.len()).into_par_iter().map(|b| (0..b).find(|&a| m(a, b))).collect();
    // rep[b]: position in `missed` of b's representative
    let mut rep: Vec<usize> = Vec::with_capacity(missed.len());
    for (b, f) in first.into_iter().enumerate() {
        let r = f.and_then(|a| if rep[a] == a { Some(a) } else { (a + 1..b).find(|&c| rep[c] == c && m(c, b)) });
        rep.push(r.unwrap_or(b));
    }
    rep.into_iter().map(|p| missed[p]).collect()
}

/// Greedy grouping: each item joins the first earlier representative it matches
/// (`matches(rep, item)`) among the items of its bucket. Returns, for each item, the
/// index of its group's representative.
pub fn group<T, F>(items: &[T], by: Buckets, matches: F) -> Vec<usize>
where
    T: Keyed,
    F: Fn(&T, &T) -> bool + Sync,
{
    let bucket_list: Vec<Vec<usize>> = buckets(items, by).into_values().collect();
    let per_bucket = |members: &Vec<usize>| group_bucket(items, members, &matches);
    let results: Vec<Vec<(usize, usize)>> = if items.len() < SMALL_BUCKET {
        bucket_list.iter().map(per_bucket).collect()
    } else {
        bucket_list.par_iter().map(per_bucket).collect()
    };
    let mut labels = vec![0usize; items.len()];
    for (i, r) in results.into_iter().flatten() {
        labels[i] = r;
    }
    labels
}

/// A searchable collection of prepared items, bucketed by composition.
pub struct Index<T: Keyed> {
    pub items: Vec<T>,
    by: Buckets,
    /// Item indices per bucket key, ascending.
    map: HashMap<Key, Vec<usize>>,
}

impl<T: Keyed> Default for Index<T> {
    fn default() -> Self {
        Self::new(Buckets::default())
    }
}

impl<T: Keyed> Index<T> {
    pub fn new(by: Buckets) -> Self {
        Self { items: Vec::new(), by, map: HashMap::new() }
    }

    pub fn add(&mut self, new: Vec<T>) {
        for p in new {
            self.map.entry(self.by.key(p.key())).or_default().push(self.items.len());
            self.items.push(p);
        }
    }

    /// All stored indices matching `q` (`matches(stored, q)`), ascending.
    pub fn query<F: Fn(&T, &T) -> bool + Sync>(&self, q: &T, matches: F) -> Vec<usize> {
        let Some(b) = self.map.get(&self.by.key(q.key())) else {
            return Vec::new();
        };
        b.par_iter().copied().filter(|&i| matches(&self.items[i], q)).collect()
    }

    /// Lowest stored index matching `q`, if any.
    pub fn query_first<F: Fn(&T, &T) -> bool + Sync>(&self, q: &T, matches: F) -> Option<usize> {
        let b = self.map.get(&self.by.key(q.key()))?;
        first_hit(b, |i| matches(&self.items[i], q))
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
        assert_eq!(group(&items, Buckets::Composition, close), vec![0, 0, 2, 2]);
    }

    #[test]
    fn group_never_compares_across_keys() {
        let items = vec![item(1, 0.0), item(2, 0.0), item(1, 0.1), item(2, 0.1)];
        let labels = group(
            &items,
            Buckets::Composition,
            |a, b| {
                assert_eq!(a.key, b.key, "compared items with different keys");
                close(a, b)
            },
        );
        assert_eq!(labels, vec![0, 1, 0, 1]);
    }

    /// The greedy rule, one item at a time.
    fn sequential_greedy(items: &[Item]) -> Vec<usize> {
        let mut reps: Vec<usize> = Vec::new();
        let mut labels = Vec::new();
        for (i, q) in items.iter().enumerate() {
            match reps.iter().copied().find(|&r| items[r].key == q.key && close(&items[r], q)) {
                Some(r) => labels.push(r),
                None => {
                    reps.push(i);
                    labels.push(i);
                }
            }
        }
        labels
    }

    #[test]
    fn rounds_give_the_sequential_greedy_result() {
        // random values over several rounds: items often match representatives from both
        // earlier rounds and their own round, and must pick the earliest
        let mut s = 9u64;
        for (n, spread) in [(3 * ROUND + 17, 40.0), (2 * ROUND, 300.0), (ROUND - 1, 5.0), (SMALL_BUCKET - 1, 5.0)] {
            let items: Vec<Item> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    item(1 + (s >> 62) as i32, spread * ((s >> 11) as f64 / (1u64 << 53) as f64))
                })
                .collect();
            assert_eq!(group(&items, Buckets::Composition, close), sequential_greedy(&items), "n {n}");
        }
    }

    #[test]
    fn group_is_deterministic_with_many_representatives() {
        // the result must equal the sequential greedy rule
        let items: Vec<Item> = (0..200).map(|i| item(1, (i % 40) as f64 * 3.0 + (i / 40) as f64 * 0.1)).collect();
        let labels = group(&items, Buckets::Composition, close);
        for (i, &l) in labels.iter().enumerate() {
            assert_eq!(l, i % 40, "item {i}");
        }
        assert_eq!(group(&items, Buckets::Composition, close), labels);
    }

    #[test]
    fn formula_unit_buckets_compare_supercell_compositions() {
        let sized = |z: i32, n: u32, v: f64| Item { key: vec![(z, n), (8, n)], v };
        let items = vec![sized(1, 1, 0.0), sized(1, 2, 0.1), sized(2, 2, 0.0), sized(1, 3, 5.0)];
        assert_eq!(group(&items, Buckets::Composition, close), vec![0, 1, 2, 3]);
        assert_eq!(group(&items, Buckets::FormulaUnit, close), vec![0, 0, 2, 3]);
        let mut idx: Index<Item> = Index::new(Buckets::FormulaUnit);
        idx.add(items);
        assert_eq!(idx.query(&sized(1, 4, 0.2), close), vec![0, 1]);
        assert_eq!(idx.query_first(&sized(2, 1, 0.0), close), Some(2));
    }

    #[test]
    fn group_handles_empty_input() {
        let items: Vec<Item> = Vec::new();
        assert!(group(&items, Buckets::Composition, close).is_empty());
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
