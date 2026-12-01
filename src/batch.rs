//! Batch grouping and database-style querying, generic over the prepared item type.

use rayon::prelude::*;
use std::collections::HashMap;

pub use crate::structure::Key;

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

fn buckets<T: Keyed>(items: &[T]) -> HashMap<Key, Vec<usize>> {
    let mut map: HashMap<Key, Vec<usize>> = HashMap::new();
    for (i, p) in items.iter().enumerate() {
        map.entry(p.key().clone()).or_default().push(i);
    }
    map
}

/// Greedy grouping: each item joins the first earlier representative it matches
/// (`matches(rep, item)`). Returns, for each item, the index of its group's representative.
pub fn group<T, F>(items: &[T], matches: F) -> Vec<usize>
where
    T: Keyed,
    F: Fn(&T, &T) -> bool + Sync,
{
    let bucket_list: Vec<Vec<usize>> = buckets(items).into_values().collect();
    let results: Vec<Vec<(usize, usize)>> = bucket_list
        .par_iter()
        .map(|members| {
            let mut out = Vec::with_capacity(members.len());
            let mut reps: Vec<usize> = Vec::new();
            for &i in members {
                match first_hit(&reps, |r| matches(&items[r], &items[i])) {
                    Some(r) => out.push((i, r)),
                    None => {
                        reps.push(i);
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

/// A searchable collection of prepared items, bucketed by composition.
pub struct Index<T: Keyed> {
    pub items: Vec<T>,
    /// Item indices per composition, ascending.
    map: HashMap<Key, Vec<usize>>,
}

impl<T: Keyed> Default for Index<T> {
    fn default() -> Self {
        Self { items: Vec::new(), map: HashMap::new() }
    }
}

impl<T: Keyed> Index<T> {
    pub fn add(&mut self, new: Vec<T>) {
        for p in new {
            self.map.entry(p.key().clone()).or_default().push(self.items.len());
            self.items.push(p);
        }
    }

    /// All stored indices matching `q` (`matches(stored, q)`), ascending.
    pub fn query<F: Fn(&T, &T) -> bool + Sync>(&self, q: &T, matches: F) -> Vec<usize> {
        let Some(b) = self.map.get(q.key()) else {
            return Vec::new();
        };
        b.par_iter().copied().filter(|&i| matches(&self.items[i], q)).collect()
    }

    /// Lowest stored index matching `q`, if any.
    pub fn query_first<F: Fn(&T, &T) -> bool + Sync>(&self, q: &T, matches: F) -> Option<usize> {
        let b = self.map.get(q.key())?;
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
        assert_eq!(group(&items, close), vec![0, 0, 2, 2]);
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
        );
        assert_eq!(labels, vec![0, 1, 0, 1]);
    }

    #[test]
    fn group_is_deterministic_with_many_representatives() {
        // > 4 representatives switches to the parallel search; result must equal the
        // sequential greedy rule.
        let items: Vec<Item> = (0..200).map(|i| item(1, (i % 40) as f64 * 3.0 + (i / 40) as f64 * 0.1)).collect();
        let labels = group(&items, close);
        for (i, &l) in labels.iter().enumerate() {
            assert_eq!(l, i % 40, "item {i}");
        }
        assert_eq!(group(&items, close), labels);
    }

    #[test]
    fn group_handles_empty_input() {
        let items: Vec<Item> = Vec::new();
        assert!(group(&items, close).is_empty());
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
