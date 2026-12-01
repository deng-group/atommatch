//! Batch grouping and database-style querying.

use crate::matcher::{match_prepared, MatchParams};
use crate::structure::Prepared;
use rayon::prelude::*;
use std::collections::HashMap;

pub type Key = Vec<(i32, u32)>;

fn buckets(preps: &[Prepared]) -> HashMap<Key, Vec<usize>> {
    let mut map: HashMap<Key, Vec<usize>> = HashMap::new();
    for (i, p) in preps.iter().enumerate() {
        map.entry(p.key.clone()).or_default().push(i);
    }
    map
}

/// Greedy grouping: each structure joins the first earlier representative it matches.
/// Returns, for each structure, the index of its group's representative.
pub fn group(preps: &[Prepared], p: &MatchParams) -> Vec<usize> {
    let bucket_list: Vec<Vec<usize>> = buckets(preps).into_values().collect();
    let results: Vec<Vec<(usize, usize)>> = bucket_list
        .par_iter()
        .map(|members| {
            let mut reps: Vec<usize> = Vec::new();
            let mut out = Vec::with_capacity(members.len());
            for &i in members {
                let hit = if reps.len() > 4 {
                    reps.par_iter()
                        .position_first(|&r| match_prepared(&preps[r], &preps[i], p, true).is_some())
                } else {
                    reps.iter()
                        .position(|&r| match_prepared(&preps[r], &preps[i], p, true).is_some())
                };
                match hit {
                    Some(k) => out.push((i, reps[k])),
                    None => {
                        reps.push(i);
                        out.push((i, i));
                    }
                }
            }
            out
        })
        .collect();
    let mut labels = vec![0usize; preps.len()];
    for (i, r) in results.into_iter().flatten() {
        labels[i] = r;
    }
    labels
}

/// A searchable collection of prepared structures, bucketed by composition.
#[derive(Default)]
pub struct Index {
    pub preps: Vec<Prepared>,
    map: HashMap<Key, Vec<usize>>,
}

impl Index {
    pub fn add(&mut self, new: Vec<Prepared>) {
        for p in new {
            let i = self.preps.len();
            self.map.entry(p.key.clone()).or_default().push(i);
            self.preps.push(p);
        }
    }

    /// All indices in the index matching `q`, ascending.
    pub fn query(&self, q: &Prepared, p: &MatchParams) -> Vec<usize> {
        match self.map.get(&q.key) {
            None => Vec::new(),
            Some(c) => c
                .par_iter()
                .filter(|&&i| match_prepared(&self.preps[i], q, p, true).is_some())
                .copied()
                .collect(),
        }
    }

    /// First (lowest index) match, if any.
    pub fn query_first(&self, q: &Prepared, p: &MatchParams) -> Option<usize> {
        let c = self.map.get(&q.key)?;
        c.par_iter()
            .position_first(|&i| match_prepared(&self.preps[i], q, p, true).is_some())
            .map(|k| c[k])
    }
}
