//! Usage: pairprof <pairs file> — average per-pair cost split into lattice search and the rest,
//! for pairs whose names share a prefix (e.g. "same*", "unrel*").
#[path = "common/io.rs"]
mod io;
use _core::lattice::candidate_lattices;
use _core::matcher::{match_prepared, MatchParams};
use _core::structure::{prepare, PrepOptions};
use std::collections::BTreeMap;
use std::time::Instant;
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let opt = PrepOptions { primitive: true, scale: true, symprec: None, stol: 0.3, disabled: _core::ablation::Disabled::NONE };
    let p = MatchParams::default();
    let mut acc: BTreeMap<String, (f64, f64, f64, usize, usize, usize)> = BTreeMap::new();
    for (name, a, b) in io::read(&path) {
        let tag: String = name.chars().take_while(|c| c.is_alphabetic()).collect();
        let reps = 200;
        let t = Instant::now();
        for _ in 0..reps { std::hint::black_box((prepare(&a, &opt), prepare(&b, &opt))); }
        let tp = t.elapsed().as_secs_f64() / reps as f64 / 2.0;
        let (pa, pb) = (prepare(&a, &opt), prepare(&b, &opt));
        let t = Instant::now();
        for _ in 0..reps { std::hint::black_box(candidate_lattices(&pa, &pb, &p)); }
        let tl = t.elapsed().as_secs_f64() / reps as f64;
        let t = Instant::now();
        let mut m = None;
        for _ in 0..reps { m = std::hint::black_box(match_prepared(&pa, &pb, &p, true)); }
        let tf = t.elapsed().as_secs_f64() / reps as f64;
        let e = acc.entry(tag).or_default();
        e.0 += tp; e.1 += tl; e.2 += tf; e.3 += 1; e.4 += candidate_lattices(&pa, &pb, &p).len(); e.5 += m.is_some() as usize;
    }
    println!("{:<8}{:>12}{:>16}{:>14}{:>12}{:>9}", "set", "prep us", "lattice us", "fit us", "lattices", "matches");
    for (k, (tp, tl, tf, n, nl, nm)) in acc {
        let n_ = n as f64;
        println!("{k:<8}{:>12.2}{:>16.2}{:>14.2}{:>12.1}{:>9}", tp / n_ * 1e6, tl / n_ * 1e6, tf / n_ * 1e6, nl as f64 / n_, nm);
    }
}
