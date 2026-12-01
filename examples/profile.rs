//! Usage: profile <file>  — file: pairs of structures in a simple text format.
use std::time::Instant;
use _core::lattice::candidate_lattices;
use _core::matcher::{match_prepared, MatchParams};
use _core::structure::{prepare, PrepOptions};
#[path = "common/io.rs"] mod io;
use io::read;

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let opt = PrepOptions { primitive: true, scale: true, symprec: None, stol: 0.3, disabled: _core::ablation::Disabled::NONE };
    let p = MatchParams::default();
    println!("{:<14}{:>6}{:>12}{:>12}{:>12}{:>8}{:>10}", "case", "nprim", "prep us", "fit us", "rms us", "nlat", "lat us");
    for (name, a, b) in read(&path) {
        let reps = 200;
        let t = Instant::now();
        for _ in 0..reps { std::hint::black_box(prepare(&a, &opt)); std::hint::black_box(prepare(&b, &opt)); }
        let tp = t.elapsed().as_secs_f64() / reps as f64 * 1e6;
        let (pa, pb) = (prepare(&a, &opt), prepare(&b, &opt));
        let t = Instant::now();
        for _ in 0..reps { std::hint::black_box(match_prepared(&pa, &pb, &p, true)); }
        let tf = t.elapsed().as_secs_f64() / reps as f64 * 1e6;
        let t = Instant::now();
        for _ in 0..reps { std::hint::black_box(match_prepared(&pa, &pb, &p, false)); }
        let tr = t.elapsed().as_secs_f64() / reps as f64 * 1e6;
        let t = Instant::now();
        for _ in 0..reps { std::hint::black_box(candidate_lattices(&pa, &pb, &p)); }
        let tl = t.elapsed().as_secs_f64() / reps as f64 * 1e6;
        println!("{:<14}{:>6}{:>12.1}{:>12.1}{:>12.1}{:>8}{:>10.1}", name, pa.frac.len(), tp, tf, tr, candidate_lattices(&pa, &pb, &p).len(), tl);
    }
}
