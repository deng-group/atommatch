//! Usage: primdebug <pairs file> — reports what the primitive finder does at several tolerances.
#[path = "common/io.rs"]
mod io;
use _core::primitive::{find, Primitive};
use _core::structure::PrepOptions;
use std::time::Instant;
fn main() {
    let path = std::env::args().nth(1).unwrap();
    for (name, _a, b) in io::read(&path) {
        let auto = PrepOptions { primitive: true, scale: true, symprec: None, stol: 0.3, disabled: _core::ablation::Disabled::NONE }.symprec_for(&b);
        for sp in [0.1, auto] {
            let t = Instant::now();
            let r = match find(&b, sp) {
                Primitive::Reduced(p) => format!("reduced to {}", p.natoms()),
                Primitive::AlreadyPrimitive => "already primitive".into(),
                Primitive::Failed => "FAILED (moyo fallback)".into(),
            };
            println!("{name:<14} n={:<4} symprec {sp:.3}: {r:<24} {:8.1} us", b.natoms(), t.elapsed().as_secs_f64() * 1e6);
        }
    }
}
