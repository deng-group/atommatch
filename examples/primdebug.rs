#[path = "common/io.rs"] mod io;
use _core::primitive::{find, Primitive};
fn main() {
    let path = std::env::args().nth(1).unwrap();
    for (name, a, b) in io::read(&path) {
        for (tag, x) in [("a", &a), ("b", &b)] {
            let r = match find(x, 0.1) {
                Primitive::Reduced(p) => format!("reduced n={} vol={:.3} (input n={} vol={:.3})", p.natoms(), p.lattice.determinant().abs(), x.natoms(), x.lattice.determinant().abs()),
                Primitive::AlreadyPrimitive => "already".into(),
                Primitive::Failed => "FAILED".into(),
            };
            println!("{name:<12}{tag} {r}");
        }
    }
}
