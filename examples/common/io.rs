use _core::structure::Xtal;

pub fn read(path: &str) -> Vec<(String, Xtal, Xtal)> {
    let txt = std::fs::read_to_string(path).unwrap();
    let mut it = txt.split_whitespace();
    let mut out = vec![];
    let next_x = |it: &mut std::str::SplitWhitespace| -> Xtal {
        let n: usize = it.next().unwrap().parse().unwrap();
        let mut f = || -> f64 { it.next().unwrap().parse().unwrap() };
        let rows = [[f(), f(), f()], [f(), f(), f()], [f(), f(), f()]];
        let mut frac = vec![];
        let mut sp = vec![];
        for _ in 0..n {
            sp.push(f() as i32);
            frac.push([f(), f(), f()]);
        }
        Xtal::from_rows(rows, frac, sp)
    };
    while let Some(name) = it.next() {
        let a = next_x(&mut it);
        let b = next_x(&mut it);
        out.push((name.to_string(), a, b));
    }
    out
}

