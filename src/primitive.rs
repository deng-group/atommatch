//! Fast primitive-cell search from pure translations (no space-group analysis).
//!
//! 1. Niggli-reduce the input so rounding gives minimum images.
//! 2. Candidate translations: anchor site of the rarest species -> every other site of it.
//! 3. Verify each candidate maps every atom onto an atom of the same species (cell list).
//! 4. Primitive basis = integer HNF of k*(e_i, t_j) divided by k (k = number of translations).
//! 5. Sites: classes of atoms joined by the translations, averaged.

use crate::structure::{wrap, Xtal};
use moyo::base::Lattice;
use nalgebra::{Matrix3, Vector3};

pub enum Primitive {
    Reduced(Xtal),
    AlreadyPrimitive,
    Failed,
}

struct CellList {
    dims: [usize; 3],
    cells: Vec<Vec<usize>>,
}

impl CellList {
    fn new(frac: &[Vector3<f64>], lattice: &Matrix3<f64>, symprec: f64) -> Option<Self> {
        let recip = lattice.try_inverse()?;
        let target = (frac.len() as f64).cbrt().ceil().max(1.0) as usize;
        let mut dims = [1usize; 3];
        for i in 0..3 {
            // slab width (1/g)/|recip_i| must stay >= symprec
            let gmax = (1.0 / (symprec * recip.row(i).norm())).floor().max(1.0) as usize;
            dims[i] = gmax.min(target.max(1)).max(1);
        }
        let mut cells = vec![Vec::new(); dims[0] * dims[1] * dims[2]];
        for (a, f) in frac.iter().enumerate() {
            let id = Self::index(&dims, f);
            cells[id].push(a);
        }
        Some(Self { dims, cells })
    }

    #[inline]
    fn coord(dims: &[usize; 3], f: &Vector3<f64>) -> [usize; 3] {
        let mut c = [0usize; 3];
        for i in 0..3 {
            c[i] = ((wrap(f[i]) * dims[i] as f64) as usize).min(dims[i] - 1);
        }
        c
    }

    #[inline]
    fn index(dims: &[usize; 3], f: &Vector3<f64>) -> usize {
        let c = Self::coord(dims, f);
        (c[0] * dims[1] + c[1]) * dims[2] + c[2]
    }

    /// Nearest atom of `species` within `tol2` (squared Cartesian) of fractional position `p`.
    fn find(
        &self,
        p: &Vector3<f64>,
        sp: i32,
        frac: &[Vector3<f64>],
        species: &[i32],
        lat: &Matrix3<f64>,
        tol2: f64,
    ) -> Option<usize> {
        let c = Self::coord(&self.dims, p);
        // neighbour offsets per axis without allocating (axes with < 3 cells: visit each once)
        let offs = |c: usize, n: usize| -> ([usize; 3], usize) {
            if n >= 3 {
                ([c, (c + n - 1) % n, (c + 1) % n], 3)
            } else {
                ([0, 1, 0], n)
            }
        };
        let mut best: (Option<usize>, f64) = (None, tol2);
        let (o0, n0) = offs(c[0], self.dims[0]);
        let (o1, n1) = offs(c[1], self.dims[1]);
        let (o2, n2) = offs(c[2], self.dims[2]);
        for &i in &o0[..n0] {
            for &j in &o1[..n1] {
                for &k in &o2[..n2] {
                    let id = (i * self.dims[1] + j) * self.dims[2] + k;
                    for &a in &self.cells[id] {
                        if species[a] != sp {
                            continue;
                        }
                        let df = (frac[a] - p).map(|e| e - e.round());
                        let d2 = (lat * df).norm_squared();
                        if d2 <= tol2 / 16.0 {
                            // Within tol/4: a nearer same-species atom would have to sit within
                            // tol/2 of this one, which the bijection check rejects anyway.
                            return Some(a);
                        }
                        if d2 <= best.1 {
                            best = (Some(a), d2);
                        }
                    }
                }
            }
        }
        best.0
    }
}

/// Integer Hermite-style reduction of row vectors; returns a basis of the lattice they span.
fn lattice_basis(mut rows: Vec<[i64; 3]>) -> Option<Matrix3<i64>> {
    let mut pivot = 0;
    for col in 0..3 {
        loop {
            // smallest nonzero |entry| in this column among rows >= pivot
            let best = (pivot..rows.len()).filter(|&r| rows[r][col] != 0).min_by_key(|&r| rows[r][col].abs());
            let Some(b) = best else { break };
            rows.swap(pivot, b);
            let pv = rows[pivot][col];
            let mut done = true;
            for r in pivot + 1..rows.len() {
                let q = rows[r][col].div_euclid(pv);
                if q != 0 {
                    for c in 0..3 {
                        rows[r][c] -= q * rows[pivot][c];
                    }
                }
                if rows[r][col] != 0 {
                    done = false;
                }
            }
            if done {
                break;
            }
        }
        if pivot < rows.len() && rows[pivot][col] != 0 {
            pivot += 1;
        }
    }
    if pivot != 3 {
        return None;
    }
    Some(Matrix3::from_fn(|r, c| rows[r][c]))
}

fn map_all(
    t: &Vector3<f64>,
    cl: &CellList,
    frac: &[Vector3<f64>],
    species: &[i32],
    lat: &Matrix3<f64>,
    tol2: f64,
) -> Option<Vec<usize>> {
    let perm: Vec<usize> = frac
        .iter()
        .zip(species)
        .map(|(f, &sp)| cl.find(&(f + t), sp, frac, species, lat, tol2))
        .collect::<Option<_>>()?;
    // A translation must be a bijection on sites; otherwise the tolerance is ambiguous.
    let mut seen = vec![false; perm.len()];
    perm.iter().all(|&j| !std::mem::replace(&mut seen[j], true)).then_some(perm)
}

pub fn find(x: &Xtal, symprec: f64) -> Primitive {
    let n = x.natoms();
    if n <= 1 {
        return Primitive::AlreadyPrimitive;
    }
    // Reduce first: makes rounding a reliable minimum image and the cell list compact.
    let (lat, frac): (Matrix3<f64>, Vec<Vector3<f64>>) = match (Lattice { basis: x.lattice }).niggli_reduce() {
        Ok((red, t)) => match t.map(|e| e as f64).try_inverse() {
            Some(tinv) => (red.basis, x.frac.iter().map(|f| (tinv * f).map(wrap)).collect()),
            None => return Primitive::Failed,
        },
        Err(_) => return Primitive::Failed,
    };
    let species = &x.species;
    let tol2 = symprec * symprec;
    let Some(cl) = CellList::new(&frac, &lat, 2.0 * symprec) else { return Primitive::Failed };

    // Rarest species: fewest candidate translations.
    let mut counts: std::collections::HashMap<i32, usize> = Default::default();
    for &s in species {
        *counts.entry(s).or_default() += 1;
    }
    let (&smin, &cmin) = counts.iter().min_by_key(|(s, c)| (**c, **s)).unwrap();
    if cmin == 1 {
        return Primitive::AlreadyPrimitive;
    }
    let anchor = species.iter().position(|&s| s == smin).unwrap();

    // Translations found so far (closed under composition), excluding identity.
    // covered[j]: anchor -> j is already a known translation, so candidate j is skipped.
    let mut trans: Vec<(Vector3<f64>, Vec<usize>)> = Vec::new();
    let mut gens: Vec<usize> = Vec::new();
    let mut covered = vec![false; n];
    covered[anchor] = true;
    let refine = |t: &Vector3<f64>, perm: &[usize]| -> Vector3<f64> {
        let mut acc = Vector3::zeros();
        for a in 0..n {
            let d = frac[perm[a]] - frac[a] - t;
            acc += d.map(|e| e - e.round());
        }
        t + acc / n as f64
    };
    for j in 0..n {
        if covered[j] || species[j] != smin {
            continue;
        }
        let t = (frac[j] - frac[anchor]).map(|e| e - e.round());
        if (lat * t).norm_squared() <= tol2 {
            continue; // overlapping duplicate, not a translation
        }
        // Screen at 2*symprec (the anchor's own error shifts every image), refine the
        // translation to the mean displacement, then verify at symprec.
        let Some(perm) = map_all(&t, &cl, &frac, species, &lat, 4.0 * tol2) else { continue };
        let t = refine(&t, &perm);
        let Some(perm) = map_all(&t, &cl, &frac, species, &lat, tol2) else { continue };
        // New generator: close the group by composing permutations (no neighbour search).
        gens.push(trans.len());
        covered[perm[anchor]] = true;
        trans.push((t, perm));
        let mut queue = vec![trans.len() - 1];
        while let Some(e) = queue.pop() {
            for gi in 0..gens.len() {
                let g = gens[gi];
                let perm: Vec<usize> = (0..n).map(|a| trans[g].1[trans[e].1[a]]).collect();
                let key = perm[anchor];
                if covered[key] {
                    continue;
                }
                let t = refine(&(trans[e].0 + trans[g].0), &perm);
                covered[key] = true;
                trans.push((t, perm));
                queue.push(trans.len() - 1);
            }
        }
    }
    // Composition can wrap back onto the identity; drop such elements.
    trans.retain(|(_, perm)| perm[anchor] != anchor);
    if trans.is_empty() {
        return Primitive::AlreadyPrimitive;
    }
    let k = trans.len() + 1;
    if n % k != 0 {
        return Primitive::Failed;
    }

    // Primitive basis from integer generators k*e_i and k*t.
    let kf = k as f64;
    let mut rows: Vec<[i64; 3]> = vec![[k as i64, 0, 0], [0, k as i64, 0], [0, 0, k as i64]];
    for (t, _) in &trans {
        let s = t.map(wrap) * kf;
        let r = s.map(|e| e.round());
        if (s - r).abs().max() > 0.25 {
            return Primitive::Failed;
        }
        rows.push([r[0] as i64, r[1] as i64, r[2] as i64]);
    }
    let Some(h) = lattice_basis(rows) else { return Primitive::Failed };
    let det = h.map(|e| e as f64).determinant().abs().round() as usize;
    if det != k * k {
        return Primitive::Failed;
    }
    // rows of h / k are the primitive vectors in input-fractional coordinates
    let p = h.map(|e| e as f64).transpose() / kf; // columns = primitive vectors
    let Some(pinv) = p.try_inverse() else { return Primitive::Failed };
    let plat = lat * p;

    // Classes of atoms under the translation group (union-find).
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(p: &mut [usize], mut a: usize) -> usize {
        while p[a] != a {
            p[a] = p[p[a]];
            a = p[a];
        }
        a
    }
    for (_, perm) in &trans {
        for a in 0..n {
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, perm[a]));
            if ra != rb {
                parent[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let nprim = n / k;
    let mut slot = vec![usize::MAX; n];
    let mut acc: Vec<Vector3<f64>> = Vec::with_capacity(nprim);
    let mut first: Vec<Vector3<f64>> = Vec::with_capacity(nprim);
    let mut cnt: Vec<usize> = Vec::with_capacity(nprim);
    let mut psp: Vec<i32> = Vec::with_capacity(nprim);
    for a in 0..n {
        let r = root(&mut parent, a);
        let y = pinv * frac[a];
        if slot[r] == usize::MAX {
            slot[r] = acc.len();
            acc.push(y);
            first.push(y);
            cnt.push(1);
            psp.push(species[a]);
        } else {
            let s = slot[r];
            acc[s] += y - (y - first[s]).map(|e| e.round());
            cnt[s] += 1;
        }
    }
    if acc.len() != nprim || cnt.iter().any(|&c| c != k) {
        return Primitive::Failed;
    }
    let pfrac = acc.iter().zip(&cnt).map(|(a, &c)| (a / c as f64).map(wrap)).collect();
    Primitive::Reduced(Xtal { lattice: plat, frac: pfrac, species: psp })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{random_xtal, Rng};

    fn supercell(x: &Xtal, m: &Matrix3<f64>, noise: f64, rng: &mut Rng) -> Xtal {
        let lat = x.lattice * m;
        let minv = m.try_inverse().unwrap();
        let det = m.determinant().abs().round() as i32;
        let r = 4;
        let mut frac = vec![];
        let mut species = vec![];
        for (f, &s) in x.frac.iter().zip(&x.species) {
            for i in -r..=r {
                for j in -r..=r {
                    for k in -r..=r {
                        let y = minv * (f + Vector3::new(i as f64, j as f64, k as f64));
                        if y.iter().all(|&e| (-1e-9..1.0 - 1e-9).contains(&e)) {
                            let jitter = Vector3::new(rng.f() - 0.5, rng.f() - 0.5, rng.f() - 0.5) * (2.0 * noise);
                            frac.push(y + minv * (x.lattice.try_inverse().unwrap() * jitter));
                            species.push(s);
                        }
                    }
                }
            }
        }
        assert_eq!(frac.len(), x.natoms() * det as usize);
        Xtal { lattice: lat, frac, species }
    }

    #[test]
    fn recovers_primitive_of_random_supercells() {
        let mut rng = Rng(0x9e3779b97f4a7c15);
        let mats = [
            Matrix3::new(2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            Matrix3::new(1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            Matrix3::new(0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0),
            Matrix3::new(2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0),
            Matrix3::new(1.0, 2.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 2.0),
        ];
        for trial in 0..40 {
            let n = 1 + trial % 7;
            let x = random_xtal(&mut rng, n);
            for m in &mats {
                let noise = if trial % 2 == 0 { 0.0 } else { 0.03 };
                let sc = supercell(&x, m, noise, &mut rng);
                match find(&sc, 0.1) {
                    Primitive::Reduced(p) => {
                        assert_eq!(p.natoms(), n, "trial {trial} m {m}");
                        let v = p.lattice.determinant().abs();
                        assert!((v - x.lattice.determinant().abs()).abs() < 1e-6 * v);
                    }
                    Primitive::AlreadyPrimitive => panic!("trial {trial}: missed translations"),
                    Primitive::Failed => panic!("trial {trial}: failed"),
                }
            }
            // the primitive input itself must be reported as already primitive
            assert!(matches!(find(&x, 0.1), Primitive::AlreadyPrimitive), "trial {trial}");
        }
    }

    #[test]
    fn single_atom_and_unique_species_are_already_primitive() {
        let mut rng = Rng(3);
        let mut x = random_xtal(&mut rng, 3);
        x.species = vec![1, 2, 3]; // every species appears once: no translation possible
        assert!(matches!(find(&x, 0.1), Primitive::AlreadyPrimitive));
        let one = Xtal { lattice: x.lattice, frac: vec![x.frac[0]], species: vec![1] };
        assert!(matches!(find(&one, 0.1), Primitive::AlreadyPrimitive));
    }

    #[test]
    fn overlapping_duplicate_is_not_a_translation() {
        // two atoms of the same species on top of each other must not be read as a
        // zero translation (which would make the group inconsistent)
        let mut rng = Rng(4);
        let mut x = random_xtal(&mut rng, 3);
        x.frac.push(x.frac[0] + Vector3::new(1e-4, 0.0, 0.0));
        x.species.push(x.species[0]);
        assert!(!matches!(find(&x, 0.1), Primitive::Reduced(_)));
    }

    #[test]
    fn lattice_basis_spans_generators() {
        // k = 2, generators: 2*e_i and the body-centring translation (1,1,1)
        let h = lattice_basis(vec![[2, 0, 0], [0, 2, 0], [0, 0, 2], [1, 1, 1]]).unwrap();
        assert_eq!(h.map(|e| e as f64).determinant().abs().round() as i64, 4);
        assert!(lattice_basis(vec![[1, 0, 0], [2, 0, 0]]).is_none(), "rank-deficient input");
    }

    #[test]
    fn reduced_cell_sites_keep_species_counts() {
        let mut rng = Rng(5);
        let x = random_xtal(&mut rng, 4);
        let m = Matrix3::new(1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0); // det 2
        match find(&supercell(&x, &m, 0.0, &mut rng), 0.1) {
            Primitive::Reduced(p) => {
                let mut a = p.species.clone();
                let mut b = x.species.clone();
                a.sort();
                b.sort();
                assert_eq!(a, b);
                assert!(p.frac.iter().all(|f| f.iter().all(|&e| (0.0..1.0).contains(&e))));
            }
            _ => panic!("expected a reduced cell"),
        }
    }

    #[test]
    fn nearest_neighbour_is_used_at_large_tolerance() {
        // Supercell whose atoms are closer to each other than twice the tolerance: taking the
        // first atom within the screen instead of the nearest one breaks the translation group.
        let mut rng = Rng(8);
        let x = random_xtal(&mut rng, 6);
        let m = Matrix3::new(2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0);
        let sc = supercell(&x, &m, 0.02, &mut rng);
        for symprec in [0.1, 0.3, 0.45] {
            match find(&sc, symprec) {
                Primitive::Reduced(p) => assert_eq!(p.natoms(), 6, "symprec {symprec}"),
                _ => panic!("symprec {symprec}: not reduced"),
            }
        }
    }
}
