//! Point group of a prepared structure, and pruning of symmetry-equivalent candidate
//! lattices.

use crate::ablation::Disabled;
use crate::lattice::{candidate_lattices, MatchParams};
use crate::structure::{Prepared, Symmetry};
use nalgebra::{Matrix3, Vector3};

/// Tolerances for "exact" symmetry: lattice lengths (relative), angles (degrees) and
/// positions (in units of (V/N)^(1/3)). Tight, so that skipping symmetry-equivalent
/// lattices changes results only for structures that are symmetric to about 1e-4.
const SYM_LTOL: f64 = 1e-5;
const SYM_ANGLE: f64 = 1e-3;
const SYM_POS: f64 = 1e-4;

/// Point group of `a` as integer matrices S in its prepared basis: `a.lattice * S` is a
/// rotation of `a.lattice`, and x -> S x + t maps the sites onto themselves (same species)
/// for some t. Computed once per structure, on first use.
pub fn symmetry(a: &Prepared) -> &Symmetry {
    a.symmetry.get_or_init(|| find_symmetry(a))
}

fn find_symmetry(a: &Prepared) -> Symmetry {
    let p = MatchParams { ltol: SYM_LTOL, stol: 0.0, angle_tol: SYM_ANGLE, disabled: Disabled::NONE };
    let ops = candidate_lattices(a, a, &p);
    let Some((as_, ae)) = a.anchor() else {
        return Symmetry { ops, anchor_orbit: Vec::new() };
    };
    let tol = SYM_POS * a.length_scale;
    let tol2 = tol * tol;
    let g = a.lattice.transpose() * a.lattice;
    let dist2 = |d: Vector3<f64>| -> f64 {
        let d = d.map(|e| e - e.round());
        (d.transpose() * g * d)[0]
    };
    let mut out = Vec::new();
    let mut orbit = Vec::new();
    for s in ops {
        let sf = s.map(|e| e as f64);
        let image: Vec<Vector3<f64>> = a.frac.iter().map(|f| sf * f).collect();
        // Translations taking the anchor's image to each atom of the anchor species.
        let hits: Vec<usize> = (as_..ae)
            .filter(|&j| {
                let t = a.frac[j] - image[as_];
                a.groups.iter().all(|&(_, gs, ge)| {
                    (gs..ge).all(|i| (gs..ge).any(|k| dist2(image[i] + t - a.frac[k]) <= tol2))
                })
            })
            .collect();
        if !hits.is_empty() {
            out.push(s);
            orbit.extend(hits);
        }
    }
    orbit.sort_unstable();
    orbit.dedup();
    Symmetry { ops: out, anchor_orbit: orbit }
}

/// Keep one candidate lattice per orbit of `a`'s point group. Lattice M*S with anchor x_0
/// is the same comparison as lattice M with anchor S x_0 + t, so trying every image of
/// the anchor on M covers M*S exactly. Returns the kept lattices and the anchors to try
/// (`None`: the default anchor only).
pub fn distinct_lattices(lattices: Vec<Matrix3<i32>>, a: &Prepared) -> (Vec<Matrix3<i32>>, Option<&[usize]>) {
    let sym = symmetry(a);
    if sym.ops.len() <= 1 || lattices.len() <= 1 {
        return (lattices, None);
    }
    let mut seen: std::collections::HashSet<Matrix3<i32>> = std::collections::HashSet::new();
    let mut out = Vec::new();
    for m in lattices {
        if seen.contains(&m) {
            continue;
        }
        for s in &sym.ops {
            seen.insert(m * s);
        }
        out.push(m);
    }
    (out, Some(&sym.anchor_orbit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::{prepare, PrepOptions};
    use crate::testutil::*;

    const OPT: PrepOptions = PrepOptions { primitive: true, scale: true, symprec: None, stol: 0.3, disabled: Disabled::NONE };

    #[test]
    fn point_group_orders() {
        let rs = symmetry(&prepare(&rocksalt(), &OPT)).clone();
        assert_eq!((rs.ops.len(), rs.anchor_orbit.len()), (48, 1));
        assert_eq!(symmetry(&prepare(&zincblende(), &OPT)).ops.len(), 24);
        // spinel: the rarest species has 2 sites in the primitive cell, related by symmetry
        let sp = symmetry(&prepare(&spinel(), &OPT)).clone();
        assert_eq!((sp.ops.len(), sp.anchor_orbit.len()), (48, 2));
        let mut rng = Rng(31);
        for _ in 0..5 {
            let s = symmetry(&prepare(&random_xtal(&mut rng, 6), &OPT)).ops.clone();
            assert!(s.contains(&Matrix3::identity()));
            assert!(s.len() <= 2, "random structure has at most inversion, got {}", s.len());
        }
    }

    #[test]
    fn point_group_preserves_metric_and_is_closed() {
        for x in [rocksalt(), zincblende()] {
            let a = prepare(&x, &OPT);
            let sym = &symmetry(&a).ops;
            let g = a.lattice.transpose() * a.lattice;
            for s in sym {
                let sf = s.map(|e| e as f64);
                assert!((sf.transpose() * g * sf - g).norm() < 1e-9);
                for t in sym {
                    assert!(sym.contains(&(s * t)), "not closed under composition");
                }
            }
        }
    }

    #[test]
    fn noisy_copy_has_no_exact_symmetry() {
        let mut rng = Rng(32);
        let a = prepare(&disguise(&rocksalt(), &unimodular(1), &mut rng, 0.05), &OPT);
        assert_eq!(symmetry(&a).ops.len(), 1);
    }

}
