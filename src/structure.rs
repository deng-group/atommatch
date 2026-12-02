//! Structure container and the per-structure preprocessing done once before matching.

use crate::ablation::{Disabled, Technique};
use crate::xtal::{wrap, Xtal};
use moyo::base::{AngleTolerance, Cell, Lattice};
use moyo::data::Setting;
use moyo::MoyoDataset;
use nalgebra::{Matrix3, Vector3};

/// Composition key: (atomic number, count) sorted by atomic number. Only items with
/// equal keys are compared.
pub type Key = Vec<(i32, u32)>;

/// The factor k >= 1 such that `big` has exactly k times as many atoms of each species
/// as `small`, if there is one.
pub fn supercell_factor(big: &Key, small: &Key) -> Option<usize> {
    let (&(_, cb), &(_, cs)) = (big.first()?, small.first()?);
    let k = cb / cs;
    let proportional = big.len() == small.len() && big.iter().zip(small).all(|(&(zb, nb), &(zs, ns))| zb == zs && nb == k * ns);
    (k >= 1 && proportional).then_some(k as usize)
}

/// Composition per formula unit: counts divided by their greatest common divisor. Cells
/// that can be supercells of each other have the same formula unit.
pub fn formula_unit(key: &Key) -> Key {
    let gcd = |mut a: u32, mut b: u32| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let g = key.iter().fold(0, |g, &(_, n)| gcd(g, n)).max(1);
    key.iter().map(|&(z, n)| (z, n / g)).collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrepOptions {
    pub primitive: bool,
    pub scale: bool,
    /// Primitive-cell tolerance in Å. `None`: `0.5 * stol * (V/N)^(1/3)` of the input, so
    /// that collapsing pseudo-translations stays within the matching tolerance.
    pub symprec: Option<f64>,
    /// Site tolerance of the matcher (fraction of (V/N)^(1/3)); used for the automatic symprec.
    pub stol: f64,
    /// Treat all atoms as one species (framework matching). Applied before the primitive
    /// cell is found, so any arrangement of species on the same framework matches.
    pub ignore_species: bool,
    /// Optimisations switched off (ablation builds only; always empty otherwise).
    pub disabled: Disabled,
}

impl PrepOptions {
    /// Primitive reduction and scaling on, automatic symprec, pymatgen's default stol.
    pub const DEFAULT: Self =
        Self { primitive: true, scale: true, symprec: None, stol: 0.3, ignore_species: false, disabled: Disabled::NONE };

    pub fn symprec_for(&self, x: &Xtal) -> f64 {
        self.symprec.unwrap_or_else(|| {
            let n = x.natoms().max(1) as f64;
            0.5 * self.stol * (x.lattice.determinant().abs() / n).cbrt()
        })
    }
}

/// Structure after primitive reduction, Niggli reduction and volume normalisation.
/// Sites are sorted by species; `groups` gives the contiguous site range per species.
#[derive(Clone, Debug)]
pub struct Prepared {
    pub lattice: Matrix3<f64>,
    pub frac: Vec<Vector3<f64>>,
    pub species: Vec<i32>,
    /// (species, start, end) sorted by species number.
    pub groups: Vec<(i32, usize, usize)>,
    /// Composition key: sorted (species, count) of the prepared (possibly primitive) cell.
    pub key: Key,
    /// Length scale used for distances: (V / N)^(1/3) of the prepared cell (1.0 if scaled).
    pub length_scale: f64,
    /// Successive minima of the lattice (lengths of the Niggli-reduced vectors, ascending).
    pub minima: [f64; 3],
    /// Lattice vectors (integer coefficients, length) up to `points_radius`, sorted by length.
    /// Cached so that the lattice search does not re-enumerate them for every pair.
    pub points: Vec<([i8; 3], f64)>,
    pub points_radius: f64,
    /// Point group of the structure, found on first use (see `symmetry::symmetry`).
    pub symmetry: std::sync::OnceLock<Symmetry>,
}

/// Point-group operations as integer matrices S in the prepared basis (x -> S x + t maps
/// the structure onto itself), and the images of the matching anchor atom under them.
#[derive(Clone, Debug, PartialEq)]
pub struct Symmetry {
    pub ops: Vec<Matrix3<i32>>,
    /// Sites k with S x_anchor + t = x_k for some operation, ascending (contains the anchor).
    pub anchor_orbit: Vec<usize>,
}

impl Prepared {
    /// First site of the least-populated species: the anchor used for matching.
    pub fn anchor(&self) -> Option<(usize, usize)> {
        let g = self.groups.iter().min_by_key(|g| g.2 - g.1)?;
        Some((g.1, g.2))
    }
}

/// Species number given to every atom when species are ignored.
pub const FRAMEWORK_SPECIES: i32 = 0;

/// Cache radius for lattice vectors, relative to the longest reduced vector.
const POINTS_RADIUS: f64 = 1.6;

/// Lattice vectors of `lattice` (columns) with length <= `radius`, sorted by length.
/// Returns None if a coefficient would not fit in i8 (extreme cells; callers enumerate).
pub fn lattice_points(lattice: &Matrix3<f64>, radius: f64) -> Option<Vec<([i8; 3], f64)>> {
    let recip = lattice.try_inverse()?;
    let range: Vec<i32> = (0..3).map(|i| (radius * recip.row(i).norm()).floor() as i32 + 1).collect();
    if range.iter().any(|&r| r > 127) {
        return None;
    }
    let mut out = Vec::new();
    for i in -range[0]..=range[0] {
        for j in -range[1]..=range[1] {
            for k in -range[2]..=range[2] {
                if i == 0 && j == 0 && k == 0 {
                    continue;
                }
                let l = (lattice * Vector3::new(i as f64, j as f64, k as f64)).norm();
                if l <= radius {
                    out.push(([i as i8, j as i8, k as i8], l));
                }
            }
        }
    }
    out.sort_by(|a, b| a.1.total_cmp(&b.1));
    Some(out)
}

/// Fallback: primitive cell through a full moyo symmetry search (slow, robust).
fn primitive_cell_moyo(x: &Xtal, symprec: f64) -> Option<Xtal> {
    let cell = Cell::new(
        Lattice { basis: x.lattice },
        x.frac.clone(),
        x.species.clone(),
    );
    let ds = MoyoDataset::new(&cell, symprec, AngleTolerance::Default, Setting::Spglib, false).ok()?;
    let nprim = ds.prim_std_cell.numbers.len();
    if nprim == 0 || nprim >= x.natoms() || !x.natoms().is_multiple_of(nprim) {
        return None;
    }
    // A_prim = A_in * P ; x_prim = P^-1 (x_in - shift). No refinement: keep the input geometry.
    let p = ds.prim_std_linear;
    let pinv = p.try_inverse()?;
    let lattice = x.lattice * p;
    let mut first: Vec<Option<usize>> = vec![None; nprim];
    let mut acc: Vec<Vector3<f64>> = vec![Vector3::zeros(); nprim];
    let mut cnt = vec![0usize; nprim];
    let mut species = vec![0i32; nprim];
    for (i, f) in x.frac.iter().enumerate() {
        let k = ds.mapping_std_prim[i];
        let y = pinv * (f - ds.prim_std_origin_shift);
        match first[k] {
            None => {
                first[k] = Some(i);
                acc[k] = y;
                species[k] = x.species[i];
            }
            Some(_) => {
                if species[k] != x.species[i] {
                    return None;
                }
                // Average the image closest to the first representative.
                let d = y - acc[k] / cnt[k] as f64;
                let d = d.map(|e| e.round());
                acc[k] += y - d;
            }
        }
        cnt[k] += 1;
    }
    let frac = (0..nprim).map(|k| (acc[k] / cnt[k] as f64).map(wrap)).collect();
    Some(Xtal { lattice, frac, species })
}

fn primitive_cell(x: &Xtal, symprec: f64, disabled: Disabled) -> Option<Xtal> {
    if disabled.has(Technique::OwnPrimitive) {
        return primitive_cell_moyo(x, symprec);
    }
    match crate::primitive::find(x, symprec) {
        crate::primitive::Primitive::Reduced(p) => Some(p),
        crate::primitive::Primitive::AlreadyPrimitive => None,
        crate::primitive::Primitive::Failed => primitive_cell_moyo(x, symprec),
    }
}

pub fn prepare(x: &Xtal, opt: &PrepOptions) -> Prepared {
    let x = with_species(x, opt);
    let base = if opt.primitive && x.natoms() > 1 {
        primitive_cell(&x, opt.symprec_for(&x), opt.disabled).unwrap_or_else(|| x.as_ref().clone())
    } else {
        x.into_owned()
    };
    reduce(&base, opt).prepared
}

/// A cell prepared without primitive reduction, with what relates it to the input.
pub struct Reduced {
    pub prepared: Prepared,
    /// Change of basis: the prepared lattice (before scaling) is `input lattice * basis`,
    /// so prepared fractional coordinates are `basis⁻¹ ·` input ones, up to lattice vectors.
    pub basis: Matrix3<i32>,
    /// `order[i]`: index in the input of prepared site `i`.
    pub order: Vec<usize>,
}

/// `x` prepared as given, without primitive reduction: for results that refer to the
/// input's sites (`transform`).
pub fn prepare_cell(x: &Xtal, opt: &PrepOptions) -> Reduced {
    reduce(&with_species(x, opt), opt)
}

/// `x`, with every species replaced by `FRAMEWORK_SPECIES` if species are ignored.
fn with_species<'a>(x: &'a Xtal, opt: &PrepOptions) -> std::borrow::Cow<'a, Xtal> {
    if opt.ignore_species {
        std::borrow::Cow::Owned(Xtal { species: vec![FRAMEWORK_SPECIES; x.natoms()], ..x.clone() })
    } else {
        std::borrow::Cow::Borrowed(x)
    }
}

/// Niggli reduction (the input lattice if it fails), scaling, and sites sorted by species.
fn reduce(base: &Xtal, opt: &PrepOptions) -> Reduced {
    let reduced = (Lattice { basis: base.lattice }).niggli_reduce().ok();
    let (lattice, basis, tinv) = match reduced.and_then(|(red, t)| Some((red.basis, t, t.map(|e| e as f64).try_inverse()?))) {
        Some(r) => r,
        None => (base.lattice, Matrix3::identity(), Matrix3::identity()),
    };
    let frac: Vec<Vector3<f64>> = base.frac.iter().map(|f| (tinv * f).map(wrap)).collect();
    let n = base.natoms().max(1) as f64;
    let ls = (lattice.determinant().abs() / n).cbrt();
    let lattice = if opt.scale { lattice / ls } else { lattice };
    let mut order: Vec<usize> = (0..base.natoms()).collect();
    order.sort_by_key(|&i| base.species[i]);
    let frac: Vec<Vector3<f64>> = order.iter().map(|&i| frac[i]).collect();
    let species: Vec<i32> = order.iter().map(|&i| base.species[i]).collect();
    let prepared = assemble(lattice, frac, species, if opt.scale { 1.0 } else { ls });
    Reduced { prepared, basis, order }
}

/// Build a `Prepared` from a reduced (and possibly scaled) cell whose sites are sorted by
/// species: species groups, composition key, minima and the lattice-vector cache.
pub fn assemble(lattice: Matrix3<f64>, frac: Vec<Vector3<f64>>, species: Vec<i32>, length_scale: f64) -> Prepared {
    debug_assert!(species.windows(2).all(|w| w[0] <= w[1]));
    let mut groups = Vec::new();
    let mut s = 0;
    while s < species.len() {
        let mut e = s;
        while e < species.len() && species[e] == species[s] {
            e += 1;
        }
        groups.push((species[s], s, e));
        s = e;
    }
    let key = groups.iter().map(|&(z, s, e)| (z, (e - s) as u32)).collect();
    let mut minima = [lattice.column(0).norm(), lattice.column(1).norm(), lattice.column(2).norm()];
    minima.sort_by(|a, b| a.total_cmp(b));
    let points_radius = POINTS_RADIUS * minima[2];
    let (points, points_radius) = match lattice_points(&lattice, points_radius) {
        Some(p) => (p, points_radius),
        None => (Vec::new(), 0.0),
    };
    Prepared {
        lattice,
        frac,
        species,
        groups,
        key,
        length_scale,
        minima,
        points,
        points_radius,
        symmetry: std::sync::OnceLock::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    const OPT: PrepOptions = PrepOptions::DEFAULT;

    #[test]
    fn supercell_factor_and_formula_unit() {
        let (small, big): (Key, Key) = (vec![(3, 2), (8, 1)], vec![(3, 8), (8, 4)]);
        assert_eq!(supercell_factor(&big, &small), Some(4));
        assert_eq!(supercell_factor(&small, &small), Some(1));
        assert_eq!(supercell_factor(&small, &big), None);
        assert_eq!(supercell_factor(&vec![(3, 8), (8, 3)], &small), None);
        assert_eq!(supercell_factor(&vec![(3, 4), (9, 2)], &small), None);
        assert_eq!(supercell_factor(&vec![], &small), None);
        assert_eq!(formula_unit(&big), small);
        assert_eq!(formula_unit(&vec![(1, 6), (8, 4)]), vec![(1, 3), (8, 2)]);
        assert_eq!(formula_unit(&vec![]), vec![]);
    }

    #[test]
    fn ignore_species_reduces_the_framework() {
        let opt = PrepOptions { ignore_species: true, ..OPT };
        // Rock salt without species is simple cubic with half the edge: one atom per cell.
        let p = prepare(&rocksalt(), &opt);
        assert_eq!(p.key, vec![(FRAMEWORK_SPECIES, 1)]);
        assert_eq!(prepare(&rocksalt(), &OPT).key, vec![(11, 1), (17, 1)]);
        // Zinc blende without species is diamond: two atoms, a different framework.
        assert_eq!(prepare(&zincblende(), &opt).key, vec![(FRAMEWORK_SPECIES, 2)]);
    }

    #[test]
    fn prepare_reduces_scales_and_sorts() {
        let p = prepare(&rocksalt(), &OPT);
        assert_eq!(p.frac.len(), 2);
        assert_eq!(p.key, vec![(11, 1), (17, 1)]);
        assert_eq!(p.groups, vec![(11, 0, 1), (17, 1, 2)]);
        assert!((p.lattice.determinant().abs() - 2.0).abs() < 1e-9, "volume per atom must be 1");
        assert_eq!(p.length_scale, 1.0);
        assert!(p.frac.iter().all(|f| f.iter().all(|&e| (0.0..1.0).contains(&e))));
        assert!(moyo::base::Lattice { basis: p.lattice }.is_niggli_reduced());
    }

    #[test]
    fn prepare_without_primitive_or_scale_keeps_cell() {
        let x = rocksalt();
        let p = prepare(&x, &PrepOptions { primitive: false, scale: false, ..PrepOptions::DEFAULT });
        assert_eq!(p.frac.len(), 8);
        assert_eq!(p.key, vec![(11, 4), (17, 4)]);
        let v = x.lattice.determinant().abs();
        assert!((p.lattice.determinant().abs() - v).abs() < 1e-9);
        assert!((p.length_scale - (v / 8.0).cbrt()).abs() < 1e-12);
    }

    #[test]
    fn prepare_is_invariant_to_representation() {
        let mut rng = Rng(11);
        let x = rocksalt();
        let p0 = prepare(&x, &OPT);
        for k in 0..3 {
            let p = prepare(&disguise(&x, &unimodular(k), &mut rng, 0.0), &OPT);
            assert_eq!(p.key, p0.key);
            assert!((p.lattice.determinant().abs() - p0.lattice.determinant().abs()).abs() < 1e-9);
        }
    }

    #[test]
    fn auto_symprec_scales_with_stol_and_density() {
        let x = rocksalt(); // V/N = 5.64^3 / 8
        let auto = OPT.symprec_for(&x);
        assert!((auto - 0.5 * 0.3 * (5.64f64.powi(3) / 8.0).cbrt()).abs() < 1e-12);
        assert_eq!(PrepOptions { symprec: Some(0.01), ..OPT }.symprec_for(&x), 0.01);
    }

    #[test]
    fn noisy_conventional_cell_still_reduces_with_auto_symprec() {
        let mut rng = Rng(23);
        let noisy = disguise(&rocksalt(), &unimodular(1), &mut rng, 0.05);
        assert_eq!(prepare(&noisy, &OPT).key, vec![(11, 1), (17, 1)]);
        // a fixed tolerance below the noise level leaves it unreduced
        assert_eq!(prepare(&noisy, &PrepOptions { symprec: Some(0.05), ..OPT }).key, vec![(11, 4), (17, 4)]);
    }

    #[test]
    fn moyo_fallback_finds_same_primitive_cell() {
        let x = rocksalt();
        let p = primitive_cell_moyo(&x, 0.1).expect("moyo primitive");
        assert_eq!(p.natoms(), 2);
        assert!((p.lattice.determinant().abs() - x.lattice.determinant().abs() / 4.0).abs() < 1e-6);
        let mut sp = p.species.clone();
        sp.sort();
        assert_eq!(sp, vec![11, 17]);
    }

    #[test]
    fn moyo_fallback_declines_primitive_input() {
        let mut rng = Rng(5);
        assert!(primitive_cell_moyo(&random_xtal(&mut rng, 4), 0.1).is_none());
    }

    #[test]
    fn single_atom_and_empty_structures_prepare() {
        let one = Xtal::from_rows([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]], vec![[0.2, 0.2, 0.2]], vec![29]);
        let p = prepare(&one, &OPT);
        assert_eq!(p.key, vec![(29, 1)]);
        let empty = Xtal::from_rows([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]], vec![], vec![]);
        let p = prepare(&empty, &OPT);
        assert!(p.key.is_empty() && p.groups.is_empty());
    }
}

