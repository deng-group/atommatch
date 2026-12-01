//! Structure container and the per-structure preprocessing done once before matching.

use moyo::base::{AngleTolerance, Cell, Lattice};
use moyo::data::Setting;
use moyo::MoyoDataset;
use nalgebra::{Matrix3, Vector3};

/// A periodic crystal. `lattice` columns are the lattice vectors (Å).
#[derive(Clone, Debug)]
pub struct Xtal {
    pub lattice: Matrix3<f64>,
    pub frac: Vec<Vector3<f64>>,
    pub species: Vec<i32>,
}

impl Xtal {
    /// `rows`: lattice vectors as rows, like pymatgen/ASE.
    pub fn from_rows(rows: [[f64; 3]; 3], frac: Vec<[f64; 3]>, species: Vec<i32>) -> Self {
        let lattice = Matrix3::from_columns(&[
            Vector3::from(rows[0]),
            Vector3::from(rows[1]),
            Vector3::from(rows[2]),
        ]);
        Self { lattice, frac: frac.into_iter().map(Vector3::from).collect(), species }
    }

    pub fn natoms(&self) -> usize {
        self.species.len()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PrepOptions {
    pub primitive: bool,
    pub scale: bool,
    pub symprec: f64,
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
    pub key: Vec<(i32, u32)>,
    /// Length scale used for distances: (V / N)^(1/3) of the prepared cell (1.0 if scaled).
    pub length_scale: f64,
}

#[inline]
pub fn wrap(x: f64) -> f64 {
    x - x.floor()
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
    if nprim == 0 || nprim >= x.natoms() || x.natoms() % nprim != 0 {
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

fn primitive_cell(x: &Xtal, symprec: f64) -> Option<Xtal> {
    match crate::primitive::find(x, symprec) {
        crate::primitive::Primitive::Reduced(p) => Some(p),
        crate::primitive::Primitive::AlreadyPrimitive => None,
        crate::primitive::Primitive::Failed => primitive_cell_moyo(x, symprec),
    }
}

pub fn prepare(x: &Xtal, opt: &PrepOptions) -> Prepared {
    let base = if opt.primitive && x.natoms() > 1 {
        primitive_cell(x, opt.symprec).unwrap_or_else(|| x.clone())
    } else {
        x.clone()
    };
    // Niggli reduction (falls back to the raw lattice on failure).
    let (lattice, frac) = match (Lattice { basis: base.lattice }).niggli_reduce() {
        Ok((red, t)) => {
            let tf = t.map(|e| e as f64);
            match tf.try_inverse() {
                Some(tinv) => (red.basis, base.frac.iter().map(|f| (tinv * f).map(wrap)).collect()),
                None => (base.lattice, base.frac.iter().map(|f| f.map(wrap)).collect()),
            }
        }
        Err(_) => (base.lattice, base.frac.iter().map(|f| f.map(wrap)).collect::<Vec<_>>()),
    };
    let n = base.natoms().max(1) as f64;
    let vol = lattice.determinant().abs();
    let ls = (vol / n).cbrt();
    let lattice = if opt.scale { lattice / ls } else { lattice };

    // Sort sites by species.
    let mut idx: Vec<usize> = (0..base.natoms()).collect();
    idx.sort_by_key(|&i| base.species[i]);
    let frac: Vec<Vector3<f64>> = idx.iter().map(|&i| frac[i]).collect();
    let species: Vec<i32> = idx.iter().map(|&i| base.species[i]).collect();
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
    Prepared {
        lattice,
        frac,
        species,
        groups,
        key,
        length_scale: if opt.scale { 1.0 } else { ls },
    }
}
