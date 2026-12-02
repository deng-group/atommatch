//! The crystal container shared by every module, with no dependencies inside the crate.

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

/// Fractional coordinate mapped into [0, 1).
#[inline]
pub fn wrap(x: f64) -> f64 {
    x - x.floor()
}

/// Integer lattice shifts with every component in `-r..=r`, last axis fastest.
pub fn shifts(r: i32) -> impl Iterator<Item = Vector3<f64>> {
    let w = 2 * r + 1;
    (0..w * w * w).map(move |c| Vector3::new((c / (w * w) - r) as f64, (c / w % w - r) as f64, (c % w - r) as f64))
}

/// Inverse of a unimodular integer matrix; None if `m` is not unimodular.
pub fn integer_inverse(m: &Matrix3<i32>) -> Option<Matrix3<i32>> {
    let inv = m.map(f64::from).try_inverse()?;
    let rounded = inv.map(f64::round);
    ((inv - rounded).abs().max() < 1e-9).then(|| rounded.map(|e| e as i32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_rows_stores_vectors_as_columns() {
        let x = Xtal::from_rows([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]], vec![[0.1, 0.2, 0.3]], vec![1]);
        assert_eq!(x.lattice.column(0).as_slice(), &[1.0, 2.0, 3.0]);
        assert_eq!(x.lattice.column(2).as_slice(), &[7.0, 8.0, 10.0]);
        assert_eq!(x.natoms(), 1);
    }

    #[test]
    fn wrap_maps_into_unit_interval() {
        for v in [-2.25, -1.0, -0.0, 0.0, 0.3, 1.0, 3.75] {
            let w = wrap(v);
            assert!((0.0..1.0).contains(&w), "{v} -> {w}");
            assert!(((v - w) - (v - w).round()).abs() < 1e-12);
        }
    }

    #[test]
    fn shifts_cover_the_cube_in_order() {
        let s: Vec<_> = shifts(1).collect();
        assert_eq!(s.len(), 27);
        assert_eq!(s[0], Vector3::new(-1.0, -1.0, -1.0));
        assert_eq!(s[1], Vector3::new(-1.0, -1.0, 0.0));
        assert_eq!(s[13], Vector3::zeros());
        assert_eq!(s[26], Vector3::new(1.0, 1.0, 1.0));
    }
}
