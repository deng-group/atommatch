//! Python glue shared by the bindings: argument conversion, error mapping and small
//! helpers. No algorithmic logic.

use crate::ablation::Disabled;
use crate::cluster::ClusterReference;
use crate::defects::{Fixed, Reference};
use crate::molecule::Molecule;
use crate::occupancy::{Occupation, SiteKinds};
use crate::store::FormatError;
use crate::xtal::Xtal;
use nalgebra::{Matrix3, Vector3};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};
use rayon::prelude::*;
use std::path::PathBuf;

pub fn format_err(e: FormatError) -> PyErr {
    PyValueError::new_err(e.0)
}

/// `(module_function, (bytes,))`, the pickle protocol's `__reduce__` result.
pub fn reduce<'py>(py: Python<'py>, loader: &str, bytes: Vec<u8>) -> PyResult<Bound<'py, PyTuple>> {
    let f = py.import("atommatch._core")?.getattr(loader)?;
    let args = PyTuple::new(py, [PyBytes::new(py, &bytes)])?;
    PyTuple::new(py, [f.into_any(), args.into_any()])
}

pub fn read_file(py: Python<'_>, path: &PathBuf) -> PyResult<Vec<u8>> {
    py.detach(|| std::fs::read(path)).map_err(PyErr::from)
}
pub type RawStruct<'py> = (PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, f64>, PyReadonlyArray1<'py, i32>);

pub fn to_xtal(s: &RawStruct) -> PyResult<Xtal> {
    let lat = s.0.as_array();
    let frac = s.1.as_array();
    let num = s.2.as_array();
    if lat.shape() != [3, 3] {
        return Err(PyValueError::new_err("lattice must be 3x3"));
    }
    if frac.ncols() != 3 || frac.nrows() != num.len() {
        return Err(PyValueError::new_err("frac_coords must be Nx3 with N == len(numbers)"));
    }
    let lattice = Matrix3::from_fn(|r, c| lat[[c, r]]); // rows in -> columns
    let frac = (0..frac.nrows()).map(|i| Vector3::new(frac[[i, 0]], frac[[i, 1]], frac[[i, 2]])).collect();
    Ok(Xtal { lattice, frac, species: num.to_vec() })
}

pub fn disabled_from(names: &[String]) -> PyResult<Disabled> {
    Disabled::from_names(names).map_err(PyValueError::new_err)
}

/// All pairs (i, j) of `a` x `b` evaluated in parallel, row-major.
pub fn pairwise<T: Sync, R: Send, F: Fn(&T, &T) -> R + Sync>(a: &[T], b: &[T], f: F) -> Vec<R> {
    let m = b.len();
    (0..a.len() * m).into_par_iter().map(|k| f(&a[k / m], &b[k % m])).collect()
}

pub type RawMol<'py> = (PyReadonlyArray2<'py, f64>, PyReadonlyArray1<'py, i32>);

pub fn to_mol(s: &RawMol) -> PyResult<Molecule> {
    let pos = s.0.as_array();
    let num = s.1.as_array();
    if pos.ncols() != 3 || pos.nrows() != num.len() {
        return Err(PyValueError::new_err("positions must be Nx3 with N == len(numbers)"));
    }
    let pos = (0..pos.nrows()).map(|i| Vector3::new(pos[[i, 0]], pos[[i, 1]], pos[[i, 2]])).collect();
    Ok(Molecule { pos, species: num.to_vec() })
}

/// A reference: its sites as a structure, the elements allowed on each site and whether
/// each site may be empty.
pub type RawReference<'py, S> = (S, Vec<Vec<i32>>, Vec<bool>);

fn site_kinds(n: usize, allowed: Vec<Vec<i32>>, vacancy_ok: Vec<bool>) -> PyResult<SiteKinds> {
    if allowed.len() != n || vacancy_ok.len() != n {
        return Err(PyValueError::new_err("one entry of allowed elements and vacancy flag per reference site"));
    }
    Ok(SiteKinds { allowed, vacancy_ok })
}

pub fn to_reference(r: RawReference<RawStruct>) -> PyResult<Reference> {
    let cell = to_xtal(&r.0)?;
    let kinds = site_kinds(cell.natoms(), r.1, r.2)?;
    Ok(Reference { cell, kinds })
}

pub fn to_cluster_reference(r: RawReference<RawMol>) -> PyResult<ClusterReference> {
    let m = to_mol(&r.0)?;
    let kinds = site_kinds(m.pos.len(), r.1, r.2)?;
    Ok(ClusterReference { pos: m.pos, kinds })
}

/// Supercell matrix (rows) and translation (crystals only), per ideal site its reference
/// site and position, per atom its ideal site and distance.
pub type OccupationOut = (Option<([[i32; 3]; 3], [f64; 3])>, Vec<usize>, Vec<[f64; 3]>, Vec<Option<usize>>, Vec<f64>);

/// `o` for Python; the supercell (columns) is given in the rows convention.
pub fn occupation_out(o: Occupation, frame: Option<(Matrix3<i32>, Vector3<f64>)>) -> OccupationOut {
    let frame = frame.map(|(c, t)| (rows_of(&c), [t.x, t.y, t.z]));
    let pos = o.site_pos.iter().map(|v| [v.x, v.y, v.z]).collect();
    (frame, o.site_ref, pos, o.site_of, o.distance)
}

/// Rows of the transpose of `c`: a supercell matrix in columns, in the rows convention.
fn rows_of(c: &Matrix3<i32>) -> [[i32; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| c[(j, i)]))
}

/// A known supercell (rows convention) and translation from Python.
pub fn to_fixed(supercell: [[i32; 3]; 3], translation: Option<[f64; 3]>) -> Fixed {
    Fixed { supercell: Matrix3::from_fn(|i, j| supercell[j][i]), translation: translation.map(Vector3::from) }
}
