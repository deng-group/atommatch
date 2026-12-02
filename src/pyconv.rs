//! Python glue shared by the bindings: argument conversion, error mapping and small
//! helpers. No algorithmic logic.

use crate::ablation::Disabled;
use crate::molecule::Molecule;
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

