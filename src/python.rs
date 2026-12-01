use crate::batch::{self, Index};
use crate::matcher::{match_prepared, MatchParams};
use crate::structure::{prepare, PrepOptions, Prepared, Xtal};
use nalgebra::{Matrix3, Vector3};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

type RawStruct<'py> = (PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, f64>, PyReadonlyArray1<'py, i32>);

fn to_xtal(s: &RawStruct) -> PyResult<Xtal> {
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

#[pyclass(module = "xtalmatch._core", frozen)]
pub struct CoreMatcher {
    params: MatchParams,
    prep: PrepOptions,
}

impl CoreMatcher {
    fn prepare_many(&self, py: Python<'_>, structs: Vec<RawStruct>) -> PyResult<Vec<Prepared>> {
        let xs: Vec<Xtal> = structs.iter().map(to_xtal).collect::<PyResult<_>>()?;
        let opt = self.prep;
        Ok(py.detach(|| xs.par_iter().map(|x| prepare(x, &opt)).collect()))
    }
}

#[pymethods]
impl CoreMatcher {
    #[new]
    #[pyo3(signature = (ltol=0.2, stol=0.3, angle_tol=5.0, primitive_cell=true, scale=true, symprec=0.1))]
    fn new(ltol: f64, stol: f64, angle_tol: f64, primitive_cell: bool, scale: bool, symprec: f64) -> Self {
        Self {
            params: MatchParams { ltol, stol, angle_tol },
            prep: PrepOptions { primitive: primitive_cell, scale, symprec },
        }
    }

    /// Returns (rms, max_dist) normalised by (V/N)^(1/3), or None if no match.
    #[pyo3(signature = (a, b, early_exit=false))]
    fn rms_dist(&self, py: Python<'_>, a: RawStruct, b: RawStruct, early_exit: bool) -> PyResult<Option<(f64, f64)>> {
        let (xa, xb) = (to_xtal(&a)?, to_xtal(&b)?);
        let (params, opt) = (self.params, self.prep);
        Ok(py.detach(|| {
            let (pa, pb) = (prepare(&xa, &opt), prepare(&xb, &opt));
            match_prepared(&pa, &pb, &params, early_exit).map(|r| (r.rms, r.max_dist))
        }))
    }

    fn fit(&self, py: Python<'_>, a: RawStruct, b: RawStruct) -> PyResult<bool> {
        Ok(self.rms_dist(py, a, b, true)?.is_some())
    }

    /// Group labels: index of each structure's group representative.
    fn group(&self, py: Python<'_>, structs: Vec<RawStruct>) -> PyResult<Vec<usize>> {
        let preps = self.prepare_many(py, structs)?;
        let params = self.params;
        Ok(py.detach(|| batch::group(&preps, &params)))
    }
}

#[pyclass(module = "xtalmatch._core")]
pub struct CoreIndex {
    matcher: Py<CoreMatcher>,
    index: Index,
}

#[pymethods]
impl CoreIndex {
    #[new]
    fn new(matcher: Py<CoreMatcher>) -> Self {
        Self { matcher, index: Index::default() }
    }

    fn add(&mut self, py: Python<'_>, structs: Vec<RawStruct>) -> PyResult<()> {
        let preps = self.matcher.get().prepare_many(py, structs)?;
        self.index.add(preps);
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.index.preps.len()
    }

    /// Indices of all stored structures matching `s`.
    fn query(&self, py: Python<'_>, s: RawStruct) -> PyResult<Vec<usize>> {
        let m = self.matcher.get();
        let x = to_xtal(&s)?;
        let (opt, params) = (m.prep, m.params);
        let index = &self.index;
        Ok(py.detach(|| index.query(&prepare(&x, &opt), &params)))
    }

    /// Lowest index of a stored structure matching each query structure (None if new).
    fn query_first_many(&self, py: Python<'_>, structs: Vec<RawStruct>) -> PyResult<Vec<Option<usize>>> {
        let m = self.matcher.get();
        let preps = m.prepare_many(py, structs)?;
        let params = m.params;
        let index = &self.index;
        Ok(py.detach(|| preps.par_iter().map(|q| index.query_first(q, &params)).collect()))
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CoreMatcher>()?;
    m.add_class::<CoreIndex>()?;
    Ok(())
}
