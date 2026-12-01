use crate::batch::{self, Index};
use crate::matcher::{match_prepared, MatchParams};
use crate::molecule::{fit_mol, match_mol, prepare_mol, MolParams, Molecule, PreparedMol};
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

#[pyclass(module = "atommatch._core", frozen)]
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
    #[pyo3(signature = (ltol=0.2, stol=0.3, angle_tol=5.0, primitive_cell=true, scale=true, symprec=None))]
    fn new(ltol: f64, stol: f64, angle_tol: f64, primitive_cell: bool, scale: bool, symprec: Option<f64>) -> Self {
        Self {
            params: MatchParams { ltol, stol, angle_tol },
            prep: PrepOptions { primitive: primitive_cell, scale, symprec, stol },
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
        Ok(py.detach(|| batch::group(&preps, |r, i| match_prepared(r, i, &params, true).is_some())))
    }
}

#[pyclass(module = "atommatch._core")]
pub struct CoreIndex {
    matcher: Py<CoreMatcher>,
    index: Index<Prepared>,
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
        self.index.items.len()
    }

    /// Indices of all stored structures matching `s`.
    fn query(&self, py: Python<'_>, s: RawStruct) -> PyResult<Vec<usize>> {
        let m = self.matcher.get();
        let x = to_xtal(&s)?;
        let (opt, params) = (m.prep, m.params);
        let index = &self.index;
        Ok(py.detach(|| index.query(&prepare(&x, &opt), |s, q| match_prepared(s, q, &params, true).is_some())))
    }

    /// Lowest index of a stored structure matching each query structure (None if new).
    fn query_first_many(&self, py: Python<'_>, structs: Vec<RawStruct>) -> PyResult<Vec<Option<usize>>> {
        let m = self.matcher.get();
        let preps = m.prepare_many(py, structs)?;
        let params = m.params;
        let index = &self.index;
        Ok(py.detach(|| {
            preps.par_iter().map(|q| index.query_first(q, |s, q| match_prepared(s, q, &params, true).is_some())).collect()
        }))
    }
}

// ---------------------------------------------------------------- molecules

type RawMol<'py> = (PyReadonlyArray2<'py, f64>, PyReadonlyArray1<'py, i32>);

fn to_mol(s: &RawMol) -> PyResult<Molecule> {
    let pos = s.0.as_array();
    let num = s.1.as_array();
    if pos.ncols() != 3 || pos.nrows() != num.len() {
        return Err(PyValueError::new_err("positions must be Nx3 with N == len(numbers)"));
    }
    let pos = (0..pos.nrows()).map(|i| Vector3::new(pos[[i, 0]], pos[[i, 1]], pos[[i, 2]])).collect();
    Ok(Molecule { pos, species: num.to_vec() })
}

#[pyclass(module = "atommatch._core", frozen)]
pub struct CoreMolMatcher {
    params: MolParams,
}

impl CoreMolMatcher {
    fn prepare_many(&self, py: Python<'_>, mols: Vec<RawMol>) -> PyResult<Vec<PreparedMol>> {
        let ms: Vec<Molecule> = mols.iter().map(to_mol).collect::<PyResult<_>>()?;
        Ok(py.detach(|| ms.par_iter().map(prepare_mol).collect()))
    }
}

#[pymethods]
impl CoreMolMatcher {
    #[new]
    #[pyo3(signature = (rmsd_tol=0.1, allow_reflection=false))]
    fn new(rmsd_tol: f64, allow_reflection: bool) -> Self {
        Self { params: MolParams { rmsd_tol, allow_reflection } }
    }

    /// Best RMSD in Å, or None if the compositions differ.
    fn rmsd(&self, py: Python<'_>, a: RawMol, b: RawMol) -> PyResult<Option<f64>> {
        let (ma, mb) = (to_mol(&a)?, to_mol(&b)?);
        let params = self.params;
        Ok(py.detach(|| match_mol(&prepare_mol(&ma), &prepare_mol(&mb), &params, false)))
    }

    fn fit(&self, py: Python<'_>, a: RawMol, b: RawMol) -> PyResult<bool> {
        let (ma, mb) = (to_mol(&a)?, to_mol(&b)?);
        let params = self.params;
        Ok(py.detach(|| fit_mol(&prepare_mol(&ma), &prepare_mol(&mb), &params)))
    }

    fn group(&self, py: Python<'_>, mols: Vec<RawMol>) -> PyResult<Vec<usize>> {
        let preps = self.prepare_many(py, mols)?;
        let params = self.params;
        Ok(py.detach(|| batch::group(&preps, |r, i| fit_mol(r, i, &params))))
    }
}

#[pyclass(module = "atommatch._core")]
pub struct CoreMolIndex {
    matcher: Py<CoreMolMatcher>,
    index: Index<PreparedMol>,
}

#[pymethods]
impl CoreMolIndex {
    #[new]
    fn new(matcher: Py<CoreMolMatcher>) -> Self {
        Self { matcher, index: Index::default() }
    }

    fn add(&mut self, py: Python<'_>, mols: Vec<RawMol>) -> PyResult<()> {
        let preps = self.matcher.get().prepare_many(py, mols)?;
        self.index.add(preps);
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.index.items.len()
    }

    fn query(&self, py: Python<'_>, s: RawMol) -> PyResult<Vec<usize>> {
        let params = self.matcher.get().params;
        let q = prepare_mol(&to_mol(&s)?);
        let index = &self.index;
        Ok(py.detach(|| index.query(&q, |s, q| fit_mol(s, q, &params))))
    }

    fn query_first_many(&self, py: Python<'_>, mols: Vec<RawMol>) -> PyResult<Vec<Option<usize>>> {
        let m = self.matcher.get();
        let preps = m.prepare_many(py, mols)?;
        let params = m.params;
        let index = &self.index;
        Ok(py.detach(|| preps.par_iter().map(|q| index.query_first(q, |s, q| fit_mol(s, q, &params))).collect()))
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CoreMatcher>()?;
    m.add_class::<CoreIndex>()?;
    m.add_class::<CoreMolMatcher>()?;
    m.add_class::<CoreMolIndex>()?;
    Ok(())
}
