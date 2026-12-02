use crate::ablation::{self, Disabled};
use crate::batch::{self, Buckets, Index};
use crate::matcher::{match_prepared, MatchParams};
use crate::molecule::{fit_mol, match_mol, prepare_mol, MolParams, Molecule, PreparedMol};
use crate::structure::{prepare, PrepOptions, Prepared};
use crate::transform::transformation;
use crate::xtal::Xtal;
use nalgebra::{Matrix3, Vector3};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use crate::store::{self as fmt, FormatError, Header, Reader, Writer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};
use std::path::PathBuf;

fn format_err(e: FormatError) -> PyErr {
    PyValueError::new_err(e.0)
}

/// `(module_function, (bytes,))`, the pickle protocol's `__reduce__` result.
fn reduce<'py>(py: Python<'py>, loader: &str, bytes: Vec<u8>) -> PyResult<Bound<'py, PyTuple>> {
    let f = py.import("atommatch._core")?.getattr(loader)?;
    let args = PyTuple::new(py, [PyBytes::new(py, &bytes)])?;
    PyTuple::new(py, [f.into_any(), args.into_any()])
}

fn read_file(py: Python<'_>, path: &PathBuf) -> PyResult<Vec<u8>> {
    py.detach(|| std::fs::read(path)).map_err(PyErr::from)
}
use rayon::prelude::*;
use std::sync::Arc;

// ---------------------------------------------------------------- crystals: inputs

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

/// A crystal prepared once (primitive cell, Niggli reduction, scaling, cached lattice
/// vectors) for reuse in many comparisons. Created by `Matcher.prepare`.
#[pyclass(module = "atommatch._core", name = "PreparedStructure", frozen)]
pub struct PyPrepared {
    inner: Arc<Prepared>,
    opts: PrepOptions,
}

#[pymethods]
impl PyPrepared {
    /// Number of sites in the prepared (primitive) cell.
    fn __len__(&self) -> usize {
        self.inner.frac.len()
    }

    /// Composition of the prepared cell as ``[(Z, count), ...]``.
    #[getter]
    fn composition(&self) -> Vec<(i32, u32)> {
        self.inner.key.clone()
    }

    fn __repr__(&self) -> String {
        format!("PreparedStructure(sites={}, composition={:?})", self.inner.frac.len(), self.inner.key)
    }

    /// Pickle support: the preparation options and the prepared cell.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let mut w = Writer::default();
        fmt::write_options(&mut w, &self.opts);
        fmt::write_prepared(&mut w, &self.inner);
        reduce(py, "_load_prepared_structure", w.0)
    }
}

#[pyfunction]
fn _load_prepared_structure(data: &[u8]) -> PyResult<PyPrepared> {
    let mut r = Reader::new(data);
    let opts = fmt::read_options(&mut r).map_err(format_err)?;
    let p = fmt::read_prepared(&mut r).map_err(format_err)?;
    r.finish().map_err(format_err)?;
    Ok(PyPrepared { inner: Arc::new(p), opts })
}

/// A structure argument: raw arrays or an already prepared handle.
#[derive(FromPyObject)]
enum XIn<'py> {
    Prep(Bound<'py, PyPrepared>),
    Raw(RawStruct<'py>),
}

enum Pending {
    Done(Arc<Prepared>),
    Todo(Xtal),
}

#[pyclass(module = "atommatch._core", frozen)]
pub struct CoreMatcher {
    params: MatchParams,
    prep: PrepOptions,
}

impl CoreMatcher {
    /// Prepare raw inputs (in parallel, without the GIL) and pass handles through.
    fn resolve(&self, py: Python<'_>, items: Vec<XIn>) -> PyResult<Vec<Arc<Prepared>>> {
        let mut pending = Vec::with_capacity(items.len());
        for it in items {
            pending.push(match it {
                XIn::Prep(h) => {
                    let h = h.get();
                    if h.opts != self.prep {
                        return Err(PyValueError::new_err(
                            "PreparedStructure was made by a Matcher with different primitive_cell/scale/symprec/stol/ignore_species",
                        ));
                    }
                    Pending::Done(h.inner.clone())
                }
                XIn::Raw(r) => Pending::Todo(to_xtal(&r)?),
            });
        }
        let opt = self.prep;
        Ok(py.detach(|| {
            pending
                .into_par_iter()
                .map(|p| match p {
                    Pending::Done(a) => a,
                    Pending::Todo(x) => Arc::new(prepare(&x, &opt)),
                })
                .collect()
        }))
    }

    fn resolve_one(&self, py: Python<'_>, item: XIn) -> PyResult<Arc<Prepared>> {
        Ok(self.resolve(py, vec![item])?.pop().unwrap())
    }
}

/// Supercell matrix (rows), translation, rotation, mapping, rms, max_dist.
type TransformOut = ([[i32; 3]; 3], [f64; 3], [[f64; 3]; 3], Vec<usize>, f64, f64);

/// Which structures a crystal matcher compares at all.
fn buckets(p: &MatchParams) -> Buckets {
    if p.attempt_supercell {
        Buckets::FormulaUnit
    } else {
        Buckets::Composition
    }
}

fn disabled_from(names: &[String]) -> PyResult<Disabled> {
    Disabled::from_names(names).map_err(PyValueError::new_err)
}

/// Names of the ablation switches; empty unless built with the `ablation` feature.
#[pyfunction]
fn _ablation_switches() -> Vec<&'static str> {
    if cfg!(feature = "ablation") {
        ablation::NAMES.iter().map(|n| n.0).collect()
    } else {
        Vec::new()
    }
}

/// All pairs (i, j) of `a` x `b` evaluated in parallel, row-major.
fn pairwise<T: Sync, R: Send, F: Fn(&T, &T) -> R + Sync>(a: &[T], b: &[T], f: F) -> Vec<R> {
    let m = b.len();
    (0..a.len() * m).into_par_iter().map(|k| f(&a[k / m], &b[k % m])).collect()
}

#[pymethods]
impl CoreMatcher {
    #[new]
    #[pyo3(signature = (ltol=0.2, stol=0.3, angle_tol=5.0, primitive_cell=true, scale=true, symprec=None, ignore_species=false, attempt_supercell=false, disable=Vec::new()))]
    #[allow(clippy::too_many_arguments, reason = "one argument per keyword of the Python constructor")]
    fn new(
        ltol: f64,
        stol: f64,
        angle_tol: f64,
        primitive_cell: bool,
        scale: bool,
        symprec: Option<f64>,
        ignore_species: bool,
        attempt_supercell: bool,
        disable: Vec<String>,
    ) -> PyResult<Self> {
        let disabled = disabled_from(&disable)?;
        Ok(Self {
            params: MatchParams { ltol, stol, angle_tol, attempt_supercell, disabled },
            prep: PrepOptions { primitive: primitive_cell, scale, symprec, stol, ignore_species, disabled },
        })
    }

    /// Prepare structures once for repeated comparisons.
    fn prepare(&self, py: Python<'_>, structs: Vec<XIn>) -> PyResult<Vec<PyPrepared>> {
        let opts = self.prep;
        Ok(self.resolve(py, structs)?.into_iter().map(|inner| PyPrepared { inner, opts }).collect())
    }

    /// Returns (rms, max_dist) normalised by (V/N)^(1/3), or None if no match.
    #[pyo3(signature = (a, b, early_exit=false))]
    fn rms_dist(&self, py: Python<'_>, a: XIn, b: XIn, early_exit: bool) -> PyResult<Option<(f64, f64)>> {
        let (pa, pb) = (self.resolve_one(py, a)?, self.resolve_one(py, b)?);
        let params = self.params;
        Ok(py.detach(|| match_prepared(&pa, &pb, &params, early_exit).map(|r| (r.rms, r.max_dist))))
    }

    fn fit(&self, py: Python<'_>, a: XIn, b: XIn) -> PyResult<bool> {
        Ok(self.rms_dist(py, a, b, true)?.is_some())
    }

    /// Row-major flat array: fit(a[i], b[j]).
    fn fit_matrix<'py>(&self, py: Python<'py>, a: Vec<XIn>, b: Vec<XIn>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let (pa, pb) = (self.resolve(py, a)?, self.resolve(py, b)?);
        let params = self.params;
        let out = py.detach(|| pairwise(&pa, &pb, |x, y| match_prepared(x, y, &params, true).is_some()));
        Ok(PyArray1::from_vec(py, out))
    }

    /// Row-major flat array: best rms of a[i] vs b[j], NaN where they do not match.
    fn rms_matrix<'py>(&self, py: Python<'py>, a: Vec<XIn>, b: Vec<XIn>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (pa, pb) = (self.resolve(py, a)?, self.resolve(py, b)?);
        let params = self.params;
        let out = py.detach(|| pairwise(&pa, &pb, |x, y| match_prepared(x, y, &params, false).map_or(f64::NAN, |r| r.rms)));
        Ok(PyArray1::from_vec(py, out))
    }

    /// How `b` maps onto `a` (raw structures, `a` at least as large): supercell matrix
    /// (rows), translation, rotation, mapping, rms and max_dist; None if no match.
    fn transformation(&self, py: Python<'_>, a: RawStruct, b: RawStruct) -> PyResult<Option<TransformOut>> {
        let (xa, xb) = (to_xtal(&a)?, to_xtal(&b)?);
        if xa.natoms() < xb.natoms() {
            return Err(PyValueError::new_err("the first structure must have at least as many sites as the second"));
        }
        let (opt, params) = (self.prep, self.params);
        let tr = py.detach(|| transformation(&xa, &xb, &opt, &params));
        Ok(tr.map(|t| {
            let s = t.supercell.transpose(); // rows convention: S @ lattice rows
            let r = t.rotation;
            (
                std::array::from_fn(|i| std::array::from_fn(|j| s[(i, j)])),
                [t.translation.x, t.translation.y, t.translation.z],
                std::array::from_fn(|i| std::array::from_fn(|j| r[(i, j)])),
                t.mapping,
                t.result.rms,
                t.result.max_dist,
            )
        }))
    }

    /// Group labels: index of each structure's group representative.
    fn group(&self, py: Python<'_>, structs: Vec<XIn>) -> PyResult<Vec<usize>> {
        let preps = self.resolve(py, structs)?;
        let params = self.params;
        Ok(py.detach(|| batch::group(&preps, buckets(&params), |r, i| match_prepared(r, i, &params, true).is_some())))
    }
}

#[pyclass(module = "atommatch._core")]
pub struct CoreIndex {
    matcher: Py<CoreMatcher>,
    index: Index<Arc<Prepared>>,
}

#[pymethods]
impl CoreIndex {
    #[new]
    fn new(matcher: Py<CoreMatcher>) -> Self {
        let index = Index::new(buckets(&matcher.get().params));
        Self { matcher, index }
    }

    fn add(&mut self, py: Python<'_>, structs: Vec<XIn>) -> PyResult<()> {
        let preps = self.matcher.get().resolve(py, structs)?;
        self.index.add(preps);
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.index.items.len()
    }

    /// Indices of all stored structures matching `s`.
    fn query(&self, py: Python<'_>, s: XIn) -> PyResult<Vec<usize>> {
        let m = self.matcher.get();
        let q = m.resolve_one(py, s)?;
        let params = m.params;
        let index = &self.index;
        Ok(py.detach(|| index.query(&q, |s, q| match_prepared(s, q, &params, true).is_some())))
    }

    /// Lowest index of a stored structure matching each query structure (None if new).
    fn query_first_many(&self, py: Python<'_>, structs: Vec<XIn>) -> PyResult<Vec<Option<usize>>> {
        let m = self.matcher.get();
        let preps = m.resolve(py, structs)?;
        let params = m.params;
        let index = &self.index;
        Ok(py.detach(|| {
            preps.par_iter().map(|q| index.query_first(q, |s, q| match_prepared(s, q, &params, true).is_some())).collect()
        }))
    }

    /// Write the prepared structures and the matcher settings to `path`.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        let m = self.matcher.get();
        let bytes = fmt::write_crystal_index(&self.index.items, &m.prep, &m.params);
        py.detach(|| std::fs::write(&path, bytes)).map_err(PyErr::from)
    }

    /// Load an index saved by `save`. `matcher` must prepare structures the same way.
    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf, matcher: Py<CoreMatcher>) -> PyResult<Self> {
        let data = read_file(py, &path)?;
        let mut r = Reader::new(&data);
        let opt = match fmt::read_header(&mut r).map_err(format_err)? {
            Header::Crystal { opt, .. } => opt,
            Header::Molecule { .. } => return Err(PyValueError::new_err("this is a molecule index; load it with a MoleculeMatcher")),
        };
        if opt != matcher.get().prep {
            return Err(PyValueError::new_err(format!(
                "index was saved with different preparation options ({opt:?}); use a Matcher with the same primitive_cell, scale, symprec, stol and ignore_species"
            )));
        }
        let items = py.detach(|| fmt::read_items(&mut r, fmt::read_prepared)).map_err(format_err)?;
        let mut idx = Self::new(matcher);
        idx.index.add(items.into_iter().map(Arc::new).collect());
        Ok(idx)
    }
}

/// Kind and matcher settings stored in an index file: `("crystal", {...})` or
/// `("molecule", {...})`, with keyword arguments for the matcher constructor.
#[pyfunction]
fn _index_header<'py>(py: Python<'py>, path: PathBuf) -> PyResult<(&'static str, Bound<'py, PyDict>)> {
    let data = read_file(py, &path)?;
    let d = PyDict::new(py);
    match fmt::read_header(&mut Reader::new(&data)).map_err(format_err)? {
        Header::Crystal { opt, params } => {
            d.set_item("ltol", params.ltol)?;
            d.set_item("stol", params.stol)?;
            d.set_item("angle_tol", params.angle_tol)?;
            d.set_item("primitive_cell", opt.primitive)?;
            d.set_item("scale", opt.scale)?;
            d.set_item("symprec", opt.symprec)?;
            d.set_item("ignore_species", opt.ignore_species)?;
            d.set_item("attempt_supercell", params.attempt_supercell)?;
            Ok(("crystal", d))
        }
        Header::Molecule { params } => {
            d.set_item("rmsd_tol", params.rmsd_tol)?;
            d.set_item("allow_reflection", params.allow_reflection)?;
            Ok(("molecule", d))
        }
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

/// A molecule prepared once (centred, sorted, bounds precomputed). Created by
/// `MoleculeMatcher.prepare`; preparation does not depend on the tolerances.
#[pyclass(module = "atommatch._core", name = "PreparedMolecule", frozen)]
pub struct PyPreparedMol {
    inner: Arc<PreparedMol>,
}

#[pymethods]
impl PyPreparedMol {
    fn __len__(&self) -> usize {
        self.inner.pos.len()
    }

    #[getter]
    fn composition(&self) -> Vec<(i32, u32)> {
        self.inner.key.clone()
    }

    fn __repr__(&self) -> String {
        format!("PreparedMolecule(atoms={}, composition={:?})", self.inner.pos.len(), self.inner.key)
    }

    /// Pickle support.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let mut w = Writer::default();
        fmt::write_mol(&mut w, &self.inner);
        reduce(py, "_load_prepared_molecule", w.0)
    }
}

#[pyfunction]
fn _load_prepared_molecule(data: &[u8]) -> PyResult<PyPreparedMol> {
    let mut r = Reader::new(data);
    let p = fmt::read_mol(&mut r).map_err(format_err)?;
    r.finish().map_err(format_err)?;
    Ok(PyPreparedMol { inner: Arc::new(p) })
}

#[derive(FromPyObject)]
enum MIn<'py> {
    Prep(Bound<'py, PyPreparedMol>),
    Raw(RawMol<'py>),
}

enum PendingMol {
    Done(Arc<PreparedMol>),
    Todo(Molecule),
}

fn resolve_mols(py: Python<'_>, items: Vec<MIn>) -> PyResult<Vec<Arc<PreparedMol>>> {
    let mut pending = Vec::with_capacity(items.len());
    for it in items {
        pending.push(match it {
            MIn::Prep(h) => PendingMol::Done(h.get().inner.clone()),
            MIn::Raw(r) => PendingMol::Todo(to_mol(&r)?),
        });
    }
    Ok(py.detach(|| {
        pending
            .into_par_iter()
            .map(|p| match p {
                PendingMol::Done(a) => a,
                PendingMol::Todo(m) => Arc::new(prepare_mol(&m)),
            })
            .collect()
    }))
}

fn resolve_mol(py: Python<'_>, item: MIn) -> PyResult<Arc<PreparedMol>> {
    Ok(resolve_mols(py, vec![item])?.pop().unwrap())
}

#[pyclass(module = "atommatch._core", frozen)]
pub struct CoreMolMatcher {
    params: MolParams,
}

#[pymethods]
impl CoreMolMatcher {
    #[new]
    #[pyo3(signature = (rmsd_tol=0.1, allow_reflection=false, disable=Vec::new()))]
    fn new(rmsd_tol: f64, allow_reflection: bool, disable: Vec<String>) -> PyResult<Self> {
        Ok(Self { params: MolParams { rmsd_tol, allow_reflection, disabled: disabled_from(&disable)? } })
    }

    fn prepare(&self, py: Python<'_>, mols: Vec<MIn>) -> PyResult<Vec<PyPreparedMol>> {
        Ok(resolve_mols(py, mols)?.into_iter().map(|inner| PyPreparedMol { inner }).collect())
    }

    /// Best RMSD in Å, or None if the compositions differ.
    fn rmsd(&self, py: Python<'_>, a: MIn, b: MIn) -> PyResult<Option<f64>> {
        let (pa, pb) = (resolve_mol(py, a)?, resolve_mol(py, b)?);
        let params = self.params;
        Ok(py.detach(|| match_mol(&pa, &pb, &params, false)))
    }

    fn fit(&self, py: Python<'_>, a: MIn, b: MIn) -> PyResult<bool> {
        let (pa, pb) = (resolve_mol(py, a)?, resolve_mol(py, b)?);
        let params = self.params;
        Ok(py.detach(|| fit_mol(&pa, &pb, &params)))
    }

    fn fit_matrix<'py>(&self, py: Python<'py>, a: Vec<MIn>, b: Vec<MIn>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let (pa, pb) = (resolve_mols(py, a)?, resolve_mols(py, b)?);
        let params = self.params;
        let out = py.detach(|| pairwise(&pa, &pb, |x, y| fit_mol(x, y, &params)));
        Ok(PyArray1::from_vec(py, out))
    }

    /// Row-major flat array of best RMSDs (Å), NaN where compositions differ.
    fn rmsd_matrix<'py>(&self, py: Python<'py>, a: Vec<MIn>, b: Vec<MIn>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (pa, pb) = (resolve_mols(py, a)?, resolve_mols(py, b)?);
        let params = self.params;
        let out = py.detach(|| pairwise(&pa, &pb, |x, y| match_mol(x, y, &params, false).unwrap_or(f64::NAN)));
        Ok(PyArray1::from_vec(py, out))
    }

    fn group(&self, py: Python<'_>, mols: Vec<MIn>) -> PyResult<Vec<usize>> {
        let preps = resolve_mols(py, mols)?;
        let params = self.params;
        Ok(py.detach(|| batch::group(&preps, Buckets::Composition, |r, i| fit_mol(r, i, &params))))
    }
}

#[pyclass(module = "atommatch._core")]
pub struct CoreMolIndex {
    matcher: Py<CoreMolMatcher>,
    index: Index<Arc<PreparedMol>>,
}

#[pymethods]
impl CoreMolIndex {
    #[new]
    fn new(matcher: Py<CoreMolMatcher>) -> Self {
        Self { matcher, index: Index::default() }
    }

    fn add(&mut self, py: Python<'_>, mols: Vec<MIn>) -> PyResult<()> {
        let preps = resolve_mols(py, mols)?;
        self.index.add(preps);
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.index.items.len()
    }

    fn query(&self, py: Python<'_>, s: MIn) -> PyResult<Vec<usize>> {
        let params = self.matcher.get().params;
        let q = resolve_mol(py, s)?;
        let index = &self.index;
        Ok(py.detach(|| index.query(&q, |s, q| fit_mol(s, q, &params))))
    }

    fn query_first_many(&self, py: Python<'_>, mols: Vec<MIn>) -> PyResult<Vec<Option<usize>>> {
        let params = self.matcher.get().params;
        let preps = resolve_mols(py, mols)?;
        let index = &self.index;
        Ok(py.detach(|| preps.par_iter().map(|q| index.query_first(q, |s, q| fit_mol(s, q, &params))).collect()))
    }

    /// Write the prepared molecules and the matcher settings to `path`.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        let bytes = fmt::write_mol_index(&self.index.items, &self.matcher.get().params);
        py.detach(|| std::fs::write(&path, bytes)).map_err(PyErr::from)
    }

    /// Load an index saved by `save`; any `MoleculeMatcher` may be used with it.
    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf, matcher: Py<CoreMolMatcher>) -> PyResult<Self> {
        let data = read_file(py, &path)?;
        let mut r = Reader::new(&data);
        if let Header::Crystal { .. } = fmt::read_header(&mut r).map_err(format_err)? {
            return Err(PyValueError::new_err("this is a crystal index; load it with a Matcher"));
        }
        let items = py.detach(|| fmt::read_items(&mut r, fmt::read_mol)).map_err(format_err)?;
        let mut idx = Self::new(matcher);
        idx.index.add(items.into_iter().map(Arc::new).collect());
        Ok(idx)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CoreMatcher>()?;
    m.add_class::<CoreIndex>()?;
    m.add_class::<PyPrepared>()?;
    m.add_class::<CoreMolMatcher>()?;
    m.add_class::<CoreMolIndex>()?;
    m.add_class::<PyPreparedMol>()?;
    m.add_function(wrap_pyfunction!(_load_prepared_structure, m)?)?;
    m.add_function(wrap_pyfunction!(_load_prepared_molecule, m)?)?;
    m.add_function(wrap_pyfunction!(_index_header, m)?)?;
    m.add_function(wrap_pyfunction!(_ablation_switches, m)?)?;
    Ok(())
}
