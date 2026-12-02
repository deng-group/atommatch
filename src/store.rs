//! Binary (de)serialisation of prepared structures and molecules, and of whole
//! indexes. Only the prepared cell or coordinates are stored; derived data (groups,
//! minima, lattice-vector cache, radii, singular values) is rebuilt on load, which is
//! cheap compared with preparation and keeps the format small and stable.
//!
//! All numbers are little-endian. Index file layout:
//! `MAGIC`, u32 version, u8 kind (0 crystal, 1 molecule), the matcher's options and
//! tolerances, u64 count, then `count` items.
//!
//! Version 2 (this build; version 1 files are still read): the first options byte holds
//! flags (bit 0 primitive cell, bit 1 ignore species; version 1 stored only bit 0), and
//! crystal headers end with a byte of matching flags (bit 0 attempt supercell).

use crate::ablation::Disabled;
use crate::lattice::MatchParams;
use crate::molecule::{assemble_mol, MolParams, PreparedMol};
use crate::structure::{assemble, PrepOptions, Prepared};
use nalgebra::{Matrix3, Vector3};

pub const MAGIC: &[u8; 8] = b"ATOMMIDX";
pub const VERSION: u32 = 2;
/// Oldest index file version this build reads.
const MIN_VERSION: u32 = 1;
const OPT_PRIMITIVE: u8 = 1;
const OPT_IGNORE_SPECIES: u8 = 2;
const MATCH_ATTEMPT_SUPERCELL: u8 = 1;
pub const KIND_CRYSTAL: u8 = 0;
pub const KIND_MOLECULE: u8 = 1;

/// Upper limit on sites per item, to reject corrupt files before allocating.
const MAX_SITES: usize = 1 << 24;

#[derive(Debug, PartialEq)]
pub struct FormatError(pub String);

impl std::fmt::Display for FormatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn err<T>(msg: &str) -> Result<T, FormatError> {
    Err(FormatError(msg.to_string()))
}

#[derive(Default)]
pub struct Writer(pub Vec<u8>);

impl Writer {
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn f64(&mut self, v: f64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
}

pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], FormatError> {
        if self.buf.len() - self.pos < n {
            return err("unexpected end of data");
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    pub fn u8(&mut self) -> Result<u8, FormatError> {
        Ok(self.take(1)?[0])
    }
    pub fn u32(&mut self) -> Result<u32, FormatError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub fn u64(&mut self) -> Result<u64, FormatError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn i32(&mut self) -> Result<i32, FormatError> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub fn f64(&mut self) -> Result<f64, FormatError> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn finish(&self) -> Result<(), FormatError> {
        if self.pos != self.buf.len() {
            return err("trailing data");
        }
        Ok(())
    }
    fn count(&mut self) -> Result<usize, FormatError> {
        let n = self.u32()? as usize;
        if n > MAX_SITES {
            return err("site count too large");
        }
        Ok(n)
    }
}

pub fn write_options(w: &mut Writer, o: &PrepOptions) {
    w.u8(if o.primitive { OPT_PRIMITIVE } else { 0 } | if o.ignore_species { OPT_IGNORE_SPECIES } else { 0 });
    w.u8(o.scale as u8);
    w.u8(o.symprec.is_some() as u8);
    w.f64(o.symprec.unwrap_or(0.0));
    w.f64(o.stol);
}

pub fn read_options(r: &mut Reader) -> Result<PrepOptions, FormatError> {
    let flags = r.u8()?;
    if flags & !(OPT_PRIMITIVE | OPT_IGNORE_SPECIES) != 0 {
        return err("unknown preparation flags");
    }
    let scale = r.u8()? != 0;
    let has = r.u8()? != 0;
    let symprec = r.f64()?;
    let stol = r.f64()?;
    Ok(PrepOptions {
        primitive: flags & OPT_PRIMITIVE != 0,
        ignore_species: flags & OPT_IGNORE_SPECIES != 0,
        scale,
        symprec: has.then_some(symprec),
        stol,
        ..PrepOptions::DEFAULT
    })
}

pub fn write_prepared(w: &mut Writer, p: &Prepared) {
    for v in p.lattice.iter() {
        w.f64(*v);
    }
    w.f64(p.length_scale);
    w.u32(p.frac.len() as u32);
    for (f, &z) in p.frac.iter().zip(&p.species) {
        w.f64(f.x);
        w.f64(f.y);
        w.f64(f.z);
        w.i32(z);
    }
}

pub fn read_prepared(r: &mut Reader) -> Result<Prepared, FormatError> {
    let mut m = [0.0; 9];
    for v in m.iter_mut() {
        *v = r.f64()?;
    }
    let lattice = Matrix3::from_column_slice(&m);
    let length_scale = r.f64()?;
    let n = r.count()?;
    let mut frac = Vec::with_capacity(n);
    let mut species = Vec::with_capacity(n);
    for _ in 0..n {
        frac.push(Vector3::new(r.f64()?, r.f64()?, r.f64()?));
        species.push(r.i32()?);
    }
    if !species.windows(2).all(|w| w[0] <= w[1]) {
        return err("sites are not sorted by species");
    }
    // The determinant test also rejects NaN.
    let volume = lattice.determinant().abs();
    if volume.is_nan() || volume <= 0.0 || !lattice.iter().all(|v| v.is_finite()) {
        return err("invalid lattice");
    }
    Ok(assemble(lattice, frac, species, length_scale))
}

pub fn write_mol(w: &mut Writer, p: &PreparedMol) {
    w.u32(p.pos.len() as u32);
    for (x, &z) in p.pos.iter().zip(&p.species) {
        w.f64(x.x);
        w.f64(x.y);
        w.f64(x.z);
        w.i32(z);
    }
}

pub fn read_mol(r: &mut Reader) -> Result<PreparedMol, FormatError> {
    let n = r.count()?;
    let mut pos = Vec::with_capacity(n);
    let mut species = Vec::with_capacity(n);
    for _ in 0..n {
        pos.push(Vector3::new(r.f64()?, r.f64()?, r.f64()?));
        species.push(r.i32()?);
    }
    if !species.windows(2).all(|w| w[0] <= w[1]) {
        return err("atoms are not sorted by species");
    }
    // Stored coordinates are already centred and sorted: rebuild without re-centring,
    // so that the loaded item is bit-identical.
    Ok(assemble_mol(pos, species))
}

/// What an index file was saved with: the matcher that built it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Header {
    Crystal { opt: PrepOptions, params: MatchParams },
    Molecule { params: MolParams },
}

pub fn read_header(r: &mut Reader) -> Result<Header, FormatError> {
    if r.take(8)? != MAGIC {
        return err("not an atommatch index file");
    }
    let v = r.u32()?;
    if !(MIN_VERSION..=VERSION).contains(&v) {
        return Err(FormatError(format!("unsupported index file version {v} (this build reads {MIN_VERSION} to {VERSION})")));
    }
    match r.u8()? {
        KIND_CRYSTAL => {
            let opt = read_options(r)?;
            let (ltol, angle_tol) = (r.f64()?, r.f64()?);
            let flags = if v >= 2 { r.u8()? } else { 0 };
            if flags & !MATCH_ATTEMPT_SUPERCELL != 0 {
                return err("unknown matching flags");
            }
            let attempt_supercell = flags & MATCH_ATTEMPT_SUPERCELL != 0;
            let params = MatchParams { ltol, stol: opt.stol, angle_tol, attempt_supercell, ..MatchParams::DEFAULT };
            Ok(Header::Crystal { opt, params })
        }
        KIND_MOLECULE => {
            let rmsd_tol = r.f64()?;
            let allow_reflection = r.u8()? != 0;
            Ok(Header::Molecule { params: MolParams { rmsd_tol, allow_reflection, disabled: Disabled::NONE } })
        }
        _ => err("unknown index kind"),
    }
}

pub fn write_crystal_index<T: AsRef<Prepared>>(items: &[T], opt: &PrepOptions, params: &MatchParams) -> Vec<u8> {
    let mut w = Writer::default();
    w.0.extend_from_slice(MAGIC);
    w.u32(VERSION);
    w.u8(KIND_CRYSTAL);
    write_options(&mut w, opt);
    w.f64(params.ltol);
    w.f64(params.angle_tol);
    w.u8(if params.attempt_supercell { MATCH_ATTEMPT_SUPERCELL } else { 0 });
    w.u64(items.len() as u64);
    for p in items {
        write_prepared(&mut w, p.as_ref());
    }
    w.0
}

pub fn write_mol_index<T: AsRef<PreparedMol>>(items: &[T], params: &MolParams) -> Vec<u8> {
    let mut w = Writer::default();
    w.0.extend_from_slice(MAGIC);
    w.u32(VERSION);
    w.u8(KIND_MOLECULE);
    w.f64(params.rmsd_tol);
    w.u8(params.allow_reflection as u8);
    w.u64(items.len() as u64);
    for p in items {
        write_mol(&mut w, p.as_ref());
    }
    w.0
}

/// Items of an index file, in a single pass after the header.
pub fn read_items<T>(r: &mut Reader, read: impl Fn(&mut Reader) -> Result<T, FormatError>) -> Result<Vec<T>, FormatError> {
    let n = r.u64()?;
    let mut out = Vec::new();
    for _ in 0..n {
        out.push(read(r)?);
    }
    r.finish()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matcher::{match_prepared, MatchParams};
    use crate::molecule::{match_mol, prepare_mol, MolParams, Molecule};
    use crate::structure::prepare;
    use crate::testutil::*;

    const OPT: PrepOptions = PrepOptions::DEFAULT;
    const P: MatchParams = MatchParams::DEFAULT;

    fn roundtrip(p: &Prepared) -> Prepared {
        let mut w = Writer::default();
        write_prepared(&mut w, p);
        let mut r = Reader::new(&w.0);
        let q = read_prepared(&mut r).unwrap();
        r.finish().unwrap();
        q
    }

    #[test]
    fn prepared_structure_roundtrip_is_exact() {
        let mut rng = Rng(41);
        for k in 0..6 {
            let x = if k == 0 { rocksalt() } else { random_xtal(&mut rng, 2 + k) };
            for opt in [OPT, PrepOptions { scale: false, ..OPT }] {
                let a = prepare(&x, &opt);
                let b = roundtrip(&a);
                assert_eq!(a.lattice, b.lattice);
                assert_eq!(a.frac, b.frac);
                assert_eq!(a.species, b.species);
                assert_eq!(a.groups, b.groups);
                assert_eq!(a.key, b.key);
                assert_eq!(a.minima, b.minima);
                assert_eq!(a.points, b.points);
                assert_eq!(a.length_scale, b.length_scale);
                let y = prepare(&disguise(&x, &unimodular(k), &mut rng, 0.05), &opt);
                let (r1, r2) = (match_prepared(&a, &y, &P, false), match_prepared(&b, &y, &P, false));
                assert_eq!(r1.map(|r| r.rms), r2.map(|r| r.rms));
            }
        }
    }

    #[test]
    fn molecule_roundtrip_is_exact() {
        let mut rng = Rng(42);
        let m = Molecule {
            pos: (0..12).map(|_| rng.vec() * 4.0).collect(),
            species: (0..12).map(|i| [6, 1, 8][i % 3]).collect(),
        };
        let a = prepare_mol(&m);
        let mut w = Writer::default();
        write_mol(&mut w, &a);
        let b = read_mol(&mut Reader::new(&w.0)).unwrap();
        assert_eq!(a.pos, b.pos);
        assert_eq!(a.species, b.species);
        assert_eq!(a.radii, b.radii);
        assert_eq!(a.sing, b.sing);
        let p = MolParams { rmsd_tol: 0.1, allow_reflection: false, disabled: Disabled::NONE };
        assert_eq!(match_mol(&a, &a, &p, false), match_mol(&b, &a, &p, false));
    }

    #[test]
    fn index_files_roundtrip_and_reject_bad_input() {
        let items: Vec<Prepared> = vec![prepare(&rocksalt(), &OPT), prepare(&zincblende(), &OPT)];
        let opt = PrepOptions { symprec: Some(0.01), ..OPT };
        let params = MatchParams { ltol: 0.25, angle_tol: 4.0, attempt_supercell: true, ..MatchParams::DEFAULT };
        let bytes = write_crystal_index(&items.iter().cloned().map(std::sync::Arc::new).collect::<Vec<_>>(), &opt, &params);
        let mut r = Reader::new(&bytes);
        assert_eq!(read_header(&mut r).unwrap(), Header::Crystal { opt, params });
        let back = read_items(&mut r, read_prepared).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[1].frac, items[1].frac);

        let mols = vec![std::sync::Arc::new(prepare_mol(&Molecule { pos: vec![Vector3::zeros()], species: vec![6] }))];
        let mp = MolParams { rmsd_tol: 0.2, allow_reflection: true, disabled: Disabled::NONE };
        let mbytes = write_mol_index(&mols, &mp);
        let mut r = Reader::new(&mbytes);
        assert_eq!(read_header(&mut r).unwrap(), Header::Molecule { params: mp });
        assert_eq!(read_items(&mut r, read_mol).unwrap().len(), 1);

        // corrupt inputs
        assert!(read_header(&mut Reader::new(b"NOTANIDX\x01\0\0\0\0")).is_err());
        let mut v3 = bytes.clone();
        v3[8] = 3;
        assert!(read_header(&mut Reader::new(&v3)).unwrap_err().0.contains("version 3"));
        let mut kind = bytes.clone();
        kind[12] = 9;
        assert!(read_header(&mut Reader::new(&kind)).is_err());
        let truncated = &bytes[..bytes.len() - 3];
        let mut r = Reader::new(truncated);
        read_header(&mut r).unwrap();
        assert!(read_items(&mut r, read_prepared).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        let mut r = Reader::new(&trailing);
        read_header(&mut r).unwrap();
        assert_eq!(read_items(&mut r, read_prepared).unwrap_err().0, "trailing data");
    }

    /// Offset of the matching-flags byte in a crystal index: magic, version, kind,
    /// options (flags, scale, has symprec, symprec, stol), ltol, angle_tol.
    const MATCH_FLAGS_AT: usize = 8 + 4 + 1 + (3 + 16) + 16;

    #[test]
    fn options_flags_roundtrip_and_version_1_files_load() {
        let items = vec![std::sync::Arc::new(prepare(&rocksalt(), &OPT))];
        for opt in [OPT, PrepOptions { ignore_species: true, ..OPT }, PrepOptions { primitive: false, ignore_species: true, ..OPT }] {
            let bytes = write_crystal_index(&items, &opt, &P);
            assert_eq!(read_header(&mut Reader::new(&bytes)).unwrap(), Header::Crystal { opt, params: P });
            // The same file as version 1 wrote it: no matching-flags byte.
            if !opt.ignore_species {
                let mut v1 = bytes.clone();
                v1[8] = 1;
                v1.remove(MATCH_FLAGS_AT);
                let mut r = Reader::new(&v1);
                assert_eq!(read_header(&mut r).unwrap(), Header::Crystal { opt, params: P });
                assert_eq!(read_items(&mut r, read_prepared).unwrap().len(), 1);
            }
            let mut unknown = bytes.clone();
            unknown[MATCH_FLAGS_AT] = 0x80;
            assert!(read_header(&mut Reader::new(&unknown)).unwrap_err().0.contains("matching flags"));
            let mut unknown = bytes.clone();
            unknown[13] |= 0x80;
            assert!(read_header(&mut Reader::new(&unknown)).unwrap_err().0.contains("preparation flags"));
        }
    }

    #[test]
    fn unsorted_or_degenerate_items_are_rejected() {
        let mut w = Writer::default();
        for v in [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0] {
            w.f64(v);
        }
        w.u32(2);
        for z in [8, 1] {
            for _ in 0..3 {
                w.f64(0.0);
            }
            w.i32(z);
        }
        assert!(read_prepared(&mut Reader::new(&w.0)).unwrap_err().0.contains("sorted"));
        let mut w = Writer::default();
        for _ in 0..10 {
            w.f64(0.0);
        }
        w.u32(0);
        assert!(read_prepared(&mut Reader::new(&w.0)).unwrap_err().0.contains("lattice"));
        let mut w = Writer::default();
        w.u32(u32::MAX);
        assert!(read_mol(&mut Reader::new(&w.0)).is_err());
    }
}
