//! Switches that replace one optimisation by the plain version it speeds up, so that its
//! contribution can be measured on the same inputs (`benchmarks/ablation.py`).
//!
//! A `Disabled` set travels inside the options (`PrepOptions`, `MatchParams`,
//! `MolParams`); there is no global state. Without the `ablation` cargo feature the set
//! is empty and `has` is a constant `false`, so default builds contain only the
//! optimised paths.

/// One optimisation that can be switched off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Technique {
    /// Primitive cell from the pure-translation search (else moyo's symmetry search).
    OwnPrimitive,
    /// Per-structure cache of short lattice vectors (else enumerated for every pair).
    LatticeCache,
    /// Successive-minima pre-check that rejects incompatible lattices.
    MinimaFilter,
    /// 2*stol feasibility screen before assignment (else assign, refine, then test).
    Screen,
    /// Row-minimum assignment when it is a permutation (else always Hungarian).
    GreedyAssignment,
    /// Rounding gives the minimum image when provably exact (else scan 26 neighbours).
    ExactRounding,
    /// One lattice per point-group orbit (else every candidate lattice).
    Symmetry,
    /// Molecules: exact RMSD lower bounds before any search.
    MolBounds,
    /// Molecules: `fit` only tries rotation seeds inside the exact distance window.
    MolSeedWindow,
}

/// Switch names, as used by the Python hook and the ablation benchmark.
pub const NAMES: &[(&str, Technique)] = &[
    ("own_primitive", Technique::OwnPrimitive),
    ("lattice_cache", Technique::LatticeCache),
    ("minima_filter", Technique::MinimaFilter),
    ("screen", Technique::Screen),
    ("greedy_assignment", Technique::GreedyAssignment),
    ("exact_rounding", Technique::ExactRounding),
    ("symmetry", Technique::Symmetry),
    ("mol_bounds", Technique::MolBounds),
    ("mol_seed_window", Technique::MolSeedWindow),
];

/// Set of switched-off techniques; always empty without the `ablation` feature.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Disabled {
    #[cfg(feature = "ablation")]
    mask: u32,
}

impl Disabled {
    pub const NONE: Self = Self {
        #[cfg(feature = "ablation")]
        mask: 0,
    };

    #[inline(always)]
    pub fn has(self, t: Technique) -> bool {
        #[cfg(feature = "ablation")]
        {
            self.mask & (1 << t as u32) != 0
        }
        #[cfg(not(feature = "ablation"))]
        {
            let _ = t;
            false
        }
    }

    /// Set from switch names. Errors on an unknown name, or on any name when built
    /// without the `ablation` feature.
    pub fn from_names<S: AsRef<str>>(names: &[S]) -> Result<Self, String> {
        let mut out = Self::NONE;
        for n in names {
            let n = n.as_ref();
            let Some(&(_, t)) = NAMES.iter().find(|(k, _)| *k == n) else {
                return Err(format!("unknown ablation switch {n:?}"));
            };
            out = out.with(t)?;
        }
        Ok(out)
    }

    #[cfg(feature = "ablation")]
    pub fn with(self, t: Technique) -> Result<Self, String> {
        Ok(Self { mask: self.mask | 1 << t as u32 })
    }

    #[cfg(not(feature = "ablation"))]
    pub fn with(self, _t: Technique) -> Result<Self, String> {
        Err("atommatch was built without the `ablation` feature".into())
    }
}

#[cfg(all(test, feature = "ablation"))]
mod tests {
    use super::*;
    use crate::matcher::{match_prepared, MatchParams};
    use crate::molecule::{match_mol, prepare_mol, MolParams, Molecule};
    use crate::structure::{prepare, PrepOptions};
    use crate::testutil::*;

    fn off(t: Technique) -> Disabled {
        Disabled::NONE.with(t).unwrap()
    }

    #[test]
    fn names_map_to_distinct_switches() {
        let all: Vec<&str> = NAMES.iter().map(|n| n.0).collect();
        let d = Disabled::from_names(&all).unwrap();
        assert!(NAMES.iter().all(|&(_, t)| d.has(t)));
        let s = Disabled::from_names(&["screen"]).unwrap();
        assert!(s.has(Technique::Screen) && !s.has(Technique::Symmetry));
        assert!(Disabled::from_names(&["nope"]).is_err());
    }

    /// Symmetric references and random structures against noisy copies, polymorphs and
    /// unrelated cells: (fit max_dist, full-search RMS) per pair.
    fn crystal_results(d: Disabled) -> Vec<Option<f64>> {
        let opt = PrepOptions { primitive: true, scale: true, symprec: None, stol: 0.3, disabled: d };
        let p = MatchParams { disabled: d, ..MatchParams::default() };
        let mut rng = Rng(51);
        let refs = [rocksalt(), zincblende(), spinel(), random_xtal(&mut rng, 6), random_xtal(&mut rng, 9)];
        let mut out = Vec::new();
        for (i, x) in refs.iter().enumerate() {
            let a = prepare(x, &opt);
            let mut others = vec![prepare(&refs[(i + 1) % refs.len()], &opt)];
            for k in 0..4 {
                others.push(prepare(&disguise(x, &unimodular(k), &mut rng, [0.0, 0.05, 0.2, 0.6][k]), &opt));
            }
            for b in &others {
                out.push(match_prepared(&a, b, &p, true).map(|r| r.max_dist));
                out.push(match_prepared(&a, b, &p, false).map(|r| r.rms));
            }
        }
        out
    }

    #[test]
    fn crystal_switches_keep_results() {
        let base = crystal_results(Disabled::NONE);
        assert!(base.iter().filter(|r| r.is_some()).count() >= 10);
        for &(name, t) in NAMES.iter().filter(|(n, _)| !n.starts_with("mol_")) {
            let got = crystal_results(off(t));
            for (k, (g, b)) in got.iter().zip(&base).enumerate() {
                assert_eq!(g.is_some(), b.is_some(), "{name}: pair {k}");
                // full-search RMS (odd entries) must agree; `fit` may stop at a different,
                // equally valid match
                if let (Some(g), Some(b), 1) = (g, b, k % 2) {
                    assert!((g - b).abs() < 1e-9, "{name}: pair {k}: {g} vs {b}");
                }
            }
        }
    }

    #[test]
    fn molecule_switches_keep_verdicts() {
        let mut rng = Rng(52);
        let m = Molecule {
            pos: (0..10).map(|_| rng.vec() * 3.0).collect(),
            species: (0..10).map(|i| [6, 1][i % 2]).collect(),
        };
        let a = prepare_mol(&m);
        let others: Vec<_> = (0..30)
            .map(|t| {
                let noise = 0.4 * t as f64 / 30.0;
                prepare_mol(&Molecule { pos: m.pos.iter().map(|x| x + rng.vec() * noise).collect(), species: m.species.clone() })
            })
            .collect();
        let run = |d: Disabled| -> Vec<bool> {
            let p = MolParams { rmsd_tol: 0.1, allow_reflection: false, disabled: d };
            others.iter().map(|b| match_mol(&a, b, &p, true).is_some()).collect()
        };
        let base = run(Disabled::NONE);
        assert!(base.iter().any(|&x| x) && base.iter().any(|&x| !x));
        assert_eq!(run(off(Technique::MolBounds)), base);
        assert_eq!(run(off(Technique::MolSeedWindow)), base);
    }
}
