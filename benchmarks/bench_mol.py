"""Molecules: atommatch vs pymatgen molecule matchers and RDKit GetBestRMS.

Times are medians of repeated calls after a warm-up call (common.bench). Conformers
are RDKit ETKDG + MMFF with fixed seeds. Results are also written to
benchmarks/results/molecules-<host>.json.

Needs pymatgen and rdkit.

    python benchmarks/bench_mol.py            # full run
    python benchmarks/bench_mol.py --quick    # fewer pairs, for a smoke test
"""
import argparse
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ase import Atoms  # noqa: E402
from pymatgen.analysis.molecule_matcher import BruteForceOrderMatcher, HungarianOrderMatcher  # noqa: E402
from pymatgen.core import Molecule  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import AllChem, rdMolAlign  # noqa: E402

import atommatch  # noqa: E402
from common import bench, environment, fmt_time, print_environment, require_idle, save  # noqa: E402
from molgen import disguise_mol  # noqa: E402

RDLogger.DisableLog("rdApp.*")

SMILES = {
    "ethanol": "CCO",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "octanol": "CCCCCCCCO",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "cholesterol": "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C",
}
TOL = 0.25


def embed(smi, n, seed):
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    cids = list(AllChem.EmbedMultipleConfs(m, numConfs=n, randomSeed=seed))
    AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=2000)
    return m, cids


def to_atoms(m, cid):
    return Atoms(numbers=[a.GetAtomicNum() for a in m.GetAtoms()], positions=m.GetConformer(cid).GetPositions())


def rdkit_rms(m, i, j):
    return rdMolAlign.GetBestRMS(m, m, prbId=i, refId=j)


def pairwise():
    print("== pairwise RMSD of two MMFF conformers (atoms shuffled for atommatch and pymatgen; RDKit uses the bond graph) ==")
    print(f"{'molecule':<12}{'atoms':>6}{'atommatch':>22}{'pmg Hungarian':>22}{'pmg brute force':>22}{'RDKit GetBestRMS':>22}")
    mm = atommatch.MoleculeMatcher(rmsd_tol=0.1)
    rng = np.random.default_rng(0)
    rows = []
    for name, smi in SMILES.items():
        m, cids = embed(smi, 2, seed=1)
        a, b = to_atoms(m, cids[0]), disguise_mol(to_atoms(m, cids[1]), rng)
        pa, pb = Molecule(a.get_chemical_symbols(), a.positions), Molecule(b.get_chemical_symbols(), b.positions)
        cells, row = [], dict(molecule=name, atoms=len(a))
        tools = [("atommatch", lambda: mm.get_rmsd(a, b)), ("pmg_hungarian", lambda: HungarianOrderMatcher(pa).fit(pb)[-1]),
                 ("pmg_bruteforce", (lambda: BruteForceOrderMatcher(pa).fit(pb, ignore_warning=True)[-1]) if len(a) <= 9 else None),
                 ("rdkit", lambda: rdkit_rms(m, cids[1], cids[0]))]
        for key, f in tools:
            if f is None:
                cells.append(f"{'(too many orderings)':>22}")
                continue
            t, _ = bench(f, max_total=30)
            r = f()
            row[key] = dict(time=t, rmsd=r)
            cells.append(f"{fmt_time(t):>12} ({r:.3f} Å)")
        rows.append(row)
        print(f"{name:<12}{len(a):>6}" + "".join(cells), flush=True)
    return rows


def dedup(quick):
    print(f"\n== de-duplicating 300 conformers at {TOL} Å RMSD (all atoms), same greedy rule for both tools ==")
    print("pair agreement: per sampled pair, atommatch fit vs RDKit RMSD <= tol; RMSD: atommatch get_rmsd vs RDKit")
    rows = []
    rng = np.random.default_rng(1)
    for name in ["caffeine", "octanol", "ibuprofen", "cholesterol"]:
        m, cids = embed(SMILES[name], 300, seed=42)
        confs = [to_atoms(m, c) for c in cids]
        mm = atommatch.MoleculeMatcher(rmsd_tol=TOL)
        t_a, _ = bench(lambda: mm.group_labels(confs), repeats=5)
        labels = mm.group_labels(confs)
        row = dict(molecule=name, conformers=len(confs), atommatch=t_a, am_unique=len(set(labels)))
        line = f"{name:<12} atommatch {fmt_time(t_a):>10} -> {len(set(labels)):>3} unique"
        if name == "cholesterol":
            # One GetBestRMS call takes seconds (>100 000 graph symmetries): compare a few pairs only.
            sample = [tuple(rng.choice(len(cids), 2, replace=False)) for _ in range(4 if quick else 12)]
            row.update(pair_check(m, cids, confs, mm, sample))
            print(line + f" | RDKit grouping skipped (seconds per pair) | {fmt_pairs(row)}", flush=True)
            rows.append(row)
            continue
        t0 = time.perf_counter()
        reps, rd = [], []
        for i in range(len(cids)):
            hit = next((r for r in reps if rdkit_rms(m, cids[i], cids[r]) <= TOL), None)
            rd.append(i if hit is None else hit)
            if hit is None:
                reps.append(i)
        t_r = time.perf_counter() - t0
        n = len(cids)
        same_a = np.equal.outer(labels, labels)
        same_r = np.equal.outer(rd, rd)
        iu = np.triu_indices(n, 1)
        co = float((same_a[iu] == same_r[iu]).mean())
        # pairs: random sample plus pairs near the tolerance (by atommatch RMSD)
        rmsd = mm.get_rmsd_matrix(confs)
        near = [(i, j) for i, j in zip(*iu) if abs(rmsd[i][j] - TOL) < 0.1]
        k = 300 if quick else 2000
        pick = rng.choice(len(iu[0]), min(k, len(iu[0])), replace=False)
        sample = [(iu[0][p], iu[1][p]) for p in pick]
        sample += [near[p] for p in rng.choice(len(near), min(k // 2, len(near)), replace=False)] if near else []
        row.update(rdkit=t_r, rdkit_unique=len(reps), same_grouping=co, **pair_check(m, cids, confs, mm, sample, rmsd))
        print(line + f" | RDKit {fmt_time(t_r):>9} -> {len(reps):>3} unique | {t_r / t_a:5.0f}x"
              f" | same-group agreement {co:.4f} | {fmt_pairs(row)}", flush=True)
        rows.append(row)
    return rows


def pair_check(m, cids, confs, mm, pairs, rmsd=None):
    """Verdict and RMSD agreement with RDKit on the given conformer pairs."""
    va, vr, ra, rr = [], [], [], []
    for i, j in pairs:
        i, j = int(i), int(j)
        r_rd = rdkit_rms(m, cids[i], cids[j])
        r_am = rmsd[i][j] if rmsd is not None else mm.get_rmsd(confs[j], confs[i])
        va.append(mm.fit(confs[j], confs[i]))
        vr.append(r_rd <= TOL)
        ra.append(r_am)
        rr.append(r_rd)
    va, vr, d = np.array(va), np.array(vr), np.array(ra) - np.array(rr)
    return dict(pairs=len(pairs), verdict_agree=float((va == vr).mean()), am_only=int((va & ~vr).sum()),
                rdkit_only=int((~va & vr).sum()), rmsd_equal=float((np.abs(d) < 1e-4).mean()),
                am_lower=float((d < -1e-4).mean()), am_higher=float((d > 1e-4).mean()))


def fmt_pairs(r):
    return (f"{r['pairs']} pairs: verdicts agree {r['verdict_agree']:.4f} (atommatch-only {r['am_only']},"
            f" RDKit-only {r['rdkit_only']}); RMSD equal {r['rmsd_equal']:.3f}, lower {r['am_lower']:.3f},"
            f" higher {r['am_higher']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer pairs (smoke test); results are not saved")
    ap.add_argument("--force", action="store_true", help="run even if the machine is busy")
    args = ap.parse_args()
    load = require_idle(args.force)
    env = environment(extra=("pymatgen", "rdkit"))
    env["load_at_start"] = load
    print_environment(env)
    results = dict(pairwise=pairwise(), dedup=dedup(args.quick))
    if not args.quick:
        print(f"\nwrote {save('molecules-' + platform.node().split('.')[0], env, results)}")


if __name__ == "__main__":
    main()
