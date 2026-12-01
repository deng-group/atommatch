"""Molecule matching: atommatch vs pymatgen molecule matchers and RDKit.

Needs: pymatgen, rdkit. Run: python -u benchmarks/bench_mol.py
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
warnings.filterwarnings("ignore")
import atommatch
from ase import Atoms
from molgen import disguise_mol
from pymatgen.core import Molecule
from pymatgen.analysis.molecule_matcher import BruteForceOrderMatcher, HungarianOrderMatcher
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign
RDLogger.DisableLog("rdApp.*")

SMILES = {
    "ethanol": "CCO",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "octanol": "CCCCCCCCO",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "cholesterol": "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C",
}


def embed(smi, n, seed=0):
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    cids = list(AllChem.EmbedMultipleConfs(m, numConfs=n, randomSeed=seed))
    AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=2000)
    return m, cids


def to_atoms(m, cid):
    return Atoms(numbers=[a.GetAtomicNum() for a in m.GetAtoms()], positions=m.GetConformer(cid).GetPositions())


def timed(f, reps=1):
    t0 = time.perf_counter()
    for _ in range(reps):
        r = f()
    return (time.perf_counter() - t0) / reps * 1e3, r


def fmt(ms, rmsd):
    return f"{ms:10.2f} ms ({rmsd:.3f} Å)"


mm = atommatch.MoleculeMatcher(rmsd_tol=0.1)
rng = np.random.default_rng(0)
print("== pairwise RMSD: two MMFF conformers (same atom order for RDKit; shuffled for the others) ==")
print(f"{'molecule':<12}{'atoms':>6}  {'atommatch':>22}  {'pymatgen Hungarian':>22}  {'pymatgen brute force':>22}  {'RDKit GetBestRMS':>22}")
for name, smi in SMILES.items():
    m, cids = embed(smi, 2, seed=1)
    a, b0 = to_atoms(m, cids[0]), to_atoms(m, cids[1])
    b = disguise_mol(b0, rng)  # rotated, translated, atoms shuffled; same geometry as conformer 2
    ta, ra = timed(lambda: mm.get_rmsd(a, b), 20)
    pa = Molecule(a.get_chemical_symbols(), a.positions)
    pb = Molecule(b.get_chemical_symbols(), b.positions)
    th, rh = timed(lambda: HungarianOrderMatcher(pa).fit(pb)[-1])
    bf = fmt(*timed(lambda: BruteForceOrderMatcher(pa).fit(pb, ignore_warning=True)[-1])) if len(a) <= 9 else f"{'(too many orderings)':>22}"
    tr, rr = timed(lambda: rdMolAlign.GetBestRMS(m, m, prbId=cids[1], refId=cids[0]))
    print(f"{name:<12}{len(a):>6}  {fmt(ta, ra)}  {fmt(th, rh)}  {bf}  {fmt(tr, rr)}", flush=True)

print("\n== conformer de-duplication: 300 ETKDG+MMFF conformers, threshold 0.25 Å RMSD, all atoms ==")
tol = 0.25
for name in ["caffeine", "octanol", "ibuprofen", "cholesterol"]:
    m, cids = embed(SMILES[name], 300, seed=42)
    confs = [to_atoms(m, c) for c in cids]
    ta, labels = timed(lambda: atommatch.MoleculeMatcher(rmsd_tol=tol).group_labels(confs))
    line = f"{name:<12} {len(confs)} conformers  atommatch {ta:9.1f} ms -> {len(set(labels)):>3} unique"
    if name == "cholesterol":
        print(line + "  | RDKit skipped (one GetBestRMS call takes seconds)", flush=True)
        continue
    t0 = time.perf_counter(); reps, rd = [], []
    for i in range(len(cids)):  # same greedy rule as atommatch
        hit = next((r for r in reps if rdMolAlign.GetBestRMS(m, m, prbId=cids[i], refId=cids[r]) <= tol), None)
        rd.append(i if hit is None else hit)
        if hit is None:
            reps.append(i)
    tr = (time.perf_counter() - t0) * 1e3
    n = len(cids)
    agree = sum((labels[i] == labels[j]) == (rd[i] == rd[j]) for i in range(n) for j in range(i)) / (n * (n - 1) // 2)
    print(line + f"  | RDKit {tr:10.1f} ms -> {len(reps):>3} unique | {tr/ta:6.0f}x | pair agreement {agree:.4f}", flush=True)
