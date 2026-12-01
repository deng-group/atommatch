"""Ablation: how much each optimisation contributes, on fixed workloads.

Each optimisation can be switched off with the benchmark-only hook
`Matcher(_disable=[...])` / `MoleculeMatcher(_disable=[...])`, which replaces it by the
plain version it optimises; answers do not change (tests/test_ablation.py,
src/ablation.rs). The hook needs a build with the `ablation` feature:

    maturin develop --release --features ablation

For
every workload this reports the time with everything on, with each switch off in turn
(leave-one-out), and with all switches off ("plain": the same search written in Rust
without the optimisations). Matching runs on one thread; the effect of threads is
measured separately for grouping.

    python benchmarks/ablation.py           # crystals, plus molecules if rdkit is installed
    python benchmarks/ablation.py --quick
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
os.environ.setdefault("RAYON_NUM_THREADS", "1")  # set before atommatch starts its pool
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atommatch  # noqa: E402
from atommatch import _core  # noqa: E402
from common import bench, environment, fmt_time, print_environment, require_idle, save  # noqa: E402
from structgen import disguise, prototypes, random_structure  # noqa: E402

SWITCHES = _core._ablation_switches()
CRYSTAL = [s for s in SWITCHES if not s.startswith("mol_")]
MOLECULE = [s for s in SWITCHES if s.startswith("mol_")]


def crystal_workloads(rng, scale):
    p = prototypes()
    sc = [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
    conv = [p["spinel"], p["corundum"], p["rocksalt"], p["anatase"]] + [random_structure(rng, n_fu=2) for _ in range(4)]
    noisy_cells = [disguise(s, rng, noise=0.05, supercell=sc) for s in conv for _ in range(max(1, scale // 8))]
    matching = [(s, disguise(s, rng, noise=0.05)) for s in conv for _ in range(max(1, scale // 8))]
    li2o = [random_structure(rng, n_fu=4) for _ in range(2 * scale)]
    unrelated = list(zip(li2o[:scale], li2o[scale:]))
    sym = [p[k].get_primitive_structure() for k in ("spinel", "rocksalt", "corundum", "perovskite")]
    symmetric = [(s, disguise(s, rng, noise=0.05)) for s in sym for _ in range(max(1, scale // 8))]
    group = [random_structure(rng, n_fu=4) for _ in range(5 * scale)]
    return dict(noisy_cells=noisy_cells, matching=matching, unrelated=unrelated, symmetric=symmetric, group=group)


def prepared_pairs(m, pairs):
    ps = m.prepare([s for ab in pairs for s in ab])
    return list(zip(ps[::2], ps[1::2]))


def crystal_tasks(w):
    """(name, setup(matcher) -> data, timed(matcher, data)). Setup runs per configuration,
    because preparation depends on the own_primitive switch."""
    return [
        ("prepare noisy supercells (primitive cell + reduction)", lambda m: w["noisy_cells"], lambda m, s: m.prepare(s)),
        ("fit, matching copies (prepared)", lambda m: prepared_pairs(m, w["matching"]),
         lambda m, pp: [m.fit(a, b) for a, b in pp]),
        ("fit, unrelated same composition (prepared)", lambda m: prepared_pairs(m, w["unrelated"]),
         lambda m, pp: [m.fit(a, b) for a, b in pp]),
        ("get_rms_dist, symmetric structures (prepared)", lambda m: prepared_pairs(m, w["symmetric"]),
         lambda m, pp: [m.get_rms_dist(a, b) for a, b in pp]),
        (f"group {len(w['group'])} unrelated Li2O (prepared)", lambda m: m.prepare(w["group"]),
         lambda m, ps: m.group_labels(ps)),
    ]


def run(tasks, configs, make):
    """times[task][config]; `make(disabled)` builds the matcher of one configuration."""
    times = {}
    for name, setup, f in tasks:
        times[name] = {}
        for cname, disabled in configs:
            m = make(disabled)
            data = setup(m)
            t, _ = bench(lambda: f(m, data), repeats=3, max_total=15)
            times[name][cname] = t
        print(f"  done: {name}", file=sys.stderr, flush=True)
    return times


def table(times, configs, title):
    print(f"\n== {title} (single thread; each cell: time, and slowdown vs all on) ==")
    names = [c for c, _ in configs]
    for task, row in times.items():
        base = row[names[0]]
        print(f"{task}")
        for c in names:
            t = row[c]
            print(f"   {c:<28}{fmt_time(t):>11}{t / base:>8.2f}x")


def molecule_tasks(scale):
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem
    except ImportError:
        return None
    from ase import Atoms

    RDLogger.DisableLog("rdApp.*")
    tasks = []
    for name, smi in (("octanol", "CCCCCCCCO"), ("ibuprofen", "CC(C)Cc1ccc(cc1)C(C)C(=O)O")):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=scale, randomSeed=42))
        AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
        confs = [Atoms(numbers=[a.GetAtomicNum() for a in mol.GetAtoms()], positions=mol.GetConformer(c).GetPositions())
                 for c in cids]
        tasks.append((f"de-duplicate {len(confs)} {name} conformers at 0.25 Å", lambda mm, c=confs: mm.prepare(c),
                      lambda mm, ps: mm.group_labels(ps)))
    return tasks


def threads(scale):
    """Grouping time with 1 thread and with all threads (subprocesses)."""
    out = {}
    for t in ("1", str(os.cpu_count())):
        env = dict(os.environ, RAYON_NUM_THREADS=t)
        r = subprocess.run([sys.executable, __file__, "--group-time", str(scale)], env=env, capture_output=True, text=True, check=True)
        out[t] = json.loads(r.stdout.strip().splitlines()[-1])
    return out


def group_time(scale):
    rng = np.random.default_rng(11)
    m = atommatch.Matcher()
    ps = m.prepare([random_structure(rng, n_fu=4) for _ in range(10 * scale)])
    snaps = [disguise(random_structure(rng, n_fu=4), rng) for _ in range(scale // 2)]
    snaps = m.prepare([disguise(snaps[i % len(snaps)], rng, noise=0.2) for i in range(10 * scale)])
    return {"unrelated": bench(lambda: m.group_labels(ps), repeats=3)[0],
            "snapshots": bench(lambda: m.group_labels(snaps), repeats=3)[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true", help="run even if the machine is busy")
    ap.add_argument("--group-time", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.group_time:
        print(json.dumps(group_time(args.group_time)))
        return
    if not SWITCHES:
        raise SystemExit("needs a build with the ablation feature: maturin develop --release --features ablation")
    scale = 40 if args.quick else 200
    load = require_idle(args.force)
    env = environment(extra=("pymatgen", "rdkit"))
    env["load_at_start"] = load
    print_environment(env)

    configs = [("all on", [])] + [(f"no {s}", [s]) for s in CRYSTAL] + [("plain (all off)", CRYSTAL)]
    rng = np.random.default_rng(0)
    ct = run(crystal_tasks(crystal_workloads(rng, scale)), configs, lambda d: atommatch.Matcher(_disable=d))
    table(ct, configs, "crystals")
    results = dict(crystals=ct)

    mt = molecule_tasks(scale // 2 if args.quick else scale)
    if mt:
        mconfigs = [("all on", [])] + [(f"no {s}", [s]) for s in MOLECULE] + [("plain (all off)", MOLECULE)]
        results["molecules"] = run(mt, mconfigs, lambda d: atommatch.MoleculeMatcher(rmsd_tol=0.25, _disable=d))
        table(results["molecules"], mconfigs, "molecules")

    th = threads(scale)
    results["threads"] = th
    print("\n== grouping, threads (prepared, all optimisations on) ==")
    for k in th["1"]:
        t1, tn = th["1"][k], th[str(os.cpu_count())][k]
        print(f"   {k:<12} 1 thread {fmt_time(t1):>10}   {os.cpu_count()} threads {fmt_time(tn):>10}   {t1 / tn:5.1f}x")
    if not args.quick:
        print(f"\nwrote {save('ablation-' + platform.node().split('.')[0], env, results)}")


if __name__ == "__main__":
    main()
