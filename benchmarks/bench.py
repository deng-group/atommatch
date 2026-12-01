"""Crystals: atommatch vs pymatgen StructureMatcher, speed and verdict agreement.

All inputs come from fixed seeds. pymatgen caches the primitive cell of every
structure it has seen, so each pymatgen time is one call on a pair it has not seen
before (a fresh disguised copy on both sides), and the reported value is the median
over several such pairs, after a warm-up call. The "cached" column repeats a call on
a pair pymatgen has already seen. atommatch keeps no state between calls; its times
are medians of repeated calls (common.bench). "Noise σ" moves every site by a uniform random
distance in [0, σ] Å in a random direction (as pymatgen's Structure.perturb).
Results are also written to benchmarks/results/crystals-<host>.json.

    python benchmarks/bench.py            # full run
    python benchmarks/bench.py --quick    # fewer pairs, for a smoke test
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pymatgen.analysis.structure_matcher import StructureMatcher  # noqa: E402

import atommatch  # noqa: E402
from common import bench, bench_each, environment, fmt_time, parallel_map, print_environment, require_idle, save  # noqa: E402
from structgen import disguise, prototypes, random_structure  # noqa: E402

SM = StructureMatcher()                           # pymatgen defaults
SM_SC = StructureMatcher(attempt_supercell=True)  # like-for-like for supercells
AM = atommatch.Matcher()


def pmg_fit(ab):
    return SM.fit(*ab)


def pmg_fit_supercell(ab):
    return SM_SC.fit(*ab)


def pmg_max_dist_loose(ab):
    r = StructureMatcher(stol=0.6).get_rms_dist(*ab)
    return np.nan if r is None else r[1]


def flags(*v):
    return "/".join("T" if x else "F" for x in v)


# ----------------------------------------------------------------------------- timing


def pairwise_timing(rng):
    p = prototypes()
    sp2 = p["spinel"].copy()
    sp2.make_supercell([2, 2, 2])
    cases = [
        ("rocksalt, conventional (8 atoms)", p["rocksalt"]),
        ("corundum, conventional (30 atoms)", p["corundum"]),
        ("spinel, primitive (14 atoms)", p["spinel"].get_primitive_structure()),
        ("spinel, conventional (56 atoms)", p["spinel"]),
        ("spinel 2x2x2 (448 atoms)", sp2),
        ("random Li2O (12 atoms)", random_structure(rng, n_fu=4)),
        ("random Li2O (24 atoms)", random_structure(rng, n_fu=8, min_dist=1.0)),
    ]
    rows = []
    print("== pairwise fit: structure vs a disguised copy (new basis, rotation, origin, order; noise 0.05 Å) ==")
    print(f"{'case':<36}{'pymatgen':>11}{'pmg supercell':>15}{'pmg cached':>12}{'atommatch':>11}{'speedup':>9}{'vs sc':>7}"
          "  verdicts pmg/sc/am")
    for name, a in cases:
        k = 3 if len(a) > 100 else 7

        def fresh():
            # both sides new to pymatgen: a re-expressed (no noise) and a noisy copy
            return [(disguise(a, rng), disguise(a, rng, noise=0.05)) for _ in range(k)]

        t_p = bench_each(lambda ab: SM.fit(*ab), fresh(), (disguise(a, rng), disguise(a, rng, noise=0.05)))
        t_s = bench_each(lambda ab: SM_SC.fit(*ab), fresh(), (disguise(a, rng), disguise(a, rng, noise=0.05)))
        a1, b1 = fresh()[0]
        v = (SM.fit(a1, b1), SM_SC.fit(a1, b1), AM.fit(a1, b1))
        t_c, _ = bench(lambda: SM.fit(a1, b1))  # pymatgen has now seen a1 and b1
        t_a = float(np.median([bench(lambda: AM.fit(x, y))[0] for x, y in fresh()]))
        rows.append(dict(case=name, atoms=len(a), pymatgen=t_p, pymatgen_supercell=t_s, pymatgen_cached=t_c,
                         atommatch=t_a, verdicts=v))
        print(f"{name:<36}{fmt_time(t_p):>11}{fmt_time(t_s):>15}{fmt_time(t_c):>12}{fmt_time(t_a):>11}"
              f"{t_p / t_a:>8.0f}x{t_s / t_a:>6.0f}x  {flags(*v)}", flush=True)
    return rows


# -------------------------------------------------------------------------- agreement


def compare(pairs, label, supercell_ref=False):
    """Verdicts of pymatgen (default, and optionally attempt_supercell) and atommatch."""
    vp = np.array(parallel_map(pmg_fit, pairs))
    va = np.array([AM.fit(a, b) for a, b in pairs])
    row = dict(label=label, n=len(pairs), pmg_match=float(vp.mean()), am_match=float(va.mean()),
               agree=float((vp == va).mean()), pmg_only=int((vp & ~va).sum()), am_only=int((~vp & va).sum()))
    line = (f"{label:<36}{len(pairs):>5}  pmg {vp.mean():.2f}  am {va.mean():.2f}  agree {(vp == va).mean():.3f}"
            f" ({row['pmg_only']}/{row['am_only']})")
    if supercell_ref:
        vs = np.array(parallel_map(pmg_fit_supercell, pairs))
        row.update(sc_match=float(vs.mean()), agree_sc=float((vs == va).mean()),
                   sc_only=int((vs & ~va).sum()), am_only_sc=int((~vs & va).sum()))
        line += f" | supercell: pmg {vs.mean():.2f} agree {(vs == va).mean():.3f} ({row['sc_only']}/{row['am_only_sc']})"
    print(line, flush=True)
    return row, vp, va


def agreement(rng, scale):
    rows = []
    print("\n== verdict agreement with pymatgen (counts in brackets: pymatgen-only / atommatch-only matches) ==")

    print("-- random Li2O (6 atoms); copies with noise and 2 % strain; unrelated = independent structures")
    for noise in [0.0, 0.2, 0.4, 0.6, 0.8, None]:
        pairs = []
        for _ in range(scale):
            a = random_structure(rng, n_fu=2)
            b = random_structure(rng, n_fu=2) if noise is None else disguise(a, rng, noise=noise, strain=0.02)
            pairs.append((a, b))
        rows.append(compare(pairs, "Li2O unrelated" if noise is None else f"Li2O noise {noise} Å")[0])

    print("-- other compositions (copies: noise 0.1 Å, 2 % strain)")
    comps = [("Si",) * 4, ("Na", "Cl") * 2, ("Sr", "Ti", "O", "O", "O"), ("Li", "Fe", "P", "O", "O", "O", "O"),
             ("Li", "La", "Zr", "O", "O", "O", "O", "O")]
    for comp in comps:
        n_fu = 1 if len(comp) > 3 else 2
        formula = "".join(dict.fromkeys(comp))
        copies, unrelated = [], []
        for _ in range(scale // 2):
            a = random_structure(rng, comp=comp, n_fu=n_fu, min_dist=1.0)
            copies.append((a, disguise(a, rng, noise=0.1, strain=0.02)))
            unrelated.append((a, random_structure(rng, comp=comp, n_fu=n_fu, min_dist=1.0)))
        rows.append(compare(copies, f"{formula} copies")[0])
        rows.append(compare(unrelated, f"{formula} unrelated")[0])

    print("-- supercells: primitive cell vs disguised supercell (also vs pymatgen attempt_supercell=True)")
    cells = [[[2, 0, 0], [0, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 2, 0], [0, 0, 2]], [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
             [[1, 1, 0], [-1, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 1, 0], [0, 0, 3]]]
    p = prototypes()
    bases = [p[k].get_primitive_structure() for k in ("rocksalt", "zincblende", "wurtzite", "perovskite", "rutile", "corundum")]
    bases += [random_structure(rng, n_fu=2) for _ in range(max(2, scale // 25))]
    for noise in (0.0, 0.05):
        pos = [(a, disguise(a, rng, noise=noise, supercell=m)) for a in bases for m in cells]
        rows.append(compare(pos, f"supercell copies, noise {noise} Å", supercell_ref=True)[0])
    neg = []
    for m in cells:
        for _ in range(max(1, scale // 25)):
            neg.append((random_structure(rng, n_fu=2), disguise(random_structure(rng, n_fu=2), rng, supercell=m)))
    rows.append(compare(neg, "supercells of unrelated structures", supercell_ref=True)[0])

    print("-- stol boundary: one site moved by 0.2-0.4 x (V/N)^(1/3) (stol = 0.3), the others by up to 0.005 Å")
    pairs = []
    for _ in range(scale * 2):
        a = random_structure(rng, n_fu=2)
        b = disguise(a, rng, noise=0.005)
        x = rng.uniform(0.2, 0.4) * (a.volume / len(a)) ** (1 / 3)
        d = rng.normal(size=3)
        b.translate_sites([int(rng.integers(len(b)))], d / np.linalg.norm(d) * x, frac_coords=False, to_unit_cell=True)
        pairs.append((a, b))
    ref = np.array(parallel_map(pmg_max_dist_loose, pairs))
    row, vp, va = compare(pairs, "near the stol boundary")
    margin = np.abs(ref[vp != va] - 0.3)
    row["disagreement_margin"] = margin.tolist()
    row["max_dist_range"] = [float(np.nanmin(ref)), float(np.nanmax(ref))]
    print(f"   pymatgen max_dist of these pairs: {np.nanmin(ref):.3f} to {np.nanmax(ref):.3f};"
          + (f" disagreements lie within {margin.max():.1e} of stol" if len(margin) else " no disagreements"))
    rows.append(row)
    return rows


# --------------------------------------------------------------------------- grouping


SIZES = (20, 100)
N_SETS = 3  # independent sets per size; pymatgen times each set once (uncached)


def grouping_sets(n, k):
    rng = np.random.default_rng(1000 * n + k)
    base = [random_structure(rng, n_fu=2) for _ in range(n // 4)] + list(prototypes().values())
    return [disguise(base[rng.integers(len(base))], rng, noise=0.05) for _ in range(n)]


def atommatch_grouping_times():
    """Runs in a subprocess, so that RAYON_NUM_THREADS takes effect."""
    out = {}
    for n in SIZES:
        sets = [grouping_sets(n, k) for k in range(N_SETS)]
        out[n] = float(np.median([bench(lambda: AM.group_structures(st))[0] for st in sets]))
    return out


def grouping():
    print("\n== group_structures (disguised copies, noise 0.05 Å) ==")
    times = {}
    for threads in ("1", None):
        env = dict(os.environ)
        if threads:
            env["RAYON_NUM_THREADS"] = threads
        else:
            env.pop("RAYON_NUM_THREADS", None)
        out = subprocess.run([sys.executable, __file__, "--grouping-times"], env=env, capture_output=True, text=True, check=True)
        times[threads or "all"] = {int(k): v for k, v in json.loads(out.stdout.strip().splitlines()[-1]).items()}
    rows = []
    print(f"{'N':>5}{'pymatgen':>11}{'groups':>8}{'atommatch 1 thread':>20}{'all threads':>13}{'groups':>8}{'speedup 1t':>12}{'all':>7}")
    SM.group_structures(grouping_sets(5, 99))  # warm-up
    for n in SIZES:
        sets = [grouping_sets(n, k) for k in range(N_SETS)]
        t_p = bench_each(SM.group_structures, sets, grouping_sets(n, 99))
        gp, ga = len(SM.group_structures(sets[0])), len(AM.group_structures(sets[0]))
        t1, ta = times["1"][n], times["all"][n]
        rows.append(dict(n=n, pymatgen=t_p, pmg_groups=gp, am_1thread=t1, am_all=ta, am_groups=ga))
        print(f"{n:>5}{fmt_time(t_p):>11}{gp:>8}{fmt_time(t1):>20}{fmt_time(ta):>13}{ga:>8}{t_p / t1:>11.0f}x{t_p / ta:>6.0f}x",
              flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer pairs (smoke test); results are not saved")
    ap.add_argument("--force", action="store_true", help="run even if the machine is busy")
    ap.add_argument("--grouping-times", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.grouping_times:
        print(json.dumps(atommatch_grouping_times()))
        return
    load = require_idle(args.force)
    env = environment(extra=("pymatgen",))
    env["load_at_start"] = load
    print_environment(env)
    rng = np.random.default_rng(0)
    results = dict(pairwise=pairwise_timing(rng), agreement=agreement(rng, 20 if args.quick else 100), grouping=grouping())
    if not args.quick:
        print(f"\nwrote {save('crystals-' + platform.node().split('.')[0], env, results)}")


if __name__ == "__main__":
    main()
