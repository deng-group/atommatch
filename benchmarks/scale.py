"""Large-N grouping: conversion vs matching time."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import atommatch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import require_idle
from structgen import disguise, random_structure

rng = np.random.default_rng(0)
m = atommatch.Matcher()
args = [a for a in sys.argv[1:] if a != "--force"]
N = int(args[0]) if args else 2000
print(f"# load at start: {require_idle('--force' in sys.argv):.1f}")

def run(name, structs):
    t = time.perf_counter(); raws = [atommatch.to_raw(s) for s in structs]; tc = time.perf_counter() - t
    t = time.perf_counter(); labels = m._core.group(raws); tg = time.perf_counter() - t
    print(f"{name:<40} N={len(structs)}  groups={len(set(labels)):<5} to_raw {tc:6.2f}s  group {tg:6.2f}s")

run("unrelated random Li2O (12 at)", [random_structure(rng, n_fu=4) for _ in range(N)])
parents = [random_structure(rng, n_fu=4) for _ in range(50)]
run("snapshots of 50 parents, noise 0.3 Å", [disguise(parents[i % 50], rng, noise=0.3, strain=0.02) for i in range(N)])
lat = parents[0].lattice
from pymatgen.core import Structure
same = [Structure(lat, parents[0].species, rng.random((12, 3))) for _ in range(N)]
run("same lattice, random positions (worst)", same)
