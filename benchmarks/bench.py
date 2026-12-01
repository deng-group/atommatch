"""Compare atommatch with pymatgen StructureMatcher: speed and verdict agreement."""
import sys, time
from pathlib import Path

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import atommatch
from structgen import disguise, prototypes, random_structure

rng = np.random.default_rng(0)
sm, xm = StructureMatcher(), atommatch.Matcher()


def timeit(f, n=1):
    t = time.perf_counter()
    for _ in range(n):
        r = f()
    return (time.perf_counter() - t) / n, r


print("== pairwise fit (disguised copy, noise 0.05 Å) ==")
print(f"{'case':<28}{'pymatgen ms':>12}{'atommatch ms':>14}{'speedup':>9}  verdicts")
cases = [(n, s, None) for n, s in prototypes().items() if n in ("rocksalt", "spinel", "corundum")]
cases += [("random Li2O x4 (12 at)", random_structure(rng, n_fu=4), None),
          ("random Li2O x8 (24 at)", random_structure(rng, n_fu=8, min_dist=1.0), None),
          ("spinel 2x2x2 (448 at)", prototypes()["spinel"], [2, 2, 2])]
for name, s, sc in cases:
    a = s.copy()
    if sc:
        a.make_supercell(sc)
    b = disguise(a, rng, noise=0.05)
    reps = 1 if len(a) > 50 else 5
    tp, rp = timeit(lambda: sm.fit(a, b), reps)
    tx, rx = timeit(lambda: xm.fit(a, b), reps)
    print(f"{name:<28}{tp*1e3:>12.2f}{tx*1e3:>14.2f}{tp/tx:>9.0f}x  {rp} {rx}")

print("\n== verdict agreement on random Li2O (6 at) pairs ==")
for noise in [0.0, 0.2, 0.4, 0.6, 0.8, None]:
    pairs = []
    for _ in range(100):
        a = random_structure(rng, n_fu=2)
        b = random_structure(rng, n_fu=2) if noise is None else disguise(a, rng, noise=noise, strain=0.02)
        pairs.append((a, b))
    tp, vp = timeit(lambda: [sm.fit(a, b) for a, b in pairs])
    tx, vx = timeit(lambda: [xm.fit(a, b) for a, b in pairs])
    vp, vx = np.array(vp), np.array(vx)
    tag = "unrelated" if noise is None else f"noise {noise}"
    print(f"{tag:<11} pmg match {vp.mean():.2f}  xm match {vx.mean():.2f}  agree {np.mean(vp == vx):.2f}"
          f"  (pmg-only {np.sum(vp & ~vx)}, xm-only {np.sum(~vp & vx)})  speedup {tp/tx:.0f}x")

print("\n== group_structures ==")
for nproto_copies in [20, 100]:
    structs = []
    base = [random_structure(rng, n_fu=2) for _ in range(nproto_copies // 4)] + list(prototypes().values())
    for _ in range(nproto_copies):
        structs.append(disguise(base[rng.integers(len(base))], rng, noise=0.05))
    tx, gx = timeit(lambda: xm.group_structures(structs))
    tp, gp = timeit(lambda: sm.group_structures(structs))
    print(f"N={len(structs):<5} pymatgen {tp:7.2f}s ({len(gp)} groups)  atommatch {tx*1e3:7.1f} ms ({len(gx)} groups)  speedup {tp/tx:.0f}x")
