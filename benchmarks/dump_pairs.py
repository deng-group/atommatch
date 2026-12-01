"""Dump benchmark pairs to the text format read by examples/profile.rs."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import atommatch
from structgen import disguise, prototypes, random_structure

rng = np.random.default_rng(0)
P = prototypes()
cases = [("rocksalt", P["rocksalt"]), ("perovskite", P["perovskite"]), ("spinel", P["spinel"]),
         ("corundum", P["corundum"]), ("rand6", random_structure(rng)), ("rand24", random_structure(rng, n_fu=8, min_dist=1.0))]
sp = P["spinel"].copy(); sp.make_supercell([2, 2, 2]); cases.append(("spinel222", sp))
pairs = [(n, a, disguise(a, rng, noise=0.05)) for n, a in cases]
pairs += [("X_nacl_zb", P["rocksalt"], P["zincblende"]), ("X_rutile_ana", P["rutile"], P["anatase"]),
          ("X_rand6", random_structure(rng), random_structure(rng)),
          ("X_rand24", random_structure(rng, n_fu=8, min_dist=1.0), random_structure(rng, n_fu=8, min_dist=1.0))]
u = random_structure(rng, n_fu=8, min_dist=1.0)
pairs += [("X_rand24_n.5", u, disguise(u, rng, noise=0.5))]
with open(sys.argv[1], "w") as f:
    for name, a, b in pairs:
        f.write(name + "\n")
        for s in (a, b):
            lat, frac, num = atommatch.to_raw(s)
            f.write(f"{len(num)}\n" + " ".join(repr(float(v)) for v in lat.ravel()) + "\n")
            for z, x in zip(num, frac):
                f.write(f"{int(z)} {float(x[0])!r} {float(x[1])!r} {float(x[2])!r}\n")
