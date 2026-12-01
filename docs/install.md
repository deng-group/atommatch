# Installation

atommatch is a Rust extension built with [maturin](https://www.maturin.rs/).
One `abi3` wheel works on CPython ≥ 3.9.

## From source

Requirements: a Rust toolchain ([rustup](https://rustup.rs/)) and Python ≥ 3.9.

```bash
git clone <repo> atommatch && cd atommatch
uv venv .venv
uv pip install --python .venv maturin numpy
.venv/bin/maturin develop --release        # editable install into .venv
```

To build a wheel instead:

```bash
maturin build --release      # wheel in target/wheels/
```

!!! warning "Always build with `--release`"
    Debug builds are 10–50× slower.

## Optional dependencies

| Package | Needed for |
|---|---|
| `pymatgen` | passing `Structure` objects; running the tests and benchmarks |
| `ase` | passing `Atoms` objects |

## Development

```bash
uv pip install --python .venv pytest pymatgen ase zensical "mkdocstrings[python]"
cargo test --release --no-default-features   # Rust unit tests (45)
cd tests && ../.venv/bin/python -m pytest -q  # Python tests (69; crystals vs pymatgen, molecules vs brute force)
.venv/bin/python benchmarks/bench.py          # speed + agreement benchmark
.venv/bin/zensical serve                      # this documentation at :8000
```

### Coverage

```bash
cargo install cargo-llvm-cov && rustup component add llvm-tools-preview
cargo llvm-cov --release --no-default-features --lib --summary-only   # Rust: ~97 % of lines
cd tests && ../.venv/bin/python -m pytest --cov=atommatch              # Python wrapper: 100 %
```

The Rust unit tests cover the core directly (lattice search, minimum image, primitive
cells, matching, grouping, molecules). The Python tests exercise the bindings and
compare results with pymatgen and with exhaustive search.
