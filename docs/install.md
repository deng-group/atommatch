# Installation

```bash
pip install atommatch
```

atommatch is a Rust extension built with [maturin](https://www.maturin.rs/). Each
platform has one `abi3` wheel, which works on CPython ≥ 3.9. Wheels are published for
Linux (x86_64 and aarch64, glibc and musl), macOS (Intel and Apple silicon, one
universal2 wheel) and Windows (x64). On other platforms pip builds from the source
distribution, which needs a Rust toolchain ([rustup](https://rustup.rs/)).

## From source

Requirements: a Rust toolchain ([rustup](https://rustup.rs/)) and Python ≥ 3.9.

```bash
git clone https://github.com/deng-group/atommatch.git && cd atommatch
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
cargo test --release --no-default-features   # Rust unit tests
cd tests && ../.venv/bin/python -m pytest -q  # Python tests (crystals vs pymatgen, molecules vs brute force)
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

## Releasing

1. Set the same version in `pyproject.toml` and `Cargo.toml`, and add it to `CHANGELOG.md`.
2. Commit, then tag and push: `git tag v0.1.0 && git push origin v0.1.0`.
3. The `release` workflow builds the wheels and the sdist, checks that the tag matches
   the version, and publishes to PyPI through trusted publishing (no token).

Running the `release` workflow by hand (`workflow_dispatch`) builds and smoke-tests
the wheels without publishing.
