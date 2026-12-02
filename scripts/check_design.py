"""Design limits that clippy cannot check (AGENTS.md, rules 1 and 6).

- File length: at most MAX_LINES lines per source file, not counting the Rust unit-test
  module at the end of a file.
- Dependency direction: a module of `src/` may only use modules in earlier layers.

Run from anywhere: `python scripts/check_design.py`. Exits non-zero on any violation.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_LINES = 600

# Rust modules from the bottom up; a module may use only modules in earlier layers.
# A new module must be added here.
LAYERS = [
    {"xtal", "ablation", "lap"},
    {"primitive", "occupancy"},
    {"structure"},
    {"lattice"},
    {"symmetry"},
    {"matcher", "molecule"},
    {"batch", "store", "transform", "defects", "cluster"},
    {"pyconv"},
    {"python"},
]
TEST_ONLY = {"testutil"}
TEST_MODULE = re.compile(r"^#\[cfg\([^\n]*\btest\b[^\n]*\)\]\s*\nmod tests\b", re.M)
USE = re.compile(r"\bcrate::(\w+)")


def code_part(text: str) -> str:
    """The file without its trailing `#[cfg(test)] mod tests` block."""
    m = TEST_MODULE.search(text)
    return text[: m.start()] if m else text


def check_lengths() -> list[str]:
    files = sorted((ROOT / "src").glob("*.rs")) + sorted((ROOT / "python" / "atommatch").glob("*.py"))
    errors = []
    for f in files:
        n = code_part(f.read_text()).count("\n")
        if n > MAX_LINES:
            errors.append(f"{f.relative_to(ROOT)}: {n} lines (limit {MAX_LINES}); split it by responsibility")
    return errors


def check_layers() -> list[str]:
    layer = {m: i for i, mods in enumerate(LAYERS) for m in mods}
    errors = []
    for f in sorted((ROOT / "src").glob("*.rs")):
        name = f.stem
        if name == "lib" or name in TEST_ONLY:
            continue
        if name not in layer:
            errors.append(f"src/{f.name}: module not in LAYERS of {Path(__file__).name}; add it")
            continue
        for dep in sorted(set(USE.findall(code_part(f.read_text())))):
            if dep in TEST_ONLY:
                errors.append(f"src/{f.name}: uses test-only module `{dep}` outside tests")
            elif dep not in layer:
                errors.append(f"src/{f.name}: uses unknown module `{dep}`")
            elif layer[dep] >= layer[name]:
                errors.append(f"src/{f.name}: `{name}` may not use `{dep}` (same or later layer)")
    return errors


def main() -> int:
    errors = check_lengths() + check_layers()
    for e in errors:
        print(e)
    if not errors:
        print("design limits: ok")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
