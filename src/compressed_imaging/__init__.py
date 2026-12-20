"""Legacy root stub package (``uv init`` scaffold).

The real, importable package is ``bpfa_em`` in ``BPFA-EM/`` (a uv
workspace member); nothing imports ``compressed_imaging``. This module
exists only so that the root ``compressed-imaging`` distribution
declared in the top-level ``pyproject.toml`` can be built by uv
(``uv_build`` expects ``src/compressed_imaging/__init__.py``). It must
be committed to git — without it, ``uv sync`` at the repo root fails
on a fresh clone with "Expected a Python module at:
src/compressed_imaging/__init__.py".
"""


def main() -> None:
    print("Hello from compressed-imaging!")
