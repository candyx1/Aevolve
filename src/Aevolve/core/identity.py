"""Content identity for installed Python source, independent of experiment protocols."""

from pathlib import Path

from .io import file_hash


def code_identity(root=None):
    """Hash every package source file; omit runtime data and bytecode caches.

    The default is the installed Aevolve package, matching the execution and
    cache identity used before this helper moved out of the COMMON pipeline.
    """
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    return {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(root.rglob("*.py"))}
