#!/usr/bin/env python3
"""Ensure a built wheel contains exactly the current package source."""

import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
expected = {
    p.relative_to(root / "src").as_posix(): p.read_bytes() for p in (root / "src/Aevolve").rglob("*.py")
}
with zipfile.ZipFile(sys.argv[1]) as wheel:
    actual = {name: wheel.read(name) for name in wheel.namelist() if name.startswith("Aevolve/")}
    if actual != expected:
        raise SystemExit("Wheel/source mismatch; clean generated build/ and egg-info before rebuilding")
print(f"PASS: wheel contains exactly {len(expected)} current Python source files")
