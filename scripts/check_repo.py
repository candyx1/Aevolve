#!/usr/bin/env python3
"""Check source dependency boundaries and publication content; no model calls."""

import ast
import importlib.util
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/Aevolve"


def inspect():
    findings = []
    modules = {}
    for path in SOURCE.rglob("*.py"):
        parts = list(path.relative_to(SOURCE).with_suffix("").parts)
        if "__pycache__" in parts:
            continue
        if parts[-1] == "__init__":
            parts.pop()
        modules[".".join(["Aevolve", *parts])] = path
    for name, path in modules.items():
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        if path.name.startswith(("test_", "run_")):
            findings.append(dict(path=str(path.relative_to(ROOT)), kind="EXPERIMENT_OR_TEST_IN_PACKAGE"))
        tree = ast.parse(path.read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                base = (
                    importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                    if node.level
                    else node.module or ""
                )
                if base.startswith("Aevolve") and base not in modules:
                    findings.append(
                        dict(
                            path=str(path.relative_to(ROOT)),
                            kind="MISSING_LOCAL_IMPORT",
                            line=node.lineno,
                            module=base,
                        )
                    )
                if (
                    name.startswith("Aevolve.core")
                    and base.startswith("Aevolve")
                    and not base.startswith("Aevolve.core")
                ):
                    findings.append(
                        dict(
                            path=str(path.relative_to(ROOT)),
                            kind="CORE_DEPENDS_ON_ALGORITHM",
                            line=node.lineno,
                        )
                    )
    git = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    candidates = {ROOT / p.decode() for p in git.stdout.split(b"\0") if p}
    pattern = re.compile(
        r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[A-Z0-9]{16})\b|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|https?://[^\s/:@]+:[^\s/@]+@"
    )
    forbidden = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".gguf", ".pyc", ".pem", ".key"}
    for path in sorted(candidates):
        if not path.exists() and not path.is_symlink():
            continue
        relative = path.relative_to(ROOT).as_posix()
        if (
            path.is_symlink()
            or path.suffix in forbidden
            or path.name == ".env"
            or path.name.startswith(("id_rsa", "id_ed25519"))
        ):
            findings.append(dict(path=relative, kind="FORBIDDEN_PUBLICATION_FILE"))
            continue
        if path.stat().st_size > 5 * 1024 * 1024:
            findings.append(dict(path=relative, kind="OVERSIZED_FILE"))
        for match in pattern.finditer(path.read_text(errors="replace")):
            findings.append(
                dict(
                    path=relative,
                    kind="CREDENTIAL_PATTERN",
                    line=path.read_text(errors="replace").count("\n", 0, match.start()) + 1,
                )
            )
    return dict(
        status="PASS" if not findings else "FAIL",
        source_python_files=len(modules),
        source_python_lines=sum(len(p.read_text().splitlines()) for p in modules.values()),
        findings=findings,
    )


if __name__ == "__main__":
    result = inspect()
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result["findings"]))
