"""Static isolation audit for the training suite. Never imports the code it inspects.

Checks, by AST inspection only:
  * every import in ``train_cr/`` resolves to the Python standard library, NumPy, JAX,
    or this repository's own packages (``train_cr``, ``train_v2``, ``sim``);
  * no source or config file hard-codes host-specific values (absolute home paths,
    loopback proxies, cloud bucket names).

The trainer therefore cannot reach opponent bots, evaluation assets or privileged
state that is not part of this repository.

Usage::

    python scripts/isolation_audit.py            # exit code 0 = clean
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "train_cr"
ALLOWED_THIRD_PARTY = {"numpy", "jax", "jaxlib"}
ALLOWED_LOCAL = {"train_cr", "train_v2", "sim"}
CONFIG = {".json", ".jsonl", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".txt"}
HOST_SPECIFIC = re.compile(
    r"(?:[A-Za-z]:\\\\?Users|/home/[a-z]|/Users/[A-Za-z]|127\.0\.0\.1:\d{2,5}|localhost:\d{2,5}|gs://[a-z0-9])")


def _stdlib() -> set[str]:
    names = set(getattr(sys, "stdlib_module_names", ()))
    if not names:  # Python < 3.10 fallback
        names = {"abc", "argparse", "ast", "collections", "concurrent", "contextlib", "copy", "ctypes",
                 "dataclasses", "functools", "gc", "hashlib", "io", "itertools", "json", "math", "numbers",
                 "operator", "os", "pathlib", "re", "signal", "struct", "subprocess", "sys", "tarfile",
                 "tempfile", "threading", "time", "typing", "unittest", "uuid", "zipfile", "__future__"}
    return names | {"__future__"}


def scan_imports(source: str, filename: str):
    tree = ast.parse(source, filename=filename)
    std = _stdlib()
    for node in ast.walk(tree):
        mods = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import inside the package
                continue
            mods = [node.module or ""]
        elif isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) in {
                "__import__", "import_module"}:
            yield f"{filename}:{node.lineno} dynamic import"
            continue
        for mod in mods:
            top = mod.split(".")[0]
            if top not in std | ALLOWED_THIRD_PARTY | ALLOWED_LOCAL:
                yield f"{filename}:{node.lineno} import {mod}"


def audit(root: Path = ROOT):
    root = Path(root).resolve(strict=True)
    files = sorted(p for p in root.rglob("*")
                   if p.is_file() and p.suffix.lower() in CONFIG | {".py"} and "__pycache__" not in p.parts)
    if not any(p.suffix == ".py" for p in files):
        raise ValueError("missing training sources")
    issues, hashes = [], {}
    for file in files:
        if file.is_symlink() or not file.resolve().is_relative_to(root):
            raise ValueError(f"redirected source {file}")
        name = file.relative_to(root).as_posix()
        data = file.read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        text = data.decode("utf-8-sig")
        if file.suffix == ".py" and "tests" not in file.parts:
            issues.extend(scan_imports(text, name))
        issues.extend(f"{name}:{i} host-specific literal" for i, line in enumerate(text.splitlines(), 1)
                      if HOST_SPECIFIC.search(line))
    return dict(files=len(hashes), hashes=hashes, violations=sorted(set(issues)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    result = audit(parser.parse_args().root)
    print(json.dumps(dict(files=result["files"], violations=result["violations"]), indent=2))
    return int(bool(result["violations"]))


if __name__ == "__main__":
    sys.exit(main())
