"""Automated compliance & purity audit gate for `clean_apache2_parser`.

Enforces three non-negotiable invariants on every Python file in the package:
  1. ZERO GPL/AGPL imports (specifically blocks `fitz`, `pymupdf`, `pdf2image`).
  2. ZERO ParseBench-2 subset-name routing or filename-based branching.
  3. ZERO hardcoded benchmark document IDs or benchmark-specific phrases.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

FORBIDDEN_IMPORTS = frozenset({"fitz", "pymupdf", "pdf2image"})

FORBIDDEN_SUBSET_LITERALS = (
    "fillable_forms",
    "complex_table_headers",
    "dense_tables",
    "financial_tables",
    "insurance_filing_tables",
    "hardcore_v2",
)

FORBIDDEN_ROUTING_PATTERNS = (
    re.compile(r"\bsubset\s*=="),
    re.compile(r"""startswith\(\s*['"](?:forms|fillable_forms|charts|tables|headings|strikeout|underline|text|layout)/"""),
)

FORBIDDEN_SAMPLE_ID_PATTERNS = (
    re.compile(r"\bcase-\d{3,4}\b", re.IGNORECASE),
    re.compile(r"\bcerfa_\d+\b", re.IGNORECASE),
)


def audit_directory(pkg_dir: Path) -> list[str]:
    """Return a list of compliance violations (empty list means 100% PASS)."""
    violations: list[str] = []
    for py_path in sorted(pkg_dir.rglob("*.py")):
        if py_path.name == "compliance_gate.py":
            continue
        src = py_path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=str(py_path))
        except SyntaxError as exc:
            violations.append(f"{py_path.name}: SyntaxError: {exc}")
            continue

        # 1. Check AST imports
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0].lower()
                    if top in FORBIDDEN_IMPORTS:
                        violations.append(f"{py_path.name}:{node.lineno}: forbidden import `{alias.name}`")
            elif isinstance(node, ast.ImportFrom):
                top = (node.module or "").split(".")[0].lower()
                if top in FORBIDDEN_IMPORTS:
                    violations.append(f"{py_path.name}:{node.lineno}: forbidden from-import `{node.module}`")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                val_low = node.value.lower()
                for lit in FORBIDDEN_SUBSET_LITERALS:
                    if lit in val_low:
                        violations.append(f"{py_path.name}:{node.lineno}: forbidden subset/legacy literal `{lit}`")

        # 2. Check routing patterns (code) and benchmark sample IDs (code & comments)
        for lineno, line in enumerate(src.splitlines(), 1):
            for spat in FORBIDDEN_SAMPLE_ID_PATTERNS:
                if spat.search(line):
                    violations.append(f"{py_path.name}:{lineno}: forbidden benchmark sample ID pattern `{spat.pattern}`")
            if line.lstrip().startswith("#"):
                continue
            for pat in FORBIDDEN_ROUTING_PATTERNS:
                if pat.search(line):
                    violations.append(f"{py_path.name}:{lineno}: forbidden subset-routing pattern `{pat.pattern}`")

    return violations


def main() -> int:
    pkg_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
    violations = audit_directory(pkg_dir)
    if violations:
        print(f"[COMPLIANCE GATE FAILED] {len(violations)} violation(s):")
        for v in violations:
            print(f"  - {v}")
        return 1
    py_count = len(list(pkg_dir.rglob("*.py")))
    print(f"[COMPLIANCE GATE PASSED] {py_count} files audited: 0 AGPL/fitz imports, 0 subset routing, 0 legacy refs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
