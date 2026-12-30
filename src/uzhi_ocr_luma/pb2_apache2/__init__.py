"""Uzhi Clean Apache-2.0 Document Parser & Open-Weight ParseBench-2 Engine.

Strict compliance guarantees (verified by `compliance_gate.py`):
  - 100% Apache-2.0 / BSD / MIT dependencies (`pypdfium2`, `Pillow`, `numpy`).
  - ZERO `fitz` / PyMuPDF (AGPL-3.0) imports anywhere.
  - ZERO subset-name routing, ZERO filename heuristics, ZERO benchmark-specific phrases.
  - 100% cold-start reproducible from a single published open weight + this open-source code.
"""

from __future__ import annotations

from .parsebench_provider import UzhiCleanApache2Provider

LICENSE = "Apache-2.0"
ZERO_PYMUPDF = True
ZERO_SUBSET_ROUTING = True

__all__ = ["LICENSE", "ZERO_PYMUPDF", "ZERO_SUBSET_ROUTING", "UzhiCleanApache2Provider"]
