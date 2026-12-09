"""Zero-GT 4-View Cross-Modal Display Formula MBR Consensus.

Implements a deterministic, benchmark-agnostic Minimum Bayes Risk (MBR) consensus
module for display equations (``$$ ... $$``) across up to four independent visual
views of the same document page:

- ``v1``: Primary 1.0x full-page parse (protected baseline; never overwritten lightly).
- ``v2f``: Alternate full-page parse (e.g., ~4.5 MP / 1.5x view).
- ``v2h``: High-resolution full-page parse (e.g., ~8.3 MP / 1.55x view).
- ``v3``: High-resolution isolated formula crop parse (e.g., 2.2x crop view).

All decisions rely strictly on visually-identical LaTeX canonicalization, balanced
LaTeX syntax verification, cross-modal consensus tiers (``T1_v2h+v3``, ``T1_v2f+v3``,
``T2_v2h+v2f`` with ``v3`` veto guard), length-ratio bounds, and sibling-equation
collision rejection — zero ground-truth peeking, zero dataset heuristics, and pure
Python stdlib (zero ``numpy``/``cv2``/``onnxruntime`` dependencies).
"""

from __future__ import annotations

import collections
import difflib
import re
from collections.abc import Sequence
from dataclasses import dataclass

FormulaViewInput = str | Sequence[str] | None

_DISP_FORMULA_RE = re.compile(r"\$\$([\s\S]*?)\$\$")
_OUTER_DELIM_RE = re.compile(r"^\s*(?:\$\$|\\\[|\$)|\s*(?:\$\$|\\\]|\$)\s*$")
_BMATRIX_OPEN_RE = re.compile(r"\\left\s*\[\s*\\begin\{(?:matrix|array)\}(?:\{[^}]*\})?")
_BMATRIX_CLOSE_RE = re.compile(r"\\end\{(?:matrix|array)\}\s*\\right\s*\]")
_PMATRIX_OPEN_RE = re.compile(r"\\left\s*\(\s*\\begin\{(?:matrix|array)\}(?:\{[^}]*\})?")
_PMATRIX_CLOSE_RE = re.compile(r"\\end\{(?:matrix|array)\}\s*\\right\s*\)")
_VMATRIX_OPEN_RE = re.compile(r"\\left\s*\|\s*\\begin\{(?:matrix|array)\}(?:\{[^}]*\})?")
_VMATRIX_CLOSE_RE = re.compile(r"\\end\{(?:matrix|array)\}\s*\\right\s*\|")
_ALIGN_ENV_RE = re.compile(r"\\(?:begin|end)\{(?:align\*?|aligned)\}")
_FONT_WRAPPER_RE = re.compile(
    r"\\(?:mathrm|mathbf|mathit|text|operatorname\*?|boldsymbol|rm|bf|mathfrak)\s*\{([^{}]*)\}"
)
_COSMETIC_SIZE_SPACE_RE = re.compile(
    r"\\(?:left|right|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr|biggl|biggr|"
    r"displaystyle|textstyle|limits|nolimits|quad|qquad|,|;|!|:|~)"
)
_SINGLE_CHAR_GROUP_RE = re.compile(r"\{([a-zA-Z0-9])\}")
_WS_RE = re.compile(r"\s+")
_BEGIN_ENV_RE = re.compile(r"\\begin\{([^}]+)\}")
_END_ENV_RE = re.compile(r"\\end\{([^}]+)\}")
_LEFT_DELIM_RE = re.compile(r"\\left(?![a-zA-Z])")
_RIGHT_DELIM_RE = re.compile(r"\\right(?![a-zA-Z])")


@dataclass(frozen=True)
class FormulaMbrConfig:
    """Verified zero-GT 4-View Display Formula MBR thresholds."""

    min_canon_len: int = 5
    t1_min_agree: float = 0.96
    t2_min_agree: float = 0.985
    min_margin: float = 0.005
    min_v1_sim: float = 0.55
    max_v1_sim: float = 0.990
    min_len_ratio: float = 0.85
    max_len_ratio: float = 1.25
    sibling_margin: float = 0.03
    v3_veto_tol: float = 0.005


DEFAULT_FORMULA_MBR_CONFIG = FormulaMbrConfig()


@dataclass(frozen=True)
class FormulaMbrDecision:
    """Deterministic decision returned by ``evaluate_formula_mbr``."""

    accepted: bool
    selected_latex: str
    tier: str | None = None
    reason: str = "no_consensus"
    pair_sim: float = 0.0
    v1_cand_sim: float = 0.0
    v1_corrob_sim: float = 0.0
    corroborator_latex: str = ""


@dataclass(frozen=True)
class FormulaMbrPageEvent:
    """Page-level replacement telemetry produced by ``apply_multiview_formula_mbr_to_markdown``."""

    eq_idx: int
    tier: str
    pair_sim: float
    v1_cand_sim: float
    v1_corrob_sim: float
    old_latex: str
    new_latex: str


def canonicalize_display_formula_latex(latex: str) -> str:
    """Normalize visually-identical cosmetic LaTeX synonyms for invariant similarity scoring."""
    s = _OUTER_DELIM_RE.sub("", (latex or "").strip())
    s = s.replace(r"^{\prime}", "'").replace(r"\prime", "'")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(r"\leqslant", r"\leq").replace(r"\geqslant", r"\geq")
    s = s.replace(r"\ldots", r"\cdots").replace(r"\dots", r"\cdots")
    s = s.replace(r"\lbrack", "[").replace(r"\rbrack", "]").replace(r"\mid", "|")
    s = s.replace(r"\stackrel", r"\overset").replace(r"\widehat", r"\hat").replace(r"\widetilde", r"\tilde")
    s = s.replace(r"\overset{\circ}", r"\mathring").replace(r"^{\top}", r"^\top")
    s = _BMATRIX_OPEN_RE.sub(r"\\begin{bmatrix}", s)
    s = _BMATRIX_CLOSE_RE.sub(r"\\end{bmatrix}", s)
    s = _PMATRIX_OPEN_RE.sub(r"\\begin{pmatrix}", s)
    s = _PMATRIX_CLOSE_RE.sub(r"\\end{pmatrix}", s)
    s = _VMATRIX_OPEN_RE.sub(r"\\begin{vmatrix}", s)
    s = _VMATRIX_CLOSE_RE.sub(r"\\end{vmatrix}", s)
    s = _ALIGN_ENV_RE.sub("", s)
    for _ in range(3):
        s = _FONT_WRAPPER_RE.sub(r"\1", s)
    s = _COSMETIC_SIZE_SPACE_RE.sub("", s)
    s = s.replace(r"\ ", "").replace("~", "")
    s = _SINGLE_CHAR_GROUP_RE.sub(r"\1", s)
    return _WS_RE.sub("", s)


def is_valid_balanced_latex(latex: str) -> bool:
    """Verify escape-aware ``{}`` braces, ``\\begin/\\end`` counts, and ``\\left/\\right`` balance."""
    if not latex or not latex.strip():
        return False
    depth = 0
    i = 0
    n = len(latex)
    while i < n:
        if latex[i] == "\\":
            i += 2
            continue
        if latex[i] == "{":
            depth += 1
        elif latex[i] == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    if depth != 0:
        return False
    begs = _BEGIN_ENV_RE.findall(latex)
    ends = _END_ENV_RE.findall(latex)
    if len(begs) != len(ends) or collections.Counter(begs) != collections.Counter(ends):
        return False
    return len(_LEFT_DELIM_RE.findall(latex)) == len(_RIGHT_DELIM_RE.findall(latex))


def formula_canonical_similarity(a: str, b: str) -> float:
    """Compute canonicalized LaTeX sequence similarity in ``[0.0, 1.0]``."""
    na = canonicalize_display_formula_latex(a)
    nb = canonicalize_display_formula_latex(b)
    return difflib.SequenceMatcher(None, na, nb).ratio() if (na and nb) else 0.0


def extract_display_formulas(markdown: str) -> list[str]:
    """Extract stripped display formula bodies (``$$ ... $$``) from Markdown in reading order."""
    return [m.group(1).strip() for m in _DISP_FORMULA_RE.finditer(markdown or "")]


def _resolve_view_candidate(v1: str, view_input: FormulaViewInput) -> str:
    if view_input is None:
        return ""
    if isinstance(view_input, str):
        return view_input.strip()
    non_empty = [item for item in view_input if item]
    if not non_empty:
        return ""
    return max(non_empty, key=lambda x: formula_canonical_similarity(v1, x))


def _pair_beats_v1(v1: str, a: str, b: str, *, min_agree: float, cfg: FormulaMbrConfig) -> bool:
    if not a or not b:
        return False
    sab = formula_canonical_similarity(a, b)
    s1a = formula_canonical_similarity(v1, a)
    s1b = formula_canonical_similarity(v1, b)
    return (
        sab >= min_agree
        and sab > max(s1a, s1b) + cfg.min_margin
        and cfg.min_v1_sim <= min(s1a, s1b)
        and max(s1a, s1b) < cfg.max_v1_sim
    )


def _select_consensus_tier(
    v1: str,
    b2f: str,
    b2h: str,
    b3: str,
    cfg: FormulaMbrConfig,
) -> tuple[str | None, str | None, str | None, str]:
    if _pair_beats_v1(v1, b2h, b3, min_agree=cfg.t1_min_agree, cfg=cfg):
        return b2h, b3, "T1_v2h+v3", "ok"
    if _pair_beats_v1(v1, b2f, b3, min_agree=cfg.t1_min_agree, cfg=cfg):
        return b2f, b3, "T1_v2f+v3", "ok"
    if _pair_beats_v1(v1, b2h, b2f, min_agree=cfg.t2_min_agree, cfg=cfg):
        if b3 and formula_canonical_similarity(b2h, b3) < formula_canonical_similarity(v1, b3) - cfg.v3_veto_tol:
            return None, None, None, "v3_veto"
        return b2h, b2f, "T2_v2h+v2f", "ok"
    return None, None, None, "no_consensus"


def evaluate_formula_mbr(
    v1: str,
    v2f: FormulaViewInput,
    v2h: FormulaViewInput,
    v3: FormulaViewInput,
    sibling_formulas: Sequence[str] = (),
    config: FormulaMbrConfig = DEFAULT_FORMULA_MBR_CONFIG,
) -> FormulaMbrDecision:
    """Evaluate 4-view cross-modal display-formula MBR consensus against baseline ``v1``.

    Accepts either a single aligned LaTeX string or a sequence of page-level formula
    strings for each auxiliary view (``v2f``, ``v2h``, ``v3``). Always returns ``v1``
    unchanged when any consensus, syntax, length-ratio, or sibling-collision gate fails.
    """
    c1 = canonicalize_display_formula_latex(v1)
    if len(c1) < config.min_canon_len:
        return FormulaMbrDecision(accepted=False, selected_latex=v1, reason="too_short")

    b2f = _resolve_view_candidate(v1, v2f)
    b2h = _resolve_view_candidate(v1, v2h)
    b3 = _resolve_view_candidate(v1, v3)
    cand, corr, tier, select_reason = _select_consensus_tier(v1, b2f, b2h, b3, config)
    if cand is None or corr is None or tier is None:
        return FormulaMbrDecision(accepted=False, selected_latex=v1, reason=select_reason)

    if not is_valid_balanced_latex(cand) or not is_valid_balanced_latex(corr):
        return FormulaMbrDecision(accepted=False, selected_latex=v1, reason="invalid_latex")

    cc = canonicalize_display_formula_latex(cand)
    if cc == c1:
        return FormulaMbrDecision(accepted=False, selected_latex=v1, reason="identical_canonical")

    len_ratio = len(cc) / float(max(1, len(c1)))
    if not (config.min_len_ratio <= len_ratio <= config.max_len_ratio):
        return FormulaMbrDecision(accepted=False, selected_latex=v1, reason="length_ratio_guard")

    s1c = formula_canonical_similarity(v1, cand)
    s1r = formula_canonical_similarity(v1, corr)
    if any(
        formula_canonical_similarity(cand, sib) >= s1c - config.sibling_margin
        or formula_canonical_similarity(corr, sib) >= s1r - config.sibling_margin
        for sib in sibling_formulas
    ):
        return FormulaMbrDecision(accepted=False, selected_latex=v1, reason="sibling_collision")

    return FormulaMbrDecision(
        accepted=True,
        selected_latex=cand,
        tier=tier,
        reason="ok",
        pair_sim=formula_canonical_similarity(cand, corr),
        v1_cand_sim=s1c,
        v1_corrob_sim=s1r,
        corroborator_latex=corr,
    )


def apply_multiview_formula_mbr_to_markdown(
    v1_markdown: str,
    *,
    v2f_formulas: Sequence[str] = (),
    v2h_formulas: Sequence[str] = (),
    v3_formulas: Sequence[str] = (),
    config: FormulaMbrConfig | None = None,
) -> tuple[str, list[FormulaMbrPageEvent]]:
    """Apply 4-view display-formula MBR in place across all ``$$...$$`` blocks on a page."""
    cfg = config or FormulaMbrConfig()
    matches = list(_DISP_FORMULA_RE.finditer(v1_markdown or ""))
    if not matches:
        return v1_markdown, []
    v1s = [m.group(1).strip() for m in matches]
    v3_clean = [x for x in v3_formulas if x]

    replacements: list[tuple[int, int, str, int, str, FormulaMbrDecision]] = []
    for idx, match in enumerate(matches):
        f1 = v1s[idx]
        siblings = [fo for j, fo in enumerate(v1s) if j != idx]
        decision = evaluate_formula_mbr(f1, v2f_formulas, v2h_formulas, v3_clean, sibling_formulas=siblings, config=cfg)
        if decision.accepted:
            replacements.append((match.start(1), match.end(1), decision.selected_latex, idx, f1, decision))

    if not replacements:
        return v1_markdown, []

    updated = v1_markdown
    events: list[FormulaMbrPageEvent] = []
    for start, end, new_body, idx, old_body, decision in reversed(replacements):
        raw_inner = v1_markdown[start:end]
        lead = raw_inner[: len(raw_inner) - len(raw_inner.lstrip())]
        trail = raw_inner[len(raw_inner.rstrip()) :]
        updated = updated[:start] + lead + new_body + trail + updated[end:]
        events.append(
            FormulaMbrPageEvent(
                eq_idx=idx,
                tier=decision.tier or "",
                pair_sim=decision.pair_sim,
                v1_cand_sim=decision.v1_cand_sim,
                v1_corrob_sim=decision.v1_corrob_sim,
                old_latex=old_body,
                new_latex=new_body,
            )
        )
    return updated, events


__all__ = [
    "FormulaViewInput",
    "FormulaMbrConfig",
    "DEFAULT_FORMULA_MBR_CONFIG",
    "FormulaMbrDecision",
    "FormulaMbrPageEvent",
    "canonicalize_display_formula_latex",
    "is_valid_balanced_latex",
    "formula_canonical_similarity",
    "extract_display_formulas",
    "evaluate_formula_mbr",
    "apply_multiview_formula_mbr_to_markdown",
]
