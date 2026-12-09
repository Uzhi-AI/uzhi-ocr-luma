"""Zero-GT canonical-HTML multi-view table MBR consensus & safety gate.

Implements a deterministic, benchmark-agnostic multi-view Minimum Bayes Risk (MBR)
consensus cascade for HTML table candidates produced across independent visual views:

- ``v1``: Primary full-page parse (protected baseline; never overwritten lightly).
- ``v2f``: Alternate full-page parse (e.g., alternate resolution / perturbation).
- ``v2h``: High-resolution full-page parse (e.g., 8.29 MP full-page view).
- ``v2c``: Base-model high-resolution polygon table crop parse.
- ``v3``: Hot-swap single-table crop specialist LoRA parse (via ``TABLE_CROP_PROMPT``),
  with optional missing-crop fallback (``v3_fallback``, e.g., ``f11_soup35``).

Extends the 5-pillar ``DEFAULT_KNOCKOUT_V5_STAGES`` cascade with:
1. Universal symmetric ``H3`` row-inflation guard (``max_tr_ratio=1.25`` when ``orig_tr >= 3``);
2. Stage 7 ``precision_band_true_mbr_vjudge`` (Precision-Band ``[0.90, 0.995)`` True-MBR
   dominance intersected with pairwise visual judge margin ``tau_strict=4.10``);
3. Optional missing-crop fallback (``resolve_crop_fallback``) when ``v3`` is missing/empty.

All decisions rely strictly on observable HTML structure, canonical-HTML pairwise
consensus, numeric/character preservation, and optional visual judge / render-back
signals — zero ground-truth peeking and zero dataset-specific heuristics.
"""

from __future__ import annotations

import html as html_lib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, NamedTuple

TABLE_CROP_PROMPT = (
    "Parse the table in this cropped image into a single valid HTML <table>...</table> "
    "preserving every row, column, header, colspan, rowspan, inline LaTeX formula, and exact visible text. "
    "Output only the HTML table."
)

_RAW_TR_RE = re.compile(r"<tr\b", re.IGNORECASE)
_EMPTY_TR_RE = re.compile(r"<tr\b[^>]*>\s*</tr>", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_VIEW_KEYS = ("v2f", "v2h", "v2c", "v3")
_EXTRA_VIEW_KEYS = ("v3_fallback",)
_FULLPAGE_VIEWS = frozenset({"v2f", "v2h"})
_CROP_VIEWS = frozenset({"v2c", "v3"})
_SKIP_WRAPPER_TAGS = frozenset({"html", "body", "thead", "tbody", "tfoot", "colgroup", "col"})
_BLOCK_BREAK_TAGS = frozenset({"br", "p", "div", "li", "hr"})


def count_raw_tr(table_html: str) -> int:
    """Count raw ``<tr>`` start tags without dropping empty all-rowspan header rows."""
    return len(_RAW_TR_RE.findall(table_html or ""))


def has_empty_tr(table_html: str) -> bool:
    """Return True if the HTML table contains an empty ``<tr></tr>`` row."""
    return bool(_EMPTY_TR_RE.search(table_html or ""))


def _parse_positive_span(raw_val: str | None) -> int:
    if not raw_val:
        return 1
    m = re.match(r"^\s*(\d+)", raw_val)
    if not m:
        return 1
    val = int(m.group(1))
    return val if val > 1 else 1


class _CanonicalTableHTMLParser(HTMLParser):
    """Pure-stdlib HTML table canonicalizer stripping cosmetic noise."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[tuple[str, int, int, str]]]] = []
        self._cur_table: list[list[tuple[str, int, int, str]]] | None = None
        self._cur_row: list[tuple[str, int, int, str]] | None = None
        self._cur_cell_tag: str | None = None
        self._cur_colspan: int = 1
        self._cur_rowspan: int = 1
        self._cur_buf: list[str] = []

    def _flush_cell(self) -> None:
        if self._cur_cell_tag is None:
            return
        if self._cur_row is None:
            if self._cur_table is None:
                self._cur_table = []
            self._cur_row = []
        text = _WS_RE.sub(" ", "".join(self._cur_buf).replace("\xa0", " ")).strip()
        self._cur_row.append((self._cur_cell_tag, self._cur_colspan, self._cur_rowspan, text))
        self._cur_cell_tag = None
        self._cur_colspan = 1
        self._cur_rowspan = 1
        self._cur_buf = []

    def _flush_row(self) -> None:
        self._flush_cell()
        if self._cur_row is not None:
            if self._cur_table is None:
                self._cur_table = []
            self._cur_table.append(self._cur_row)
            self._cur_row = None

    def _flush_table(self) -> None:
        self._flush_row()
        if self._cur_table is not None:
            self.tables.append(self._cur_table)
            self._cur_table = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _SKIP_WRAPPER_TAGS:
            return
        if t == "table":
            if self._cur_table is not None:
                self._flush_table()
            self._cur_table = []
        elif t == "tr":
            if self._cur_table is None:
                self._cur_table = []
            if self._cur_row is not None:
                self._flush_row()
            self._cur_row = []
        elif t in ("td", "th"):
            if self._cur_table is None:
                self._cur_table = []
            if self._cur_row is None:
                self._cur_row = []
            if self._cur_cell_tag is not None:
                self._flush_cell()
            attr_map = {k.lower(): v for k, v in attrs}
            self._cur_cell_tag = t
            self._cur_colspan = _parse_positive_span(attr_map.get("colspan"))
            self._cur_rowspan = _parse_positive_span(attr_map.get("rowspan"))
            self._cur_buf = []
        elif t in _BLOCK_BREAK_TAGS and self._cur_cell_tag is not None:
            self._cur_buf.append(" ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _BLOCK_BREAK_TAGS and self._cur_cell_tag is not None:
            self._cur_buf.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th"):
            self._flush_cell()
        elif t == "tr":
            self._flush_row()
        elif t == "table":
            self._flush_table()
        elif t in ("p", "div", "li") and self._cur_cell_tag is not None:
            self._cur_buf.append(" ")

    def handle_data(self, data: str) -> None:
        if self._cur_cell_tag is not None and data:
            self._cur_buf.append(data)

    def render(self) -> str:
        self._flush_table()
        parts: list[str] = []
        for rows in self.tables:
            row_strs: list[str] = []
            for cells in rows:
                cell_strs: list[str] = []
                for ctag, cs, rs, txt in cells:
                    attr_bits: list[str] = []
                    if cs > 1:
                        attr_bits.append(f'colspan="{cs}"')
                    if rs > 1:
                        attr_bits.append(f'rowspan="{rs}"')
                    attr_str = f" {' '.join(attr_bits)}" if attr_bits else ""
                    escaped = html_lib.escape(txt, quote=False)
                    cell_strs.append(f"<{ctag}{attr_str}>{escaped}</{ctag}>")
                row_strs.append(f"<tr>{''.join(cell_strs)}</tr>")
            parts.append(f"<table>{''.join(row_strs)}</table>")
        return "".join(parts)


def canonicalize_table_html(table_html: str) -> str:
    """Canonicalize an HTML table deterministically for cosmetic-noise-free similarity.

    Strips cosmetic attributes (``border``, ``style``, ``class``, ``width``, etc.) and
    section wrappers (``<thead>``, ``<tbody>``, ``<tfoot>``), normalizes ``<br>`` and
    whitespace runs to single spaces, and preserves ``<table>``, ``<tr>`` (including
    empty all-rowspan rows), ``<td>``, ``<th>``, ``colspan``, ``rowspan``, and cell text.
    """
    raw = (table_html or "").strip()
    if not raw:
        return ""
    if "<table" not in raw.lower() and "<tr" not in raw.lower():
        return _WS_RE.sub(" ", raw.replace("\xa0", " ")).strip()
    parser = _CanonicalTableHTMLParser()
    parser.feed(raw)
    parser.close()
    rendered = parser.render()
    return rendered if rendered else _WS_RE.sub(" ", raw.replace("\xa0", " ")).strip()


@dataclass
class TableCandidateView:
    """Observable structural & fidelity metrics for one candidate table view."""

    html: str
    best_sim: float = 1.0
    sim_margin: float = 1.0
    is_sibling_dup: bool = False
    cand_span_balance_ok: bool = True
    cand_is_ragged: bool = False
    cand_tr_cnt: int | None = None
    cand_toks: int = 0
    char_pres: float = 1.0
    num_pres: float = 1.0
    p_nums: int = 0
    len_ratio: float = 1.0
    cand_col_collapse: bool = False
    rvis_delta: float | None = None

    def __post_init__(self) -> None:
        if self.cand_tr_cnt is None:
            self.cand_tr_cnt = count_raw_tr(self.html)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> TableCandidateView:
        html_str = str(raw.get("html", "") or "")
        tr_val = raw.get("cand_tr_cnt")
        rvis_raw = raw.get("rvis_delta")
        return cls(
            html=html_str,
            best_sim=float(raw.get("best_sim", 1.0)),
            sim_margin=float(raw.get("sim_margin", 1.0)),
            is_sibling_dup=bool(raw.get("is_sibling_dup", False)),
            cand_span_balance_ok=bool(raw.get("cand_span_balance_ok", True)),
            cand_is_ragged=bool(raw.get("cand_is_ragged", False)),
            cand_tr_cnt=int(tr_val) if tr_val is not None else count_raw_tr(html_str),
            cand_toks=int(raw.get("cand_toks", 0)),
            char_pres=float(raw.get("char_pres", 1.0)),
            num_pres=float(raw.get("num_pres", 1.0)),
            p_nums=int(raw.get("p_nums", 0)),
            len_ratio=float(raw.get("len_ratio", 1.0)),
            cand_col_collapse=bool(raw.get("cand_col_collapse", False)),
            rvis_delta=float(rvis_raw) if rvis_raw is not None else None,
        )


@dataclass(frozen=True)
class VisualJudgeCandidateScore:
    """Pairwise visual judge telemetry comparing one candidate view against ``v1``."""

    sym_margin: float = 0.0
    both_agree_cand: bool = False
    eligible: bool = True

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> VisualJudgeCandidateScore:
        return cls(
            sym_margin=float(raw.get("sym_margin", 0.0)),
            both_agree_cand=bool(raw.get("both_agree_cand", False)),
            eligible=bool(raw.get("eligible", True)),
        )


def _coerce_vjudge_scores(raw: Mapping[str, Any]) -> dict[str, VisualJudgeCandidateScore]:
    src = raw.get("vjudge_scores")
    if not isinstance(src, Mapping):
        vj = raw.get("vjudge")
        if isinstance(vj, Mapping) and isinstance(vj.get("candidates"), Mapping):
            src = vj.get("candidates")
        elif isinstance(raw.get("candidates"), Mapping):
            src = raw.get("candidates")
    if not isinstance(src, Mapping):
        return {}
    out: dict[str, VisualJudgeCandidateScore] = {}
    for k, v in src.items():
        if isinstance(v, VisualJudgeCandidateScore):
            out[str(k)] = v
        elif isinstance(v, Mapping):
            out[str(k)] = VisualJudgeCandidateScore.from_mapping(v)
    return out


@dataclass
class TableMbrRecord:
    """Per-table multi-view consensus input record (100% GT-free observables)."""

    v1_html: str
    table_idx: int = 0
    n_pp_tbls: int = 1
    n_md_tbls: int = 1
    orig_cells: int = 0
    orig_strict_syn: bool = True
    orig_is_ragged: bool = False
    orig_tr_cnt: int | None = None
    orig_has_empty_tr: bool | None = None
    orig_toks: int = 0
    orig_col_collapse: bool = False
    views: dict[str, TableCandidateView] = field(default_factory=dict)
    pair_T: dict[str, float] = field(default_factory=dict)
    pair_S: dict[str, float] = field(default_factory=dict)
    canon_T: dict[str, float] = field(default_factory=dict)
    canon_S: dict[str, float] = field(default_factory=dict)
    vjudge_scores: dict[str, VisualJudgeCandidateScore] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.orig_tr_cnt is None:
            self.orig_tr_cnt = count_raw_tr(self.v1_html)
        if self.orig_has_empty_tr is None:
            self.orig_has_empty_tr = has_empty_tr(self.v1_html)

    def get_view(self, view_key: str) -> TableCandidateView | None:
        return self.views.get(view_key)

    def get_view_html(self, view_key: str) -> str:
        if view_key == "v1":
            return self.v1_html
        cand = self.views.get(view_key)
        return cand.html if cand is not None else ""

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> TableMbrRecord:
        v1_html = str(raw.get("v1_html", "") or "")
        views: dict[str, TableCandidateView] = {}
        raw_views = raw.get("views")
        if isinstance(raw_views, Mapping):
            for k, v in raw_views.items():
                if isinstance(v, TableCandidateView):
                    views[str(k)] = v
                elif isinstance(v, Mapping):
                    views[str(k)] = TableCandidateView.from_mapping(v)
        for k in (*_VIEW_KEYS, *_EXTRA_VIEW_KEYS):
            v = raw.get(k)
            if v is None or k in views:
                continue
            if isinstance(v, TableCandidateView):
                views[k] = v
            elif isinstance(v, Mapping):
                views[k] = TableCandidateView.from_mapping(v)

        orig_tr_raw = raw.get("orig_tr_cnt")
        orig_empty_raw = raw.get("orig_has_empty_tr")
        return cls(
            v1_html=v1_html,
            table_idx=int(raw.get("table_idx", 0)),
            n_pp_tbls=int(raw.get("n_pp_tbls", 1)),
            n_md_tbls=int(raw.get("n_md_tbls", 1)),
            orig_cells=int(raw.get("orig_cells", 0)),
            orig_strict_syn=bool(raw.get("orig_strict_syn", True)),
            orig_is_ragged=bool(raw.get("orig_is_ragged", False)),
            orig_tr_cnt=int(orig_tr_raw) if orig_tr_raw is not None else count_raw_tr(v1_html),
            orig_has_empty_tr=bool(orig_empty_raw) if orig_empty_raw is not None else has_empty_tr(v1_html),
            orig_toks=int(raw.get("orig_toks", 0)),
            orig_col_collapse=bool(raw.get("orig_col_collapse", False)),
            views=views,
            pair_T={str(k): float(v) for k, v in (raw.get("pair_T") or {}).items()},
            pair_S={str(k): float(v) for k, v in (raw.get("pair_S") or {}).items()},
            canon_T={str(k): float(v) for k, v in (raw.get("canon_T") or {}).items()},
            canon_S={str(k): float(v) for k, v in (raw.get("canon_S") or {}).items()},
            vjudge_scores=_coerce_vjudge_scores(raw),
            metadata=dict(raw.get("metadata") or {}),
        )


class MbrDecision(NamedTuple):
    """Deterministic multi-view table MBR consensus decision."""

    record: TableMbrRecord
    winner_view: str
    reason: str

    @property
    def winner_html(self) -> str:
        return self.record.get_view_html(self.winner_view)


def _coerce_record(rec: TableMbrRecord | Mapping[str, Any]) -> TableMbrRecord:
    return rec if isinstance(rec, TableMbrRecord) else TableMbrRecord.from_mapping(rec)


def _coerce_candidate(cand: TableCandidateView | Mapping[str, Any] | None) -> TableCandidateView | None:
    if cand is None or isinstance(cand, TableCandidateView):
        return cand
    return TableCandidateView.from_mapping(cand)


def _get_pair_score(pair_map: Mapping[str, float], a: str, b: str) -> float | None:
    if a == b:
        return 1.0
    val = pair_map.get(f"{a}_{b}")
    if val is not None:
        return float(val)
    val_rev = pair_map.get(f"{b}_{a}")
    return float(val_rev) if val_rev is not None else None


def _remap_pair_map_for_fallback(
    pair_map: Mapping[str, float],
    *,
    primary_key: str,
    fallback_key: str,
) -> dict[str, float]:
    out = dict(pair_map)
    for other in ("v1", *_VIEW_KEYS):
        if other == primary_key:
            continue
        score = _get_pair_score(pair_map, fallback_key, other)
        if score is not None and _get_pair_score(out, primary_key, other) is None:
            out[f"{other}_{primary_key}"] = score
    return out


def resolve_crop_fallback(
    rec: TableMbrRecord | Mapping[str, Any],
    *,
    primary_key: str = "v3",
    fallback_key: str = "v3_fallback",
) -> TableMbrRecord:
    """Fill a missing/empty primary crop view (e.g. ``v3``) from a fallback crop (e.g. ``f11_soup35``).

    Never overwrites a non-empty primary crop view and never mutates the caller's record.
    """
    r = _coerce_record(rec)
    primary = r.get_view(primary_key)
    fallback = r.get_view(fallback_key)
    if (primary is not None and primary.html.strip()) or fallback is None or not fallback.html.strip():
        return r

    new_views = dict(r.views)
    new_views[primary_key] = fallback
    new_vjudge = dict(r.vjudge_scores)
    if primary_key not in new_vjudge and fallback_key in new_vjudge:
        new_vjudge[primary_key] = new_vjudge[fallback_key]
    new_meta = dict(r.metadata)
    new_meta["v3_source"] = fallback_key
    return TableMbrRecord(
        v1_html=r.v1_html,
        table_idx=r.table_idx,
        n_pp_tbls=r.n_pp_tbls,
        n_md_tbls=r.n_md_tbls,
        orig_cells=r.orig_cells,
        orig_strict_syn=r.orig_strict_syn,
        orig_is_ragged=r.orig_is_ragged,
        orig_tr_cnt=r.orig_tr_cnt,
        orig_has_empty_tr=r.orig_has_empty_tr,
        orig_toks=r.orig_toks,
        orig_col_collapse=r.orig_col_collapse,
        views=new_views,
        pair_T=_remap_pair_map_for_fallback(r.pair_T, primary_key=primary_key, fallback_key=fallback_key),
        pair_S=_remap_pair_map_for_fallback(r.pair_S, primary_key=primary_key, fallback_key=fallback_key),
        canon_T=_remap_pair_map_for_fallback(r.canon_T, primary_key=primary_key, fallback_key=fallback_key),
        canon_S=_remap_pair_map_for_fallback(r.canon_S, primary_key=primary_key, fallback_key=fallback_key),
        vjudge_scores=new_vjudge,
        metadata=new_meta,
    )


def _select_pair_maps(
    rec: TableMbrRecord,
    stage: Mapping[str, Any],
) -> tuple[Mapping[str, float], Mapping[str, float]]:
    if bool(stage.get("use_canonical", True)):
        p_t = rec.canon_T if rec.canon_T else rec.pair_T
        p_s = rec.canon_S if rec.canon_S else rec.pair_S
        return p_t, p_s
    p_t = rec.pair_T if rec.pair_T else rec.canon_T
    p_s = rec.pair_S if rec.pair_S else rec.canon_S
    return p_t, p_s


def check_table_candidate_safety(
    rec: TableMbrRecord | Mapping[str, Any],
    cand: TableCandidateView | Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool, str]:
    """Verify all zero-GT anti-regression safety locks on a table replacement candidate."""
    r = _coerce_record(rec)
    c = _coerce_candidate(cand)
    if c is None:
        return False, "none"
    if r.orig_cells < int(gate.get("min_orig_cells", 0)):
        return False, "small_cells"
    if c.best_sim < float(gate.get("min_sim", 0.35)):
        return False, "low_sim"
    if r.n_md_tbls > 1 and c.sim_margin < float(gate.get("min_margin", 0.12)):
        return False, "ambig_margin"
    if gate.get("sibling_dup_guard", True) and c.is_sibling_dup:
        return False, "sibling_dup"
    if not c.cand_span_balance_ok:
        return False, "span_unbal"
    if r.orig_strict_syn and c.cand_is_ragged:
        return False, "cand_ragged"

    orig_tr = r.orig_tr_cnt if r.orig_tr_cnt is not None else count_raw_tr(r.v1_html)
    cand_tr = c.cand_tr_cnt if c.cand_tr_cnt is not None else count_raw_tr(c.html)
    orig_empty_tr = r.orig_has_empty_tr if r.orig_has_empty_tr is not None else has_empty_tr(r.v1_html)
    if orig_empty_tr and cand_tr < orig_tr:
        return False, "empty_tr_row_drop"
    if gate.get("no_row_drop", True):
        allow_huge = bool(gate.get("allow_huge_1row", True))
        min_req = int(0.98 * orig_tr) if (allow_huge and orig_tr >= 50) else orig_tr
        if r.orig_strict_syn and (not r.orig_is_ragged) and cand_tr < min_req:
            return False, "row_drop"
    else:
        min_row_ratio = float(gate.get("min_row_ratio", 0.85))
        if orig_tr >= 3 and cand_tr < max(2, int(round(min_row_ratio * orig_tr))):
            return False, "trunc_rows"

    max_tr_ratio = float(gate.get("max_tr_ratio", 0.0) or 0.0)
    if max_tr_ratio > 0.0 and orig_tr >= 3 and cand_tr > int(round(max_tr_ratio * orig_tr)):
        return False, "row_inflation"

    if r.orig_toks >= 8 and c.cand_toks < int(round(0.80 * r.orig_toks)):
        return False, "trunc_toks"
    min_cp = float(gate.get("min_char_pres", 0.90))
    if min_cp > 0.0 and c.char_pres < min_cp:
        return False, "low_cp"
    min_np = float(gate.get("min_num_pres", 0.90))
    if min_np > 0.0 and c.p_nums >= 4 and c.num_pres < min_np:
        return False, "low_np"
    max_lr = float(gate.get("max_len_ratio", 1.40))
    if max_lr > 0.0 and c.len_ratio > max_lr:
        return False, "high_lr"
    if gate.get("no_new_col_collapse", True) and c.cand_col_collapse and not r.orig_col_collapse:
        return False, "new_col_collapse"
    min_rd = float(gate.get("min_rvis_delta", -9.0))
    if min_rd > -5.0 and c.rvis_delta is not None and c.rvis_delta < min_rd:
        return False, "low_rvis"
    return True, "ok"


def _eval_pillar_a(r: TableMbrRecord, stage: Mapping[str, Any]) -> tuple[str | None, str]:
    vkey = str(stage.get("view", "v3"))
    cand = r.get_view(vkey)
    if cand is None:
        return None, "no_view"
    dense_k = int(stage.get("dense_min_tables", 4))
    if r.n_pp_tbls < dense_k and r.n_md_tbls < dense_k:
        return None, "not_dense"
    min_c = int(stage.get("min_orig_cells", 60))
    if r.orig_strict_syn and (not r.orig_is_ragged) and r.orig_cells < min_c:
        return None, "small_healthy"
    gate = {**stage, "no_row_drop": False, "min_char_pres": 0.0, "max_len_ratio": 9.0}
    ok, why = check_table_candidate_safety(r, cand, gate)
    return (vkey, f"PA_{vkey}") if ok else (None, why)


def _eval_mbr_severe_collapse(r: TableMbrRecord, stage: Mapping[str, Any]) -> tuple[str | None, str]:
    views = tuple(stage.get("views", ("v2f", "v2h", "v3")))
    if len(views) != 3 or any(r.get_view(v) is None for v in views):
        return None, "missing_view"
    va, vb, vc = views
    p_t, _ = _select_pair_maps(r, stage)
    t1a, t1b, t1c = _get_pair_score(p_t, "v1", va), _get_pair_score(p_t, "v1", vb), _get_pair_score(p_t, "v1", vc)
    tab, tac, tbc = _get_pair_score(p_t, va, vb), _get_pair_score(p_t, va, vc), _get_pair_score(p_t, vb, vc)
    if t1a is None or t1b is None or t1c is None or tab is None or tac is None or tbc is None:
        return None, "no_teds"
    if max(t1a, t1b, t1c) >= float(stage.get("max_v1_sim", 0.70)):
        return None, "v1_not_collapsed"
    if min(tab, tac, tbc) < float(stage.get("min_mutual_agree", 0.75)):
        return None, "low_agree"
    winner = str(stage.get("winner", vc))
    wcand = r.get_view(winner)
    if wcand is None:
        return None, "missing_view"
    rvis_val = wcand.rvis_delta if wcand.rvis_delta is not None else -1.0
    if rvis_val < float(stage.get("min_winner_rvis_delta", 0.05)):
        return None, "low_rvis"
    ok, why = check_table_candidate_safety(r, wcand, stage)
    return (winner, f"MBR_severe_collapse_{winner}") if ok else (None, why)


def _eval_mbr_3view_unanimous(r: TableMbrRecord, stage: Mapping[str, Any]) -> tuple[str | None, str]:
    views = tuple(stage.get("views", ("v2f", "v2h", "v3")))
    if len(views) != 3 or any(r.get_view(v) is None for v in views):
        return None, "missing_view"
    va, vb, vc = views
    p_t, _ = _select_pair_maps(r, stage)
    t1a, t1b, t1c = _get_pair_score(p_t, "v1", va), _get_pair_score(p_t, "v1", vb), _get_pair_score(p_t, "v1", vc)
    tab, tac, tbc = _get_pair_score(p_t, va, vb), _get_pair_score(p_t, va, vc), _get_pair_score(p_t, vb, vc)
    if t1a is None or t1b is None or t1c is None or tab is None or tac is None or tbc is None:
        return None, "no_teds"
    min_agree = min(tab, tac, tbc)
    if min_agree < float(stage.get("min_mutual_agree", 0.95)):
        return None, "low_agree"
    if min_agree < max(t1a, t1b, t1c) + float(stage.get("margin", 0.10)):
        return None, "margin_fail"
    winner = str(stage.get("winner", va))
    ok, why = check_table_candidate_safety(r, r.get_view(winner), stage)
    return (winner, f"MBR_3view_unanimous_{winner}") if ok else (None, why)


def _eval_mbr_pair(r: TableMbrRecord, stage: Mapping[str, Any]) -> tuple[str | None, str]:
    va, vb = str(stage["va"]), str(stage["vb"])
    if r.get_view(va) is None or r.get_view(vb) is None:
        return None, "missing_view"
    p_t, p_s = _select_pair_maps(r, stage)
    t1a, t1b, tab = _get_pair_score(p_t, "v1", va), _get_pair_score(p_t, "v1", vb), _get_pair_score(p_t, va, vb)
    if t1a is None or t1b is None or tab is None:
        return None, "no_teds"
    if min(t1a, t1b) >= float(stage.get("trigger_lt", 0.99)):
        return None, "agree_v1"
    if tab < float(stage.get("min_agree", 0.85)):
        return None, "low_agree"
    if tab < max(t1a, t1b) + float(stage.get("margin", 0.03)):
        return None, "margin_fail"
    s_margin = float(stage.get("struct_margin", -1.0))
    if s_margin > -0.5:
        s1a, s1b, sab = _get_pair_score(p_s, "v1", va), _get_pair_score(p_s, "v1", vb), _get_pair_score(p_s, va, vb)
        if s1a is None or s1b is None or sab is None or sab < max(s1a, s1b) + s_margin:
            return None, "struct_fail"
    wpref = str(stage.get("winner", "medoid"))
    if wpref == "a":
        order = [va, vb]
    elif wpref == "b":
        order = [vb, va]
    else:
        order = [vb, va] if t1b >= t1a else [va, vb]
    for w in order:
        ok, why = check_table_candidate_safety(r, r.get_view(w), stage)
        if ok:
            return w, f"MBR_{va}_{vb}_{w}"
        if why == "row_inflation" and bool(stage.get("veto_on_row_inflation", False)):
            return None, "row_inflation_veto"
        if not stage.get("fallback_other", True):
            break
    return None, "safety_reject"


def _eval_mbr_fullscale_isolated(r: TableMbrRecord, stage: Mapping[str, Any]) -> tuple[str | None, str]:
    va, vb = str(stage.get("va", "v2f")), str(stage.get("vb", "v2h"))
    ca, cb = r.get_view(va), r.get_view(vb)
    if ca is None or cb is None:
        return None, "missing_view"
    p_t, _ = _select_pair_maps(r, stage)
    t1a, t1b, tab = _get_pair_score(p_t, "v1", va), _get_pair_score(p_t, "v1", vb), _get_pair_score(p_t, va, vb)
    if t1a is None or t1b is None or tab is None:
        return None, "no_teds"
    if tab < float(stage.get("min_agree", 0.85)) or tab < max(t1a, t1b) + float(stage.get("margin", 0.10)):
        return None, "margin_fail"
    # Symmetric anti-2v2-split lock: if any independent crop view strongly corroborates V1, block override.
    veto_t = float(stage.get("crop_veto_t", 0.90))
    veto_gap = float(stage.get("crop_veto_gap", 0.05))
    for ck in stage.get("veto_views", ("v2c", "v3")):
        t1k = _get_pair_score(p_t, "v1", str(ck))
        if t1k is not None and t1k >= veto_t:
            tfk = max(_get_pair_score(p_t, va, str(ck)) or 0.0, _get_pair_score(p_t, vb, str(ck)) or 0.0)
            if tfk < t1k - veto_gap:
                return None, f"crop_veto_{ck}"
    wpref = str(stage.get("winner", va))
    if wpref == "best_num_pres":
        order = [vb, va] if cb.num_pres > ca.num_pres + 1e-4 else [va, vb]
    else:
        order = [va, vb] if wpref == va else [vb, va]
    for w in order:
        ok, _ = check_table_candidate_safety(r, r.get_view(w), stage)
        if ok:
            return w, f"MBR_iso_{w}"
    return None, "safety_reject"


def _eval_mbr_pool(r: TableMbrRecord, stage: Mapping[str, Any]) -> tuple[str | None, str]:
    pool = [str(v) for v in stage["pool"]]
    avail = [v for v in pool if v == "v1" or r.get_view(v) is not None]
    if len(avail) < int(stage.get("min_views", 3)) or "v1" not in avail:
        return None, "few_views"
    p_t, _ = _select_pair_maps(r, stage)
    scores: dict[str, float] = {}
    for x in avail:
        vals = [val for y in avail if y != x and (val := _get_pair_score(p_t, x, y)) is not None]
        if not vals:
            return None, "no_pair"
        scores[x] = sum(vals) / float(len(vals))
    cands = [v for v in avail if v != "v1"]
    ranked = sorted(cands, key=lambda v: scores[v], reverse=True)
    best = ranked[0]
    if scores[best] < scores["v1"] + float(stage.get("margin", 0.03)):
        return None, "margin_fail"
    t1b = _get_pair_score(p_t, "v1", best)
    if t1b is None or t1b >= float(stage.get("trigger_lt", 0.99)):
        return None, "agree_v1"
    min_agree = float(stage.get("min_agree", 0.85))
    corrs = [_get_pair_score(p_t, best, y) or 0.0 for y in cands if y != best]
    if not corrs or max(corrs) < min_agree:
        return None, "no_corrob"
    if sum(1 for x in corrs if x >= min_agree) < int(stage.get("min_corroborators", 1)):
        return None, "few_corrob"
    pref = str(stage.get("prefer", "medoid"))
    top_grp = [v for v in ranked if scores[v] >= scores[best] - 0.015]
    if pref in top_grp:
        top_grp = [pref] + [v for v in top_grp if v != pref]
    for w in top_grp:
        ok, _ = check_table_candidate_safety(r, r.get_view(w), stage)
        if ok:
            return w, f"MBRPOOL_{w}"
    return None, "safety_reject"


def _compute_all_view_mbr_scores(
    pair_map: Mapping[str, float],
    present: Sequence[str],
) -> dict[str, float]:
    all_v = ["v1", *present]
    mbr_scores: dict[str, float] = {}
    for v in all_v:
        vals = [x for u in all_v if u != v and (x := _get_pair_score(pair_map, v, u)) is not None]
        mbr_scores[v] = sum(vals) / float(len(vals)) if vals else 0.0
    return mbr_scores


def _score_vjudge_mbr_candidate(
    r: TableMbrRecord,
    vk: str,
    present: Sequence[str],
    p_t: Mapping[str, float],
    mbr_scores: Mapping[str, float],
    max_mbr_score: float,
    stage: Mapping[str, Any],
    gate: Mapping[str, Any],
    orig_tr: int,
) -> tuple[float, float] | None:
    cand = r.get_view(vk)
    c_vj = r.vjudge_scores.get(vk)
    if cand is None or c_vj is None or (not c_vj.eligible) or (not c_vj.both_agree_cand):
        return None
    tau = float(stage.get("tau_strict", stage.get("tau", 4.10)))
    if c_vj.sym_margin < tau:
        return None
    ok, _ = check_table_candidate_safety(r, cand, gate)
    if not ok:
        return None
    cand_tr = cand.cand_tr_cnt if cand.cand_tr_cnt is not None else count_raw_tr(cand.html)
    if bool(stage.get("exact_tr", True)) and cand_tr != orig_tr:
        return None

    t1c = _get_pair_score(p_t, "v1", vk)
    if t1c is None or t1c >= float(stage.get("max_t1c", 0.995)):
        return None

    diffs: list[float] = []
    votes_for_c = 0
    max_co = 0.0
    max_fp_co = 0.0
    for ov in present:
        if ov == vk:
            continue
        t_co, t_1o = _get_pair_score(p_t, vk, ov), _get_pair_score(p_t, "v1", ov)
        if t_co is None or t_1o is None:
            continue
        diffs.append(t_co - t_1o)
        max_co = max(max_co, t_co)
        if ov in _FULLPAGE_VIEWS:
            max_fp_co = max(max_fp_co, t_co)
        if t_co > t_1o + 1e-4:
            votes_for_c += 1
    if not diffs:
        return None
    delta_mbr = sum(diffs) / float(len(diffs))
    if delta_mbr <= float(stage.get("min_delta_mbr", 0.0)):
        return None
    if votes_for_c < int(stage.get("min_votes_for_c", 2)):
        return None
    if max_co < float(stage.get("min_corrob", 0.75)):
        return None
    if bool(stage.get("require_cand_best_mbr", True)) and mbr_scores[vk] < max_mbr_score - 0.005:
        return None

    min_t1c = float(stage.get("min_t1c", 0.90))
    if min_t1c >= 0.80:
        if t1c < min_t1c:
            return None
    elif t1c < min_t1c and max_fp_co < 0.75:
        return None

    if bool(stage.get("require_no_fp_unanimous_v1", True)) and vk in _CROP_VIEWS:
        t1f, t1h = _get_pair_score(p_t, "v1", "v2f"), _get_pair_score(p_t, "v1", "v2h")
        if t1f is not None and t1h is not None and min(t1f, t1h) >= 0.95:
            return None
    return c_vj.sym_margin, delta_mbr


def _eval_precision_band_true_mbr_vjudge(r: TableMbrRecord, stage: Mapping[str, Any]) -> tuple[str | None, str]:
    """Stage 7: Precision-Band [0.90, 0.995) True-MBR dominance ∩ Pairwise Visual Judge."""
    if not r.vjudge_scores:
        return None, "no_vjudge"
    present = [v for v in _VIEW_KEYS if r.get_view(v) is not None]
    if len(present) < 2:
        return None, "few_views"
    p_t, _ = _select_pair_maps(r, stage)
    orig_tr = r.orig_tr_cnt if r.orig_tr_cnt is not None else count_raw_tr(r.v1_html)
    mbr_scores = _compute_all_view_mbr_scores(p_t, present)
    max_mbr_score = max(mbr_scores.values())
    gate: dict[str, Any] = {
        "min_char_pres": float(stage.get("min_char_pres", 0.90)),
        "min_num_pres": float(stage.get("min_num_pres", 0.95)),
        "max_len_ratio": float(stage.get("max_len_ratio", 1.40)),
        "min_rvis_delta": float(stage.get("min_rvis_delta", -0.02)),
        "no_row_drop": bool(stage.get("no_row_drop", True)),
        "allow_huge_1row": bool(stage.get("allow_huge_1row", False)),
        "sibling_dup_guard": bool(stage.get("sibling_dup_guard", True)),
        "no_new_col_collapse": bool(stage.get("no_new_col_collapse", True)),
    }

    best: tuple[float, float, str] | None = None
    for vk in present:
        scored = _score_vjudge_mbr_candidate(r, vk, present, p_t, mbr_scores, max_mbr_score, stage, gate, orig_tr)
        if scored is None:
            continue
        cand_key = (scored[0], scored[1], vk)
        if best is None or (cand_key[0], cand_key[1]) > (best[0], best[1]):
            best = cand_key
    if best is None:
        return None, "none"
    return best[2], f"S7_MBR_VJ_{best[2]}"


DEFAULT_KNOCKOUT_V5_STAGES: tuple[dict[str, Any], ...] = (
    {
        "name": "pillar_a_dense_large",
        "kind": "pillar_a",
        "view": "v3",
        "dense_min_tables": 4,
        "min_orig_cells": 80,
        "min_rvis_delta": -0.06,
        "min_num_pres": 0.85,
        "use_canonical": True,
    },
    {
        "name": "pillar_a_dense_medium",
        "kind": "pillar_a",
        "view": "v3",
        "dense_min_tables": 4,
        "min_orig_cells": 60,
        "min_rvis_delta": -0.02,
        "min_num_pres": 0.85,
        "use_canonical": True,
    },
    {
        "name": "pillar_b0a_severe_collapse",
        "kind": "mbr_severe_collapse",
        "views": ("v2f", "v2h", "v3"),
        "winner": "v3",
        "max_v1_sim": 0.70,
        "min_mutual_agree": 0.75,
        "min_winner_rvis_delta": 0.05,
        "min_orig_cells": 20,
        "min_char_pres": 0.75,
        "min_num_pres": 0.75,
        "max_len_ratio": 1.50,
        "no_row_drop": False,
        "min_row_ratio": 0.70,
        "use_canonical": True,
    },
    {
        "name": "pillar_b0b_3view_unanimous",
        "kind": "mbr_3view_unanimous",
        "views": ("v2f", "v2h", "v3"),
        "winner": "v2f",
        "min_mutual_agree": 0.95,
        "margin": 0.10,
        "min_char_pres": 0.95,
        "min_num_pres": 0.95,
        "max_len_ratio": 1.50,
        "no_row_drop": True,
        "no_new_col_collapse": False,
        "use_canonical": True,
    },
    {
        "name": "pillar_b1a_cross_scale_hires_f10",
        "kind": "mbr_pair",
        "va": "v2h",
        "vb": "v3",
        "winner": "b",
        "margin": 0.05,
        "min_agree": 0.75,
        "trigger_lt": 0.995,
        "min_char_pres": 0.85,
        "min_num_pres": 0.85,
        "min_orig_cells": 20,
        "min_rvis_delta": -9.0,
        "no_row_drop": True,
        "allow_huge_1row": True,
        "use_canonical": True,
    },
    {
        "name": "pillar_b1b_fullscale_v1_isolation",
        "kind": "mbr_fullscale_isolated",
        "va": "v2f",
        "vb": "v2h",
        "winner": "best_num_pres",
        "margin": 0.10,
        "min_agree": 0.85,
        "crop_veto_t": 0.90,
        "crop_veto_gap": 0.05,
        "veto_views": ("v2c", "v3"),
        "min_char_pres": 0.85,
        "min_num_pres": 0.85,
        "max_len_ratio": 1.50,
        "no_row_drop": True,
        "allow_huge_1row": True,
        "use_canonical": False,
    },
    {
        "name": "pillar_b2_dual_crop_canonical",
        "kind": "mbr_pair",
        "va": "v2c",
        "vb": "v3",
        "winner": "b",
        "margin": 0.05,
        "min_agree": 0.80,
        "trigger_lt": 0.995,
        "min_char_pres": 0.90,
        "min_num_pres": 0.95,
        "min_orig_cells": 12,
        "min_rvis_delta": -0.02,
        "no_row_drop": True,
        "allow_huge_1row": True,
        "use_canonical": True,
    },
)


DEFAULT_V134_STAGES: tuple[dict[str, Any], ...] = (
    *DEFAULT_KNOCKOUT_V5_STAGES[:4],
    {
        **DEFAULT_KNOCKOUT_V5_STAGES[4],
        "max_tr_ratio": 1.25,
        "veto_on_row_inflation": True,
    },
    *DEFAULT_KNOCKOUT_V5_STAGES[5:],
    {
        "name": "stage7_precision_band_true_mbr_vjudge",
        "kind": "precision_band_true_mbr_vjudge",
        "tau_strict": 4.10,
        "min_delta_mbr": 0.0,
        "min_votes_for_c": 2,
        "min_t1c": 0.90,
        "max_t1c": 0.995,
        "min_corrob": 0.75,
        "require_no_fp_unanimous_v1": True,
        "require_cand_best_mbr": True,
        "exact_tr": True,
        "use_canonical": True,
    },
)


def build_knockout_v5_stages(dense_min_tables: int = 4) -> tuple[dict[str, Any], ...]:
    """Return a copy of ``DEFAULT_KNOCKOUT_V5_STAGES`` with customizable Pillar-A table density threshold."""
    min_k = max(1, int(dense_min_tables))
    stages: list[dict[str, Any]] = []
    for st in DEFAULT_KNOCKOUT_V5_STAGES:
        copied = dict(st)
        if copied.get("kind") == "pillar_a":
            copied["dense_min_tables"] = min_k
        stages.append(copied)
    return tuple(stages)


def build_v134_stages(
    *,
    dense_min_tables: int = 4,
    h3_max_tr_ratio: float = 1.25,
    tau_strict: float = 4.10,
    enable_stage7_vjudge: bool = True,
) -> tuple[dict[str, Any], ...]:
    """Return a copy of ``DEFAULT_V134_STAGES`` with customizable H3 row guard and Stage 7 V-Judge."""
    min_k = max(1, int(dense_min_tables))
    stages: list[dict[str, Any]] = []
    for st in DEFAULT_V134_STAGES:
        kind = st.get("kind")
        if kind == "precision_band_true_mbr_vjudge" and not enable_stage7_vjudge:
            continue
        copied = dict(st)
        if kind == "pillar_a":
            copied["dense_min_tables"] = min_k
        elif copied.get("name") == "pillar_b1a_cross_scale_hires_f10":
            copied["max_tr_ratio"] = float(h3_max_tr_ratio)
        elif kind == "precision_band_true_mbr_vjudge":
            copied["tau_strict"] = float(tau_strict)
        stages.append(copied)
    return tuple(stages)


def evaluate_mbr_stage(
    rec: TableMbrRecord | Mapping[str, Any],
    stage: Mapping[str, Any],
) -> tuple[str | None, str]:
    """Evaluate a single zero-GT MBR stage on a table record."""
    r = _coerce_record(rec)
    kind = str(stage.get("kind", ""))
    if kind == "pillar_a":
        return _eval_pillar_a(r, stage)
    if kind == "mbr_severe_collapse":
        return _eval_mbr_severe_collapse(r, stage)
    if kind == "mbr_3view_unanimous":
        return _eval_mbr_3view_unanimous(r, stage)
    if kind == "mbr_pair":
        return _eval_mbr_pair(r, stage)
    if kind == "mbr_fullscale_isolated":
        return _eval_mbr_fullscale_isolated(r, stage)
    if kind == "mbr_pool":
        return _eval_mbr_pool(r, stage)
    if kind == "precision_band_true_mbr_vjudge":
        return _eval_precision_band_true_mbr_vjudge(r, stage)
    return None, "unknown"


def evaluate_mbr_cascade(
    records: Sequence[TableMbrRecord | Mapping[str, Any]],
    stages: Sequence[Mapping[str, Any]] = DEFAULT_KNOCKOUT_V5_STAGES,
    *,
    use_crop_fallback: bool = False,
) -> list[MbrDecision]:
    """Evaluate the ordered zero-GT multi-view MBR cascade across table records.

    Returns deterministic ``MbrDecision(record, winner_view, reason)`` entries for
    every table where a consensus replacement passes all safety locks.
    """
    decisions: list[MbrDecision] = []
    for raw_rec in records:
        rec = _coerce_record(raw_rec)
        if use_crop_fallback:
            rec = resolve_crop_fallback(rec)
        row_inflation_vetoed = False
        for stage in stages:
            if row_inflation_vetoed and stage.get("kind") != "precision_band_true_mbr_vjudge":
                continue
            winner, reason = evaluate_mbr_stage(rec, stage)
            if winner is not None:
                decisions.append(MbrDecision(record=rec, winner_view=winner, reason=reason))
                break
            if reason == "row_inflation_veto":
                row_inflation_vetoed = True
    return decisions


__all__ = [
    "TABLE_CROP_PROMPT",
    "DEFAULT_KNOCKOUT_V5_STAGES",
    "DEFAULT_V134_STAGES",
    "TableCandidateView",
    "VisualJudgeCandidateScore",
    "TableMbrRecord",
    "MbrDecision",
    "count_raw_tr",
    "has_empty_tr",
    "canonicalize_table_html",
    "resolve_crop_fallback",
    "check_table_candidate_safety",
    "build_knockout_v5_stages",
    "build_v134_stages",
    "evaluate_mbr_stage",
    "evaluate_mbr_cascade",
]
