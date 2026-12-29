"""Opt-in Exp-2B v2 Visual Render-and-Diff Table Refiner (100% Pure-CPU Pillow).

Builds a full-width vertical ``[Original Table Crop | Divider | Rendered Pass-1 HTML]``
composite using pure-CPU Pillow (ZERO ``pdflatex``, ZERO ``playwright``, ZERO ``magick``,
ZERO GPU) and calls an optional Visual-Diff Refiner vLLM model ONLY on tables flagged by
zero-GT structural invariants (``is_ragged`` | ``col_collapse`` | ``span_defect``).

Strictly opt-in (default OFF via ``UZHI_OCR_LUMA_ENABLE_VISUAL_DIFF_TABLE_REFINER=false``).
Every edit passes clean-DOM, non-collapse, and Render-Back non-degradation guards;
``NO_CHANGE``, timeouts, errors, or dirty DOM outputs fall back seamlessly to Pass-1 HTML.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import io
import logging
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFont

from uzhi_ocr_luma.render_back_table_verifier import (
    _NUMERIC_CELL_RE,
    ParsedHtmlTable,
    _format_cell_text_for_render,
    parse_html_table,
    score_table_visual_alignment,
)
from uzhi_ocr_luma.zero_lora_v14plus_refiner import TABLE_RE, has_table_repetition_loop_pure

logger = logging.getLogger(__name__)

FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)

VISUAL_DIFF_PROMPT_TEMPLATE: str = (
    "Compare the TOP image (Original Table) with the BOTTOM image (Rendered Current HTML Table).\n"
    "Current HTML:\n"
    "{current_html}\n\n"
    "Inspect every row, column, header, colspan, rowspan, number, symbol, and text cell visually.\n"
    "- If the Current HTML table accurately matches the Original Table in structure and content, "
    "output ONLY the exact token: NO_CHANGE\n"
    "- If there are any missing/extra rows or columns, wrong colspan/rowspan, shifted cells, "
    "OCR typos, or dropped text/math, output ONLY the complete corrected HTML <table>...</table>."
)

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_OPEN_TABLE_RE = re.compile(r"<table\b", re.IGNORECASE)
_CLOSE_TABLE_RE = re.compile(r"</table\s*>", re.IGNORECASE)
_OPEN_TR_RE = re.compile(r"<tr\b", re.IGNORECASE)
_CLOSE_TR_RE = re.compile(r"</tr\s*>", re.IGNORECASE)
_OPEN_CELL_RE = re.compile(r"<t[dh]\b", re.IGNORECASE)
_CLOSE_CELL_RE = re.compile(r"</t[dh]\s*>", re.IGNORECASE)
_SPAN_ATTR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rowspan", re.compile(r"""\browspan\s*=\s*["']?(\d+)["']?""", re.IGNORECASE)),
    ("colspan", re.compile(r"""\bcolspan\s*=\s*["']?(\d+)["']?""", re.IGNORECASE)),
)


@functools.lru_cache(maxsize=64)
def _load_cached_font(size: int, candidates: tuple[str, ...]) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str in candidates:
        try:
            if Path(path_str).is_file():
                return ImageFont.truetype(path_str, size=max(8, int(size)))
        except OSError as exc:
            logger.debug("Skipping font candidate %s: %s", path_str, exc)
    return ImageFont.load_default()


def get_table_font(
    size: int,
    *,
    font_candidates: Sequence[str] | None = None,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Resolve a CJK/Latin TrueType font with graceful PIL default fallback (never crashes)."""
    cands = tuple(font_candidates) if font_candidates is not None else FONT_CANDIDATES
    return _load_cached_font(max(8, int(size)), cands)


def canonicalize_html_tables(text: str) -> str:
    """Canonicalize HTML table markup to the Exp-2B verified `<table border=1>` schema."""
    s = str(text or "").strip()
    s = re.sub(r"<table\b[^>]*>", "<table border=1>", s, flags=re.IGNORECASE)
    s = re.sub(r"</?(?:thead|tbody|tfoot|colgroup|col)\b[^>]*>", "", s, flags=re.IGNORECASE)
    s = re.sub(r"<th(\b[^>]*)>", r"<td\1>", s, flags=re.IGNORECASE)
    s = re.sub(r"</th\s*>", "</td>", s, flags=re.IGNORECASE)

    def _clean_td(match: re.Match[str]) -> str:
        attrs = match.group(1) or ""
        keep: list[str] = []
        for name, pat in _SPAN_ATTR_PATTERNS:
            am = pat.search(attrs)
            if am and int(am.group(1)) > 1:
                keep.append(f"{name}={am.group(1)}")
        return "<td" + ((" " + " ".join(keep)) if keep else "") + ">"

    s = re.sub(r"<td(\b[^>]*)>", _clean_td, s, flags=re.IGNORECASE)
    s = re.sub(r"<tr\b[^>]*>", "<tr>", s, flags=re.IGNORECASE)
    return s.strip()


def crop_table_safe(
    img: Image.Image,
    bbox_px: Sequence[float | int],
    *,
    pad_ratio: float = 0.015,
    min_pad: int = 12,
    max_pad: int = 28,
) -> Image.Image:
    """Extract a crisp padded RGB table crop with safe resolution bounds."""
    w, h = img.size
    x1, y1, x2, y2 = (float(bbox_px[i]) for i in range(4))
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    px = max(min_pad, min(max_pad, int(round(bw * pad_ratio))))
    py = max(min_pad, min(max_pad, int(round(bh * pad_ratio))))
    cx1, cy1 = max(0, int(round(x1)) - px), max(0, int(round(y1)) - py)
    cx2, cy2 = min(w, int(round(x2)) + px), min(h, int(round(y2)) + py)
    raw = img.crop((cx1, cy1, max(cx1 + 2, cx2), max(cy1 + 2, cy2)))
    crop = raw.convert("RGB")
    raw.close()
    cw, ch = crop.size
    long_e = max(cw, ch)
    if long_e < 900:
        scale = min(2.0, 1024.0 / float(max(1, long_e)))
        resized = crop.resize((max(16, int(round(cw * scale))), max(16, int(round(ch * scale)))), Image.Resampling.BICUBIC)
        crop.close()
        return resized
    if cw * ch > 3_200_000:
        scale = (3_200_000.0 / float(cw * ch)) ** 0.5
        resized = crop.resize((max(16, int(round(cw * scale))), max(16, int(round(ch * scale)))), Image.Resampling.LANCZOS)
        crop.close()
        return resized
    return crop


def _has_unbalanced_table_tags(html: str) -> bool:
    n_tbl_o, n_tbl_c = len(_OPEN_TABLE_RE.findall(html)), len(_CLOSE_TABLE_RE.findall(html))
    if n_tbl_o == 0 or n_tbl_o != n_tbl_c:
        return True
    if len(_OPEN_TR_RE.findall(html)) != len(_CLOSE_TR_RE.findall(html)):
        return True
    if len(_OPEN_CELL_RE.findall(html)) != len(_CLOSE_CELL_RE.findall(html)):
        return True
    return False


def _has_spilling_rowspan(html: str, parsed: ParsedHtmlTable) -> bool:
    raw_tr_count = len(_OPEN_TR_RE.findall(html))
    if raw_tr_count <= 0:
        return False
    return any((cell.row + cell.rowspan) > raw_tr_count for cell in parsed.cells)


def detect_table_structural_defects(
    table_html: str,
    *,
    orig_crop_img: Image.Image | None = None,
    rb_metrics: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Detect zero-GT structural defects (`is_ragged` | `col_collapse` | `span_defect`).

    Works both purely on HTML (no image needed) and with optional visual Render-Back
    metrics / original crop image to also catch visual multi-column collapse.
    """
    raw = (table_html or "").strip()
    reasons: list[str] = []

    def _add(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    rb = rb_metrics
    if rb is None and orig_crop_img is not None:
        rb = score_table_visual_alignment(orig_crop_img, raw)

    if rb is not None and rb.get("has_ink", True):
        if rb.get("col_collapse"):
            _add("col_collapse")
        if rb.get("span_overlap") or not rb.get("span_balance_ok", True):
            _add("span_defect")
        if rb.get("is_ragged"):
            _add("is_ragged")

    parsed = parse_html_table(raw)
    if parsed is None or parsed.n_rows <= 0 or parsed.n_cols <= 0:
        _add("span_defect")
        return True, reasons

    if parsed.is_ragged:
        _add("is_ragged")
    if parsed.n_rows >= 2 and parsed.n_cols <= 1:
        _add("col_collapse")
    if (
        parsed.span_overlap
        or parsed.unbalanced_table_tag
        or _has_unbalanced_table_tags(raw)
        or _has_spilling_rowspan(raw, parsed)
    ):
        _add("span_defect")

    return bool(reasons), reasons


def _text_width(font: Any, text: str) -> float:
    if not text:
        return 0.0
    try:
        return float(font.getlength(text))
    except Exception:  # noqa: BLE001
        return float(len(text) * 8.0)


def _wrap_paragraph(font: Any, para: str, max_w: int) -> list[str]:
    if not para:
        return [""]
    if _text_width(font, para) <= max_w:
        return [para]
    cjk_cnt = sum(1 for ch in para if ord(ch) >= 0x2E80)
    use_words = " " in para and cjk_cnt < len(para) * 0.3
    out: list[str] = []
    cur = ""
    if use_words:
        for tok in para.split(" "):
            cand = tok if not cur else f"{cur} {tok}"
            if _text_width(font, cand) <= max_w:
                cur = cand
                continue
            if cur:
                out.append(cur)
                cur = ""
            if _text_width(font, tok) <= max_w:
                cur = tok
            else:
                buf = ""
                for ch in tok:
                    if _text_width(font, buf + ch) <= max_w:
                        buf += ch
                    else:
                        if buf:
                            out.append(buf)
                        buf = ch
                cur = buf
        if cur:
            out.append(cur)
        return out
    for ch in para:
        if _text_width(font, cur + ch) <= max_w:
            cur += ch
        else:
            if cur:
                out.append(cur)
            cur = ch
    if cur:
        out.append(cur)
    return out


def _wrap_cell_text(font: Any, text: str, max_w: int, max_lines: int = 8) -> list[str]:
    if not text:
        return [""]
    clamped_w = max(24, int(max_w))
    out: list[str] = []
    for para in text.split("\n"):
        out.extend(_wrap_paragraph(font, para, clamped_w))
    if len(out) > max_lines:
        out = out[:max_lines]
        out[-1] = (out[-1][:-1] + "…") if len(out[-1]) > 1 else out[-1]
    return out or [""]


def _pick_table_font_size(n_rows: int, n_cols: int) -> int:
    if n_cols <= 5:
        sz = 18
    elif n_cols <= 8:
        sz = 16
    elif n_cols <= 12:
        sz = 14
    elif n_cols <= 16:
        sz = 12
    else:
        sz = 11
    return max(11, sz - 2) if n_rows >= 35 else sz


def _compute_grid_geometry(
    parsed: ParsedHtmlTable,
    cell_texts: Sequence[str],
    font: Any,
    *,
    inner_total_w: int,
    margin: int,
    pad_x: int,
    pad_y: int,
    line_h: int,
    line_gap: int,
) -> tuple[list[int], list[int], list[list[str]]]:
    n_rows, n_cols = parsed.n_rows, parsed.n_cols
    min_col_w = max(28, inner_total_w // max(1, n_cols * 3))
    nat_col_w = [float(min_col_w) for _ in range(n_cols)]
    for cell, txt in zip(parsed.cells, cell_texts, strict=True):
        if cell.colspan == 1 and cell.col < n_cols:
            mw = max((_text_width(font, ln) for ln in txt.split("\n")), default=0.0)
            nat_col_w[cell.col] = max(nat_col_w[cell.col], min(inner_total_w * 0.45, mw + 2 * pad_x + 4))
    for cell, txt in zip(parsed.cells, cell_texts, strict=True):
        if cell.colspan > 1:
            c0, c1 = cell.col, min(n_cols, cell.col + cell.colspan)
            if c1 > c0:
                mw = max((_text_width(font, ln) for ln in txt.split("\n")), default=0.0)
                req = mw + 2 * pad_x + 4
                cur = sum(nat_col_w[c0:c1])
                if req > cur:
                    extra = (req - cur) / float(c1 - c0)
                    for idx in range(c0, c1):
                        nat_col_w[idx] += extra

    tot_nat = sum(nat_col_w) or 1.0
    col_widths = [max(22, int(round(w * inner_total_w / tot_nat))) for w in nat_col_w]
    diff_w = inner_total_w - sum(col_widths)
    if diff_w != 0:
        widest = max(range(n_cols), key=lambda idx: col_widths[idx])
        col_widths[widest] = max(22, col_widths[widest] + diff_w)

    x_off = [margin]
    for cw in col_widths:
        x_off.append(x_off[-1] + cw)

    wrapped: list[list[str]] = []
    row_heights = [line_h + 2 * pad_y for _ in range(n_rows)]
    max_lines = 6 if n_rows > 15 else 8
    for cell, txt in zip(parsed.cells, cell_texts, strict=True):
        c0, c1 = min(n_cols - 1, cell.col), min(n_cols, cell.col + cell.colspan)
        avail_w = max(16, (x_off[c1] - x_off[c0]) - 2 * pad_x)
        lines = _wrap_cell_text(font, txt, avail_w, max_lines=max_lines)
        wrapped.append(lines)
        req_h = len(lines) * line_h + max(0, len(lines) - 1) * line_gap + 2 * pad_y
        if cell.rowspan == 1 and cell.row < n_rows:
            row_heights[cell.row] = max(row_heights[cell.row], req_h)

    for idx, cell in enumerate(parsed.cells):
        if cell.rowspan > 1:
            r0, r1 = min(n_rows - 1, cell.row), min(n_rows, cell.row + cell.rowspan)
            if r1 > r0:
                lines = wrapped[idx]
                req_h = len(lines) * line_h + max(0, len(lines) - 1) * line_gap + 2 * pad_y
                cur_h = sum(row_heights[r0:r1])
                if req_h > cur_h:
                    per, rem = divmod(req_h - cur_h, r1 - r0)
                    for r_idx in range(r0, r1):
                        row_heights[r_idx] += per + (1 if (r_idx - r0) < rem else 0)

    y_off = [margin]
    for rh in row_heights:
        y_off.append(y_off[-1] + rh)
    return x_off, y_off, wrapped


def _draw_rendered_cells(
    dr: ImageDraw.ImageDraw,
    parsed: ParsedHtmlTable,
    cell_texts: Sequence[str],
    wrapped: Sequence[list[str]],
    x_off: Sequence[int],
    y_off: Sequence[int],
    font: Any,
    *,
    pad_x: int,
    pad_y: int,
    line_h: int,
    line_gap: int,
) -> None:
    n_rows, n_cols = parsed.n_rows, parsed.n_cols
    for idx, (cell, txt) in enumerate(zip(parsed.cells, cell_texts, strict=True)):
        c0, c1 = min(n_cols - 1, cell.col), min(n_cols, cell.col + cell.colspan)
        r0, r1 = min(n_rows - 1, cell.row), min(n_rows, cell.row + cell.rowspan)
        px0, px1 = x_off[c0], x_off[c1]
        py0, py1 = y_off[r0], y_off[r1]
        is_hdr = cell.is_header or cell.row == 0 or (cell.colspan > 1 and cell.row <= 1)
        bg = (238, 243, 250) if is_hdr else (255, 255, 255)
        dr.rectangle([px0, py0, px1, py1], fill=bg, outline=(100, 116, 139), width=1)

        lines = wrapped[idx]
        block_h = len(lines) * line_h + max(0, len(lines) - 1) * line_gap
        cur_y = py0 + max(pad_y, int(round(0.5 * ((py1 - py0) - block_h))))
        align = cell.align
        if align == "auto":
            if is_hdr or cell.colspan > 1:
                align = "center"
            elif _NUMERIC_CELL_RE.match(txt):
                align = "right"
            else:
                align = "left"

        inner_w = max(4, (px1 - px0) - 2 * pad_x)
        for ln in lines:
            if ln:
                lw = _text_width(font, ln)
                if align == "center":
                    tx = px0 + pad_x + max(0.0, 0.5 * (inner_w - lw))
                elif align == "right":
                    tx = max(float(px0 + pad_x), float(px1 - pad_x) - lw)
                else:
                    tx = float(px0 + pad_x)
                dr.text((int(round(tx)), int(round(cur_y))), ln, fill=(15, 23, 42), font=font)
            cur_y += line_h + line_gap


def render_html_table_pil(
    table_html: str,
    target_width: int = 1120,
    *,
    max_height: int = 1550,
    font_candidates: Sequence[str] | None = None,
) -> Image.Image:
    """Render an HTML ``<table>`` into a crisp RGB Pillow image of exact width ``target_width``."""
    tw = max(480, min(1440, int(target_width)))
    parsed = parse_html_table(table_html)
    if parsed is None or parsed.n_rows <= 0 or parsed.n_cols <= 0:
        img = Image.new("RGB", (tw, 96), (255, 240, 240))
        dr = ImageDraw.Draw(img)
        dr.rectangle([2, 2, tw - 3, 93], outline=(185, 28, 28), width=3)
        dr.text((20, 34), "[INVALID OR EMPTY HTML TABLE]", fill=(185, 28, 28), font=get_table_font(20, font_candidates=font_candidates))
        return img

    font_sz = _pick_table_font_size(parsed.n_rows, parsed.n_cols)
    font = get_table_font(font_sz, font_candidates=font_candidates)
    pad_x, pad_y = max(5, font_sz // 2), max(3, font_sz // 3)
    line_h, line_gap, margin = int(round(font_sz * 1.28)), 2, 10
    inner_total_w = max(240, tw - 2 * margin)
    cell_texts = [_format_cell_text_for_render(c.text) for c in parsed.cells]

    x_off, y_off, wrapped = _compute_grid_geometry(
        parsed,
        cell_texts,
        font,
        inner_total_w=inner_total_w,
        margin=margin,
        pad_x=pad_x,
        pad_y=pad_y,
        line_h=line_h,
        line_gap=line_gap,
    )
    canvas_w, canvas_h = x_off[-1] + margin, y_off[-1] + margin
    img = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    _draw_rendered_cells(
        dr,
        parsed,
        cell_texts,
        wrapped,
        x_off,
        y_off,
        font,
        pad_x=pad_x,
        pad_y=pad_y,
        line_h=line_h,
        line_gap=line_gap,
    )

    dr.rectangle([x_off[0], y_off[0], x_off[-1], y_off[-1]], outline=(30, 41, 59), width=2)
    if parsed.is_ragged or parsed.span_overlap or parsed.unbalanced_table_tag:
        dr.rectangle([x_off[0], y_off[0], x_off[-1], y_off[-1]], outline=(217, 119, 6), width=3)

    if canvas_w != tw or canvas_h > max_height:
        scale_h = min(1.0, float(max_height) / float(max(1, canvas_h)))
        nw = tw if scale_h >= 0.999 else max(320, int(round(canvas_w * scale_h)))
        nh = max(32, int(round(canvas_h * (nw / float(max(1, canvas_w))))))
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        img.close()
        img = resized
        if nw != tw:
            padded = Image.new("RGB", (tw, nh), (255, 255, 255))
            padded.paste(img, ((tw - nw) // 2, 0))
            img.close()
            img = padded
    return img


def compose_vertical_visual_diff_image(
    orig_crop_img: Image.Image,
    table_html: str,
    *,
    min_width: int = 840,
    max_width: int = 1344,
    max_panel_height: int = 1500,
    font_candidates: Sequence[str] | None = None,
) -> Image.Image:
    """Build Full-Width Vertical Visual Render-and-Diff Composite (pure-CPU Pillow)."""
    orig = orig_crop_img.convert("RGB")
    try:
        ow, oh = orig.size
        target_w = max(min_width, min(max_width, ow))
        scale_o = target_w / float(max(1, ow))
        new_oh = max(32, int(round(oh * scale_o)))
        if new_oh > max_panel_height:
            scale_o = max_panel_height / float(max(1, oh))
            new_ow = max(320, int(round(ow * scale_o)))
            new_oh = max_panel_height
            orig_resized = orig.resize((new_ow, new_oh), Image.Resampling.LANCZOS)
            orig_panel = Image.new("RGB", (target_w, new_oh), (255, 255, 255))
            orig_panel.paste(orig_resized, ((target_w - new_ow) // 2, 0))
            orig_resized.close()
        else:
            orig_panel = orig.resize((target_w, new_oh), Image.Resampling.LANCZOS)
    finally:
        orig.close()

    rend_panel = render_html_table_pil(
        canonicalize_html_tables(table_html),
        target_width=target_w,
        max_height=max_panel_height,
        font_candidates=font_candidates,
    )
    try:
        top_bar_h, div_bar_h = 28, 32
        total_h = top_bar_h + orig_panel.height + div_bar_h + rend_panel.height
        comp = Image.new("RGB", (target_w, total_h), (255, 255, 255))
        dr = ImageDraw.Draw(comp)
        f_bar = get_table_font(16, font_candidates=font_candidates)

        dr.rectangle([0, 0, target_w, top_bar_h], fill=(30, 58, 95))
        dr.text((14, 5), "TOP: ORIGINAL TABLE CROP", fill=(255, 255, 255), font=f_bar)

        y_cursor = top_bar_h
        comp.paste(orig_panel, (0, y_cursor))
        y_cursor += orig_panel.height

        dr.rectangle([0, y_cursor, target_w, y_cursor + div_bar_h], fill=(185, 28, 28))
        dr.text(
            (14, y_cursor + 7),
            "BOTTOM: RENDERED CURRENT HTML TABLE  |  CHECK EVERY ROW, COLUMN, SPAN & VALUE",
            fill=(255, 255, 255),
            font=f_bar,
        )
        y_cursor += div_bar_h
        comp.paste(rend_panel, (0, y_cursor))
        return comp
    finally:
        orig_panel.close()
        rend_panel.close()


def _has_text_loop(text: str) -> bool:
    if len(text) < 200:
        return False
    if re.search(r"(.{20,80})\1{4,}", text):
        return True
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 15]
    if len(lines) >= 12:
        top_cnt = Counter(lines).most_common(1)[0][1]
        if top_cnt >= max(8, int(len(lines) * 0.45)):
            return True
    return False


def _is_clean_candidate_dom(raw_tbl: str, canon_tbl: str, *, max_len: int) -> tuple[bool, ParsedHtmlTable | None]:
    if len(canon_tbl) < 25 or len(canon_tbl) > max_len:
        return False, None
    if has_table_repetition_loop_pure(canon_tbl) or _has_text_loop(canon_tbl):
        return False, None
    if _has_unbalanced_table_tags(raw_tbl) or _has_unbalanced_table_tags(canon_tbl):
        return False, None
    parsed = parse_html_table(canon_tbl)
    if parsed is None or parsed.n_rows < 1 or parsed.n_cols < 2:
        return False, None
    if parsed.unbalanced_table_tag or parsed.span_overlap or parsed.has_empty_tr:
        return False, None
    if _has_spilling_rowspan(canon_tbl, parsed):
        return False, None
    return True, parsed


def validate_refined_table_html_with_reason(
    old_html: str,
    candidate_text: str,
    *,
    orig_crop_img: Image.Image | None = None,
    old_rb: dict[str, Any] | None = None,
    min_char_retention: float = 0.45,
    max_len_ratio: float = 2.0,
) -> tuple[str | None, str]:
    """Validate visual-diff candidate HTML, returning ``(validated_html_or_None, reason)``."""
    cleaned = _THINK_RE.sub("", str(candidate_text or "")).strip()
    if not cleaned or cleaned == "NO_CHANGE" or cleaned.upper().startswith("NO_CHANGE"):
        return None, "no_change"

    raw_match = TABLE_RE.search(cleaned)
    if not raw_match:
        return None, "no_table_tag"
    raw_tbl = raw_match.group(0)
    cand = canonicalize_html_tables(raw_tbl)
    canon_old = canonicalize_html_tables(old_html)
    if cand == canon_old:
        return None, "no_change"

    max_len = max(20_000, int(len(canon_old) * 2.5))
    dom_ok, parsed_cand = _is_clean_candidate_dom(raw_tbl, cand, max_len=max_len)
    if not dom_ok or parsed_cand is None:
        return None, "dirty_dom"

    old_defects_flag, _ = detect_table_structural_defects(old_html, rb_metrics=old_rb)
    cand_defects_flag, _ = detect_table_structural_defects(cand)
    old_parsed = parse_html_table(canon_old)
    if parsed_cand.is_ragged and old_parsed is not None and not old_parsed.is_ragged:
        return None, "introduced_ragged"
    is_structural_repair = old_defects_flag and (not cand_defects_flag)

    old_txt = re.sub(r"\s+", "", _TAG_STRIP_RE.sub("", old_html or ""))
    cand_txt = re.sub(r"\s+", "", _TAG_STRIP_RE.sub("", cand))
    if old_txt:
        char_ret = len(cand_txt) / float(len(old_txt))
        if char_ret < 0.25 or (char_ret < min_char_retention and not is_structural_repair):
            return None, "char_collapse"

    len_r = len(cand) / float(max(1, len(canon_old)))
    lo_r = 0.40 if is_structural_repair else 0.45
    hi_r = 2.50 if is_structural_repair else max_len_ratio
    if not (lo_r <= len_r <= hi_r):
        return None, "len_ratio_out_of_bounds"

    if orig_crop_img is not None and old_rb is not None:
        new_rb = score_table_visual_alignment(orig_crop_img, cand)
        old_hyb = float(old_rb.get("hybrid_table_r_vis", 0.0))
        new_hyb = float(new_rb.get("hybrid_table_r_vis", 0.0))
        fixed_rb = bool(
            (old_rb.get("is_ragged") and not new_rb.get("is_ragged"))
            or (old_rb.get("col_collapse") and not new_rb.get("col_collapse"))
            or (old_rb.get("span_overlap") and not new_rb.get("span_overlap"))
        )
        if (new_hyb < old_hyb - 0.04) and not fixed_rb:
            return None, "rb_score_drop"

    return cand, "accepted"


def validate_refined_table_html(
    old_html: str,
    candidate_text: str,
    *,
    orig_crop_img: Image.Image | None = None,
    old_rb: dict[str, Any] | None = None,
    min_char_retention: float = 0.45,
    max_len_ratio: float = 2.0,
) -> str | None:
    """Validate visual-diff candidate HTML; return clean ``<table>...</table>`` or ``None``."""
    accepted_html, _reason = validate_refined_table_html_with_reason(
        old_html,
        candidate_text,
        orig_crop_img=orig_crop_img,
        old_rb=old_rb,
        min_char_retention=min_char_retention,
        max_len_ratio=max_len_ratio,
    )
    return accepted_html


def _encode_pil_jpeg_data_uri(im: Image.Image) -> str:
    buf = io.BytesIO()
    rgb = im if im.mode == "RGB" else im.convert("RGB")
    owns = rgb is not im
    try:
        rgb.save(buf, format="JPEG", quality=92, subsampling=0)
    finally:
        if owns:
            rgb.close()
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


async def call_visual_diff_vllm_async(
    composite_img: Image.Image,
    prompt: str,
    *,
    vllm_url: str,
    model: str,
    api_key: str = "EMPTY",
    timeout_sec: float = 120.0,
    max_tokens: int = 6144,
    max_attempts: int = 2,
    http_client: httpx.AsyncClient | None = None,
) -> str:
    """Call an OpenAI-compatible vLLM endpoint with a visual-diff composite asynchronously."""
    data_uri = await asyncio.to_thread(_encode_pil_jpeg_data_uri, composite_img)
    base_url = vllm_url.strip().rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    payload: dict[str, Any] = {
        "model": model.strip(),
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": int(max_tokens),
        "repetition_penalty": 1.0,
    }

    async def _post(client: httpx.AsyncClient) -> str:
        for attempt in range(max(1, int(max_attempts))):
            try:
                resp = await client.post(
                    f"{base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=float(timeout_sec),
                )
                if resp.status_code != 200:
                    logger.warning(
                        "Visual-diff refiner HTTP %d from %s (model=%s, attempt=%d)",
                        resp.status_code,
                        base_url,
                        model,
                        attempt + 1,
                    )
                    if attempt + 1 < max_attempts:
                        await asyncio.sleep(0.5 * (attempt + 1))
                        continue
                    return "NO_CHANGE"
                js = resp.json()
                return str(js["choices"][0]["message"].get("content") or "").strip()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Visual-diff refiner request error (%s: %s) url=%s model=%s attempt=%d",
                    type(exc).__name__,
                    exc,
                    base_url,
                    model,
                    attempt + 1,
                )
                if attempt + 1 < max_attempts:
                    await asyncio.sleep(0.5 * (attempt + 1))
        return "NO_CHANGE"

    if http_client is not None:
        return await _post(http_client)
    async with httpx.AsyncClient(timeout=httpx.Timeout(float(timeout_sec), connect=30.0)) as client:
        return await _post(client)


__all__ = [
    "FONT_CANDIDATES",
    "VISUAL_DIFF_PROMPT_TEMPLATE",
    "call_visual_diff_vllm_async",
    "canonicalize_html_tables",
    "compose_vertical_visual_diff_image",
    "crop_table_safe",
    "detect_table_structural_defects",
    "get_table_font",
    "render_html_table_pil",
    "validate_refined_table_html",
    "validate_refined_table_html_with_reason",
]
