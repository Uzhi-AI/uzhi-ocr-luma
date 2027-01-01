"""100% Apache-2.0 ISO-32000 Heading Hierarchy, Standalone Bold & Rich Inline Style Calibrator.

Uses strictly `PdfPageIR` (`pypdfium2`, zero `fitz`/PyMuPDF, zero subset routing):
  1. `calibrate_heading_hierarchy_ir`:
     - Promotes missed bold/large single-line & standalone sub-line headings strictly from
       relative PDFium font sizes and bold weights (`body_med` computed character-weighted).
     - Clusters multi-level heading hierarchy (`#`..`####`) by `(font_size, is_bold, not is_italic)`
       and explicit dotted section numbering (`1.` / `1.1` / `1.1.1`).
     - Wraps standalone all-bold sub-lines inside multi-line prose regions when the page is
       not all-bold (`bold_frac < 0.60`).
  2. `detect_rich_inline_styles_ir`:
     - Extracts `***bold+italic***` runs from `PdfLine.chars`.
     - Extracts bright pastel yellow/cyan/green vector `<mark>` highlight runs from `PdfPageIR.rects`.
     - Extracts compact elevated `<sup>` superscripts from `PdfLine.chars`.
"""

from __future__ import annotations

import re
from typing import Any

from .pdf_page_ir import PdfChar, PdfLine, PdfPageIR, split_pdf_line_by_column_gaps

_SECNUM_RE = re.compile(r"^(\d+(?:\.\d+){0,3})(?:[.\s)\-:]+|\b)")
_URL_HEADING_RE = re.compile(r"(?:https?://|www\.[A-Za-z0-9-]+\.)", re.IGNORECASE)
_SUP_TEXT_RE = re.compile(r"^(?:\d{1,3}|[a-z*†‡§¶]|\[?\d{1,3}\]?)$")
_ORDINAL_RE = re.compile(r"^(?:st|nd|rd|th)$", re.IGNORECASE)
_BRACKET_CITE_RE = re.compile(r"^\[\d{1,3}\]$")


def _secnum_depth(txt: str) -> int | None:
    m = _SECNUM_RE.match(txt.strip())
    if not m:
        return None
    parts = m.group(1).split(".")
    if len(parts) == 1 and int(parts[0]) > 50:
        return None
    return min(len(parts), 4)


def _line_runs_from_ir(line: PdfLine) -> list[tuple[bool, bool, float, str]]:
    """Build contiguous `(is_bold, is_italic, font_size, text)` runs from `PdfLine` chars or words."""
    runs: list[list[Any]] = []
    if line.chars:
        for c in line.chars:
            sz = round(float(c.font_size if c.font_size > 0 else line.font_size), 1)
            if runs and runs[-1][0] == c.is_bold and runs[-1][1] == c.is_italic and abs(runs[-1][2] - sz) <= 0.8:
                runs[-1][3] += c.ch
            else:
                runs.append([c.is_bold, c.is_italic, sz, c.ch])
    elif line.words:
        for w in line.words:
            sz = round(float(w.font_size if w.font_size > 0 else line.font_size), 1)
            t = w.text + " "
            if runs and runs[-1][0] == w.is_bold and runs[-1][1] == w.is_italic and abs(runs[-1][2] - sz) <= 0.8:
                runs[-1][3] += t
            else:
                runs.append([w.is_bold, w.is_italic, sz, t])
    else:
        return [(line.is_bold, line.is_italic, round(float(line.font_size), 1), line.text)]
    return [(bool(r[0]), bool(r[1]), float(r[2]), str(r[3])) for r in runs if str(r[3]).strip()]


def _box_center_in(outer: tuple[float, float, float, float], inner: tuple[float, float, float, float], pad: float = 8.0) -> bool:
    cx = 0.5 * (inner[0] + inner[2])
    cy = 0.5 * (inner[1] + inner[3])
    return (outer[0] - pad) <= cx <= (outer[2] + pad) and (outer[1] - pad) <= cy <= (outer[3] + pad)


def calibrate_heading_hierarchy_ir(
    regions: list[dict[str, Any]],
    ir: PdfPageIR,
    *,
    single_bold_ratio: float = 1.28,
    single_min_pt: float = 2.0,
    hier_size_ratio: float = 1.15,
    hier_gap_pt: float = 1.5,
) -> dict[str, int]:
    """Promote missed bold/large headings, cluster multi-level `#` hierarchy, and wrap bold sub-lines."""
    stats = {"headings_promoted": 0, "hierarchy_updated": 0, "bold_wrapped": 0}
    if not ir.is_digital_pdf or ir.is_garbled_text or not ir.tounicode_clean or not ir.lines or not regions:
        return stats

    lines_info: list[tuple[tuple[float, float, float, float], list[tuple[bool, bool, float, str]]]] = []
    body_szs: list[float] = []
    tot_ch = 0
    bold_ch = 0
    col_lines = [sl for _raw_ln in ir.lines for sl in split_pdf_line_by_column_gaps(_raw_ln)]
    for ln in col_lines:
        runs = _line_runs_from_ir(ln)
        if not runs:
            continue
        lines_info.append((ln.bbox, runs))
        for is_b, _is_i, sz, t in runs:
            nt = len(t.strip())
            if nt >= 1:
                tot_ch += nt
                if is_b:
                    bold_ch += nt
            if nt >= 3 and sz > 0:
                body_szs.extend([sz] * nt)

    if not lines_info or tot_ch < 40:
        return stats
    body_szs.sort()
    body_med = body_szs[len(body_szs) // 2] if body_szs else (ir.median_font_size or 10.0)
    if body_med < 5.0:
        return stats
    bold_frac = bold_ch / max(1.0, float(tot_ch))

    # Step 1: Promote missed bold/large single-line & standalone sub-line headings
    skip_prom = {"table", "image", "header_image", "footer_image", "chart", "figure", "header", "footer", "number", "seal"}
    for rg in regions:
        cat = str(rg.get("category") or "").lower()
        if cat in skip_prom:
            continue
        cnt = str(rg.get("content") or "")
        if "<table" in cnt.lower() or "$" in cnt or "☐" in cnt or "☑" in cnt:
            continue
        bb = rg.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        rb = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))

        if "\n" not in cnt:
            s = cnt.strip()
            if not s or (s.startswith(("#", "-", "*", "•", "|", "<", ">")) and not (s.startswith("**") and s.endswith("**"))):
                continue
            if "~~" in s or "<u>" in s or len(s) > 120 or len(s.split()) > 16:
                continue
            clean = re.sub(r"^\*\*(.+)\*\*$", r"\1", s).strip()
            if not clean or clean.startswith(("#", "-", "*", "•")) or clean.endswith((".", ",", ";", ":")) or _URL_HEADING_RE.search(clean):
                continue
            szs: list[float] = []
            b_c = t_c = 0
            for lbb, runs in lines_info:
                if _box_center_in(rb, lbb, pad=8.0):
                    for is_b, _, sz, t in runs:
                        n = len(t.strip())
                        szs.extend([sz] * n)
                        t_c += n
                        if is_b:
                            b_c += n
            if szs:
                szs.sort()
                med = szs[len(szs) // 2]
                is_breg = bold_frac < 0.60 and b_c >= 0.80 * max(1, t_c)
                if (is_breg and med >= body_med * single_bold_ratio and (med - body_med) >= single_min_pt) or (
                    med >= body_med * 1.48 and (med - body_med) >= 3.0
                ):
                    rg["content"] = f"## {clean}"
                    stats["headings_promoted"] += 1
            continue

        # Multi-line region: promote clearly larger standalone sub-line headings
        big_lines: dict[str, float] = {}
        for lbb, runs in lines_info:
            if not _box_center_in(rb, lbb, pad=8.0):
                continue
            szs = [sz for _, _, sz, t in runs for _ in range(len(t.strip()))]
            if not szs:
                continue
            szs.sort()
            med = szs[len(szs) // 2]
            is_b = bold_frac < 0.60 and sum(len(t.strip()) for b, _, _, t in runs if b) >= 0.75 * len(szs)
            if med >= body_med * 1.25 and (med - body_med) >= 1.5 and (is_b or med >= body_med * 1.35):
                fl = re.sub(r"\s+", " ", " ".join(t.strip() for _, _, _, t in runs)).strip()
                if 3 <= len(fl) <= 95 and len(fl.split()) <= 14 and not fl.endswith((".", ",", ";")):
                    big_lines[fl] = med
        if big_lines:
            lines = cnt.splitlines()
            changed_any = False
            in_fence = False
            for li, ln_s in enumerate(lines):
                s = ln_s.strip()
                if s.startswith("```"):
                    in_fence = not in_fence
                    continue
                if in_fence:
                    continue
                if (
                    not s
                    or (s.startswith(("#", "-", "*", "•", "|", "<", ">")) and not (s.startswith("**") and s.endswith("**")))
                    or "~~" in s
                    or "<u>" in s
                ):
                    continue
                clean = re.sub(r"^\*\*(.+)\*\*$", r"\1", s).strip()
                if (not _URL_HEADING_RE.search(clean)) and re.sub(r"\s+", " ", clean) in big_lines:
                    lines[li] = f"## {clean}"
                    stats["headings_promoted"] += 1
                    changed_any = True
            if changed_any:
                rg["content"] = "\n".join(lines)

    # Step 1b: Demote unmistakable non-heading lines (bare URLs / bibliography links, long body-sized prose sentences)
    for rg in regions:
        cat_d = str(rg.get("category") or "").lower()
        if cat_d in ("table", "image", "header_image", "footer_image", "chart", "figure", "algorithm"):
            continue
        cnt_d = str(rg.get("content") or "")
        if "#" not in cnt_d:
            continue
        bb_d = rg.get("bbox")
        rb_d = (float(bb_d[0]), float(bb_d[1]), float(bb_d[2]), float(bb_d[3])) if isinstance(bb_d, (list, tuple)) and len(bb_d) == 4 else None
        lines_d = cnt_d.splitlines()
        in_fence_d = False
        changed_d = False
        for li_d, ln_d in enumerate(lines_d):
            sd = ln_d.strip()
            if sd.startswith("```"):
                in_fence_d = not in_fence_d
                continue
            if in_fence_d:
                continue
            md_h = re.match(r"^(#{1,6})\s+(.+)$", sd)
            if not md_h:
                continue
            body_d = md_h.group(2).strip()
            demote = False
            body_plain_d = re.sub(r"</?u>|\*\*|~~", "", body_d).strip()
            if _URL_HEADING_RE.search(body_d):
                demote = True
            elif not any(ch.isalpha() for ch in body_plain_d) and not re.match(r"^(?:19|20)\d{2}$", body_plain_d):
                # Bare list numbers (`1.`, `2.`) or pure numeric KPI callouts (`13.5-14.0%`, `<60%`) are never headings
                demote = True
            elif (
                len(body_plain_d) >= 4
                and len(body_plain_d) <= 60
                and body_plain_d.startswith("(")
                and body_plain_d.endswith(")")
                and rb_d is not None
            ):
                # Small parenthetical table-unit/status notes (`(In thousands of U.S. dollars)`, `(Unaudited)`)
                szs_p = [
                    sz
                    for lbb, runs in lines_info
                    if _box_center_in(rb_d, lbb, pad=8.0)
                    for _, _, sz, t in runs
                    for _ in range(len(t.strip()))
                ]
                if szs_p:
                    szs_p.sort()
                    if szs_p[len(szs_p) // 2] <= body_med * 1.15:
                        demote = True
            elif len(body_d.split()) >= 18 and body_d.endswith(".") and rb_d is not None:
                szs_d = [
                    sz
                    for lbb, runs in lines_info
                    if _box_center_in(rb_d, lbb, pad=8.0)
                    for _, _, sz, t in runs
                    for _ in range(len(t.strip()))
                ]
                if szs_d:
                    szs_d.sort()
                    if szs_d[len(szs_d) // 2] <= body_med * 1.15:
                        demote = True
            if demote:
                lines_d[li_d] = body_d
                changed_d = True
        if changed_d:
            rg["content"] = "\n".join(lines_d)

    # Step 1c: Promote plain-text ASCII dashed-underline headings physically verified by `ir.lines`
    # (a short line immediately followed by a pure `--- ---` dashed line 6..25 pt below it)
    ascii_ul_titles: set[str] = set()
    sorted_ir_lines = sorted(ir.lines, key=lambda ln: (ln.bbox[1], ln.bbox[0]))
    for li_a in range(len(sorted_ir_lines) - 1):
        t0 = sorted_ir_lines[li_a].text.strip()
        t1 = sorted_ir_lines[li_a + 1].text.strip()
        dy_a = sorted_ir_lines[li_a + 1].bbox[1] - sorted_ir_lines[li_a].bbox[1]
        if (
            4 <= len(t0) <= 75
            and 4.0 <= dy_a <= 28.0
            and "|" not in t0
            and any(ch.isalpha() for ch in t0)
            and re.match(r"^(?:[-=]{3,}(?:\s+[-=]{3,})*)$", t1)
            and len(t1) >= int(len(t0) * 0.55)
        ):
            ascii_ul_titles.add(re.sub(r"\W+", "", t0.lower()))
    if ascii_ul_titles:
        for rg in regions:
            if str(rg.get("category") or "").lower() in ("table", "image", "chart", "figure", "header", "footer"):
                continue
            cnt_a = str(rg.get("content") or "")
            if not cnt_a or "<table" in cnt_a.lower():
                continue
            lines_a = cnt_a.splitlines()
            ch_a = False
            for idx_la, ln_a in enumerate(lines_a):
                s_a = ln_a.strip()
                if not s_a or s_a.startswith("#") or len(s_a) > 85:
                    continue
                if re.sub(r"\W+", "", s_a.lower()) in ascii_ul_titles:
                    lines_a[idx_la] = f"## {s_a}"
                    ch_a = True
                    stats["headings_promoted"] += 1
            if ch_a:
                rg["content"] = "\n".join(lines_a)

    # Step 2: Cluster multi-level heading hierarchy (`#`..`####`) by font size, bold/italic weight, and section depth
    h_items: list[tuple[dict[str, Any], int | None, float, bool, bool, str]] = []
    for rg in regions:
        cnt = str(rg.get("content") or "")
        bb = rg.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        rb = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        s = cnt.strip()
        m = re.match(r"^(#{1,4})\s+(.+)$", s)
        if m and "\n" not in s:
            szs = []
            b_c = i_c = t_c = 0
            for lbb, runs in lines_info:
                if _box_center_in(rb, lbb, pad=8.0):
                    for is_b, is_it, sz, t in runs:
                        n = len(t.strip())
                        szs.extend([sz] * n)
                        t_c += n
                        if is_b:
                            b_c += n
                        if is_it:
                            i_c += n
            if szs:
                szs.sort()
                h_items.append((rg, None, szs[len(szs) // 2], b_c >= 0.6 * max(1, t_c), i_c >= 0.6 * max(1, t_c), m.group(2)))
        elif "\n" in s and str(rg.get("category") or "").lower() not in ("table", "image", "chart", "figure"):
            for li, ln_s in enumerate(cnt.splitlines()):
                ml = re.match(r"^(#{1,4})\s+(.+)$", ln_s.strip())
                if not ml:
                    continue
                norm_l = re.sub(r"\W+", "", ml.group(2).lower())
                if len(norm_l) < 4:
                    continue
                for lbb, runs in lines_info:
                    if _box_center_in(rb, lbb, pad=8.0):
                        nl = re.sub(r"\W+", "", "".join(t for _, _, _, t in runs).lower())
                        if nl and (norm_l in nl or nl in norm_l):
                            szs = [sz for _, _, sz, t in runs for _ in range(len(t.strip()))]
                            if szs:
                                szs.sort()
                                is_b = sum(len(t.strip()) for b, _, _, t in runs if b) >= 0.6 * len(szs)
                                is_it = sum(len(t.strip()) for _, it, _, t in runs if it) >= 0.6 * len(szs)
                                h_items.append((rg, li, szs[len(szs) // 2], is_b, is_it, ml.group(2)))
                                break

    if len(h_items) >= 2:
        def _hkey(x: tuple[dict[str, Any], int | None, float, bool, bool, str]) -> tuple[float, int, int]:
            return (round(x[2], 1), 1 if x[3] else 0, 0 if x[4] else 1)

        uniq = sorted({_hkey(x) for x in h_items}, reverse=True)
        clusters: list[list[tuple[float, int, int]]] = [[uniq[0]]]
        for key in uniq[1:]:
            prev = clusters[-1][-1]
            sz_diff = prev[0] / max(1.0, key[0]) >= hier_size_ratio and (prev[0] - key[0]) >= hier_gap_pt
            same_sz_style_drop = abs(prev[0] - key[0]) <= 0.5 and key[1:] < prev[1:]
            if sz_diff or same_sz_style_drop:
                clusters.append([key])
            else:
                clusters[-1].append(key)
        s2lvl = {key: min(ci + 1, 4) for ci, cl in enumerate(clusters) for key in cl}
        sec_depths = [_secnum_depth(x[5]) for x in h_items]
        valid_sd = [d for d in sec_depths if d is not None]
        has_multi_sec = len(set(valid_sd)) >= 2 and any(d >= 2 for d in valid_sd)
        rom_flags = [bool(re.match(r"^(?:I|II|III|IV|V|VI|VII|VIII|IX|X)\.\s+[A-Z]", x[5].strip())) for x in h_items]
        let_flags = [bool(re.match(r"^[A-H]\.\s+\S", x[5].strip())) for x in h_items]
        has_rom_let = any(rom_flags) and sum(let_flags) >= 2
        if len(clusters) >= 2 or has_multi_sec or has_rom_let:
            base_num_lvl = 1
            if has_multi_sec:
                d1_lvls = [s2lvl[_hkey(x)] for x, d in zip(h_items, sec_depths, strict=True) if d == 1]
                if d1_lvls:
                    base_num_lvl = min(d1_lvls)
            by_rg: dict[int, tuple[dict[str, Any], dict[int, str]]] = {}
            for idx_h, (x, sd) in enumerate(zip(h_items, sec_depths, strict=True)):
                rg, li, _, _, _, body = x
                lvl = s2lvl[_hkey(x)] if len(clusters) >= 2 else 2
                if has_multi_sec and sd is not None:
                    lvl = min(base_num_lvl + sd - 1, 4)
                elif has_rom_let and len(clusters) == 1:
                    if rom_flags[idx_h]:
                        lvl = 2
                    elif let_flags[idx_h]:
                        lvl = 3
                if li is None:
                    new_cnt = ("#" * lvl) + " " + body
                    if new_cnt != str(rg.get("content") or "").strip():
                        rg["content"] = new_cnt
                        stats["hierarchy_updated"] += 1
                else:
                    by_rg.setdefault(id(rg), (rg, {}))[1][li] = ("#" * lvl) + " " + body
            for rg, lmap in by_rg.values():
                lines = str(rg.get("content") or "").splitlines()
                for li, new_l in lmap.items():
                    if lines[li].strip() != new_l:
                        lines[li] = new_l
                        stats["hierarchy_updated"] += 1
                rg["content"] = "\n".join(lines)

    # Step 3: Standalone all-bold sub-lines inside multi-line prose regions (only when page is not all-bold)
    if bold_frac < 0.60:
        skip_b = skip_prom | {"doc_title", "paragraph_title", "heading"}
        for rg in regions:
            if str(rg.get("category") or "").lower() in skip_b:
                continue
            cnt = str(rg.get("content") or "")
            if not cnt or "<table" in cnt.lower() or "$" in cnt or "\n" not in cnt:
                continue
            bb = rg.get("bbox")
            if not isinstance(bb, (list, tuple)) or len(bb) != 4:
                continue
            rb = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
            bold_norms: set[str] = set()
            for lbb, runs in lines_info:
                if not _box_center_in(rb, lbb, pad=8.0):
                    continue
                tot_c = sum(len(t.strip()) for _, _, _, t in runs)
                b_c = sum(len(t.strip()) for b, _, _, t in runs if b)
                if tot_c >= 4 and b_c == tot_c:
                    fl = re.sub(r"\s+", " ", " ".join(t.strip() for _, _, _, t in runs)).strip()
                    if len(fl.split()) <= 18 and any(ch.isalpha() for ch in fl):
                        bold_norms.add(fl)
            if bold_norms:
                lines = cnt.splitlines()
                changed_b = False
                in_fence_b = False
                for li, ln_s in enumerate(lines):
                    s = ln_s.strip()
                    if s.startswith("```"):
                        in_fence_b = not in_fence_b
                        continue
                    if in_fence_b:
                        continue
                    if not s or s.startswith(("#", "-", "*", "•", "|", "<", ">")) or "**" in s or "~~" in s or "<u>" in s:
                        continue
                    if re.sub(r"\s+", " ", s) in bold_norms and len(s.split()) <= 18:
                        lines[li] = f"**{s}**"
                        stats["bold_wrapped"] += 1
                        changed_b = True
                if changed_b:
                    rg["content"] = "\n".join(lines)

    return stats


def detect_rich_inline_styles_ir(
    ir: PdfPageIR,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect `***bold+italic***`, pastel vector `<mark>` highlight, and compact `<sup>` spans from `PdfPageIR`."""
    if not ir.is_digital_pdf or not ir.tounicode_clean or not ir.lines:
        return [], [], []

    bold_italic_items: list[dict[str, Any]] = []
    highlight_items: list[dict[str, Any]] = []
    sup_items: list[dict[str, Any]] = []

    # Bright pastel yellow/cyan/green vector fill strips matching single text-line height
    hl_rects: list[tuple[float, float, float, float]] = []
    for rc in ir.rects:
        if not rc.filled or not rc.fill_color:
            continue
        r_c, g_c, b_c = rc.fill_color[0] / 255.0, rc.fill_color[1] / 255.0, rc.fill_color[2] / 255.0
        rw, rh = rc.x1 - rc.x0, rc.y1 - rc.y0
        is_bright_yellow = r_c > 0.85 and g_c > 0.80 and b_c < 0.55
        is_bright_cyan = r_c < 0.55 and g_c > 0.82 and b_c > 0.85
        is_bright_green = r_c < 0.65 and g_c > 0.85 and b_c < 0.65
        if (is_bright_yellow or is_bright_cyan or is_bright_green) and 8.0 <= rh <= 38.0 and 18.0 <= rw <= 920.0:
            hl_rects.append((rc.x0, rc.y0, rc.x1, rc.y1))

    col_lines = [sl for _raw_ln in ir.lines for sl in split_pdf_line_by_column_gaps(_raw_ln)]
    for ln in col_lines:
        lchars = ln.chars
        if not lchars:
            continue
        nonws = [c for c in lchars if not c.ch.isspace()]
        if len(nonws) < 3:
            continue

        # 1. Bold+Italic (`***...***`) on mixed lines
        n_bi = sum(1 for c in nonws if c.is_bold and c.is_italic)
        if 0 < n_bi < len(nonws):
            bi_flags = [(not c.ch.isspace()) and c.is_bold and c.is_italic for c in lchars]
            _collect_char_flag_runs(lchars, bi_flags, bold_italic_items)

        # 2. Vector `<mark>` highlight runs
        if hl_rects:
            hl_flags: list[bool] = []
            for c in lchars:
                if c.ch.isspace():
                    hl_flags.append(False)
                    continue
                cx = 0.5 * (c.bbox[0] + c.bbox[2])
                cy = 0.5 * (c.bbox[1] + c.bbox[3])
                hl_flags.append(any(hx0 <= cx <= hx1 and hy0 <= cy <= hy1 for hx0, hy0, hx1, hy1 in hl_rects))
            if any(hl_flags):
                _collect_char_flag_runs(lchars, hl_flags, highlight_items)

        # 3. Compact elevated `<sup>` spans
        if len(ln.words) >= 2:
            szs = sorted(w.font_size for w in ln.words if w.font_size > 0)
            y1s = sorted(w.bbox[3] for w in ln.words)
            if szs and y1s:
                med_sz = szs[len(szs) // 2]
                med_y1 = y1s[len(y1s) // 2]
                med_h = max(4.0, ln.bbox[3] - ln.bbox[1])
                for idx_w, w in enumerate(ln.words):
                    wt = w.text.strip()
                    if not wt or not _SUP_TEXT_RE.match(wt):
                        continue
                    if len(wt) >= 2 and wt.isalpha():
                        continue
                    if not (w.font_size > 0 and w.font_size <= 0.78 * med_sz and w.bbox[3] <= med_y1 - 0.16 * med_h):
                        continue
                    if idx_w == 0:
                        if _BRACKET_CITE_RE.match(wt) and idx_w + 1 < len(ln.words):
                            sup_items.append({"text": wt, "prev": "", "next": ln.words[idx_w + 1].text.strip(), "bbox": w.bbox})
                        continue
                    prev_w = ln.words[idx_w - 1].text.strip()
                    if not prev_w or not (prev_w[-1].isalnum() or prev_w[-1] in ".,;:()[]\"”’'%"):
                        continue
                    if _ORDINAL_RE.match(wt) and prev_w[-1].isdigit():
                        continue
                    if wt.upper() in ("TM", "SM", "R", "C"):
                        continue
                    nxt_w = ln.words[idx_w + 1].text.strip() if idx_w + 1 < len(ln.words) else ""
                    sup_items.append({"text": wt, "prev": prev_w, "next": nxt_w, "bbox": w.bbox})

    return bold_italic_items, highlight_items, sup_items


def _collect_char_flag_runs(lchars: tuple[PdfChar, ...], flags: list[bool], dest: list[dict[str, Any]]) -> None:
    n = len(lchars)
    # Bridge single whitespace inside a run
    bridged = list(flags)
    for i in range(1, n - 1):
        if not bridged[i] and lchars[i].ch.isspace() and bridged[i - 1] and bridged[i + 1]:
            bridged[i] = True
    i = 0
    while i < n:
        if not bridged[i]:
            i += 1
            continue
        j = i
        while j < n and bridged[j]:
            j += 1
        phrase = "".join(c.ch for c in lchars[i:j]).strip()
        if len(phrase) >= 2 and any(ch.isalpha() for ch in phrase):
            prev_s = "".join(c.ch for c in lchars[:i]).strip().split()
            next_s = "".join(c.ch for c in lchars[j:]).strip().split()
            bx = (
                min(c.bbox[0] for c in lchars[i:j]),
                min(c.bbox[1] for c in lchars[i:j]),
                max(c.bbox[2] for c in lchars[i:j]),
                max(c.bbox[3] for c in lchars[i:j]),
            )
            dest.append(
                {
                    "text": phrase,
                    "prev": " ".join(prev_s[-3:]),
                    "next": " ".join(next_s[:3]),
                    "bbox": bx,
                }
            )
        i = j
