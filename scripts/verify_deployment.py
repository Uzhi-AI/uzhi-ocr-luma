#!/usr/bin/env python3
"""Stdlib-only live deployment verifier for Uzhi-OCR Luma 3.1 vLLM + HTTP API server.

Checks:
  1. Upstream vLLM ``/v1/models`` exposes the expected served model ID.
  2. ``uzhi-ocr-luma serve`` ``/health`` returns HTTP 200 with ``status == "ok"``.
  3. ``uzhi-ocr-luma serve`` ``/v1/models`` returns HTTP 200.
  4. Optional live ``POST /parse`` smoke test on ``--file`` (PDF or image) verifying
     non-empty Markdown output and zero repetition loops.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

DEFAULT_VLLM_URL = "http://127.0.0.1:8096/v1"
DEFAULT_SERVE_URL = "http://127.0.0.1:18091"
DEFAULT_MODEL_NAME = "uzhi-ocr-luma-3.1"

_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_TEXT_LOOP_RE = re.compile(r"([^\s].{10,78}[^\s])\1{3,}")
_SHORT_LOOP_RE = re.compile(r"([^\s|]{1,12}(?:[\s,、，.。]{0,4}))\1{11,}")
_RULE_LINE_RE = re.compile(r"^[\s|:=\-*_~`#]+$")


def _build_opener(url: str) -> urllib.request.OpenerDirector:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host in {"127.0.0.1", "localhost", "::1"}:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _http_request(
    url: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with _build_opener(url).open(req, timeout=timeout) as resp:
            return int(resp.getcode() or 0), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


def _normalize_models_url(vllm_url: str) -> str:
    base = vllm_url.rstrip("/")
    if base.endswith("/models"):
        return base
    if base.endswith("/v1"):
        return f"{base}/models"
    return f"{base}/v1/models"


def _build_multipart(
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, bytes, str]],
) -> tuple[bytes, str]:
    boundary = f"----UzhiOCRLumaVerify{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for field_name, filename, content, content_type in files:
        safe = filename.replace('"', "_").replace("\r", "").replace("\n", "")
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{safe}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode()
        )
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def detect_repetition_loop(text: str) -> str | None:
    if not text:
        return None
    for label, pat in (("text_loop", _TEXT_LOOP_RE), ("short_token_loop", _SHORT_LOOP_RE)):
        loop_m = pat.search(text)
        if loop_m is not None:
            return f"{label} ({loop_m.group(1)[:40]!r})"
    prev, run = "", 0
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if len(line) < 10 or _RULE_LINE_RE.match(line):
            prev, run = "", 0
            continue
        if line == prev:
            run += 1
            if run >= 8:
                return f"repeated_line_loop (count>={run})"
        else:
            prev, run = line, 1
    return None


def build_parser() -> argparse.ArgumentParser:
    serve_port = (os.getenv("UZHI_OCR_LUMA_PORT") or "").strip() or "18091"
    default_serve_url = f"http://127.0.0.1:{serve_port}"
    default_model = (os.getenv("UZHI_OCR_LUMA_MODEL_NAME") or "").strip() or DEFAULT_MODEL_NAME
    parser = argparse.ArgumentParser(description="Verify live Uzhi-OCR Luma 3.1 vLLM + HTTP API deployment")
    parser.add_argument(
        "--vllm-url",
        default=(os.getenv("UZHI_OCR_LUMA_VLLM_URL") or "").strip() or DEFAULT_VLLM_URL,
        help="Upstream vLLM OpenAI-compatible base URL (comma-separated supported)",
    )
    parser.add_argument("--serve-url", default=default_serve_url, help="uzhi-ocr-luma serve base URL")
    parser.add_argument(
        "--vllm-api-key",
        default=os.getenv("UZHI_OCR_LUMA_API_KEY", ""),
        help="Optional Bearer key for upstream vLLM (default: UZHI_OCR_LUMA_API_KEY)",
    )
    parser.add_argument(
        "--require-models",
        default=default_model,
        help=f"Comma-separated required vLLM model IDs (default: {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument("--file", type=Path, default=None, help="Optional PDF or image for live POST /parse smoke test")
    parser.add_argument(
        "--pipeline-mode",
        type=str,
        choices=["pure_1pass", "1pass", "adaptive_1p5"],
        default=None,
        help="Optional pipeline_mode Form parameter for POST /parse smoke test",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="HTTP timeout in seconds (default: 300)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    required = [m.strip() for m in args.require_models.split(",") if m.strip()]
    vllm_headers: dict[str, str] = {}
    vllm_key = (args.vllm_api_key or "").strip()
    if vllm_key and vllm_key.upper() != "EMPTY":
        vllm_headers["Authorization"] = f"Bearer {vllm_key}"
    checks: list[tuple[str, bool, str]] = []

    # 1. Upstream vLLM /v1/models
    vllm_urls = [u.strip() for u in args.vllm_url.split(",") if u.strip()] or [DEFAULT_VLLM_URL]
    for idx, raw_url in enumerate(vllm_urls):
        check_name = "vllm_models" if len(vllm_urls) == 1 else f"vllm_models_{idx + 1}"
        m_url = _normalize_models_url(raw_url)
        try:
            st, body = _http_request(m_url, headers=vllm_headers, timeout=15.0)
            if st != 200:
                checks.append((check_name, False, f"HTTP {st} {body.decode(errors='replace')[:140]}"))
                continue
            ids = [d["id"] for d in json.loads(body.decode()).get("data", []) if isinstance(d, dict) and "id" in d]
            missing = [m for m in required if m not in ids]
            checks.append((check_name, not missing, f"models={ids}, missing={missing}"))
        except Exception as exc:  # noqa: BLE001
            checks.append((check_name, False, str(exc)))

    # 2. uzhi-ocr-luma serve /health
    h_url = f"{args.serve_url.rstrip('/')}/health"
    try:
        st, body = _http_request(h_url, timeout=15.0)
        ok_h = st == 200 and json.loads(body.decode()).get("status") == "ok"
        checks.append(("serve_health", ok_h, f"HTTP {st} {body.decode(errors='replace')[:140]}"))
    except Exception as exc:  # noqa: BLE001
        checks.append(("serve_health", False, str(exc)))

    # 3. uzhi-ocr-luma serve /v1/models
    sm_url = f"{args.serve_url.rstrip('/')}/v1/models"
    try:
        st, body = _http_request(sm_url, timeout=15.0)
        checks.append(("serve_models", st == 200, f"HTTP {st} {body.decode(errors='replace')[:140]}"))
    except Exception as exc:  # noqa: BLE001
        checks.append(("serve_models", False, str(exc)))

    # 4. Optional POST /parse smoke test
    if args.file is not None:
        fpath: Path = args.file
        if not fpath.is_file():
            checks.append(("parse_file", False, f"file not found: {fpath}"))
        else:
            ct = mimetypes.guess_type(fpath.name)[0] or "application/octet-stream"
            fields: list[tuple[str, str]] = []
            if args.pipeline_mode:
                fields.append(("pipeline_mode", args.pipeline_mode))
            body, mct = _build_multipart(fields, [("file", fpath.name, fpath.read_bytes(), ct)])
            t0 = time.monotonic()
            try:
                st, resp = _http_request(
                    f"{args.serve_url.rstrip('/')}/parse",
                    method="POST",
                    data=body,
                    headers={"Content-Type": mct},
                    timeout=args.timeout,
                )
                dt = time.monotonic() - t0
                if st != 200:
                    checks.append(("parse_file", False, f"HTTP {st} elapsed={dt:.2f}s {resp.decode(errors='replace')[:140]}"))
                else:
                    data = json.loads(resp.decode())
                    md = str(data.get("md_content") or "")
                    loop = detect_repetition_loop(md)
                    html_tbls = len(_HTML_TABLE_RE.findall(md))
                    ok = bool(md.strip()) and loop is None
                    checks.append(
                        (
                            "parse_file",
                            ok,
                            f"elapsed={dt:.2f}s pages={data.get('num_pages')} chars={len(md)} "
                            f"html_tables={html_tbls} loop={loop or 'NONE'}",
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                checks.append(("parse_file", False, str(exc)))

    all_ok = True
    for name, ok, detail in checks:
        all_ok = all_ok and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
