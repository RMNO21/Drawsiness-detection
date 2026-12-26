#!/usr/bin/env python3
"""Offline HTML + asset bundler with explicit missing-asset manifest logging.

Fetches and localizes/inlines CSS, JS, images, fonts, and WASM files referenced
by a local HTML file or HTTP(S) URL into a self-contained offline bundle folder.
Any external asset that cannot be fetched/inlined is recorded explicitly in
``bundle/manifest.json`` under ``missing_assets`` instead of failing silently.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ASSET_TAG_RE = re.compile(
    r"""(?P<prefix><(?P<tag>script|link|img|source)\b[^>]*?\b(?P<attr>src|href)\s*=\s*["'])(?P<url>[^"']+)(?P<suffix>["'])""",
    re.IGNORECASE,
)
CSS_URL_RE = re.compile(r"""url\(\s*["']?(?P<url>[^"')]+)["']?\s*\)""", re.IGNORECASE)
EXTERNAL_SCHEME_RE = re.compile(r"^(?:https?:)?//", re.IGNORECASE)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_external(url: str) -> bool:
    u = url.strip()
    if not u or u.startswith(("#", "data:", "blob:", "javascript:", "mailto:")):
        return False
    return bool(EXTERNAL_SCHEME_RE.match(u))


def _guess_mime(url: str, header_ct: str | None = None) -> str:
    if header_ct:
        ct = header_ct.split(";")[0].strip().lower()
        if ct and ct != "application/octet-stream":
            return ct
    guessed, _ = mimetypes.guess_type(urllib.parse.urlsplit(url).path)
    return guessed or "application/octet-stream"


def _fetch_url(url: str, timeout: float = 15.0) -> tuple[bytes, str]:
    full_url = f"https:{url}" if url.startswith("//") else url
    req = urllib.request.Request(full_url, headers={"User-Agent": "OfflineBundleHarness/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
        mime = _guess_mime(full_url, resp.headers.get("Content-Type"))
        return data, mime


def _safe_filename(url: str, digest: str, mime: str) -> str:
    path = urllib.parse.urlsplit(url).path
    name = Path(path).name
    if not name or "." not in name:
        ext = mimetypes.guess_extension(mime) or ".bin"
        name = f"asset_{digest[:10]}{ext}"
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return f"{digest[:8]}_{cleaned}"


def bundle_html(
    input_source: str,
    out_dir: Path,
    inline_max_bytes: int = 128 * 1024,
    offline_only: bool = False,
) -> dict[str, Any]:
    """Bundle an HTML file or URL and emit ``manifest.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    is_remote_input = _is_external(input_source)
    base_url: str | None = None
    base_dir: Path | None = None

    if is_remote_input:
        raw_bytes, _ = _fetch_url(input_source)
        html = raw_bytes.decode("utf-8", errors="replace")
        base_url = input_source
    else:
        src_path = Path(input_source).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"Input HTML not found: {src_path}")
        html = src_path.read_text(encoding="utf-8")
        base_dir = src_path.parent

    localized: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    cache: dict[str, str] = {}

    def localize_ref(raw_url: str, kind: str, inline_data_uri: bool = False) -> str:
        url = raw_url.strip()
        if not url or url.startswith(("#", "data:", "blob:", "javascript:", "mailto:")):
            return raw_url
        if url in cache:
            return cache[url]

        resolved_url = url
        is_ext = _is_external(url)
        if not is_ext and base_url:
            resolved_url = urllib.parse.urljoin(base_url, url)
            is_ext = _is_external(resolved_url)

        try:
            if is_ext:
                if offline_only:
                    raise RuntimeError("offline_only=True: skipped external network fetch")
                data, mime = _fetch_url(resolved_url)
            else:
                assert base_dir is not None
                local_path = (base_dir / url.split("?")[0].split("#")[0]).resolve()
                if not local_path.is_file():
                    raise FileNotFoundError(f"Local asset not found: {local_path}")
                data = local_path.read_bytes()
                mime = _guess_mime(str(local_path))

            digest = _sha256_bytes(data)
            if inline_data_uri and len(data) <= inline_max_bytes:
                b64 = base64.b64encode(data).decode("ascii")
                replacement = f"data:{mime};base64,{b64}"
                mode = "inlined_data_uri"
            else:
                fname = _safe_filename(resolved_url, digest, mime)
                dest = assets_dir / fname
                dest.write_bytes(data)
                replacement = f"assets/{fname}"
                mode = "localized_file"

            cache[url] = replacement
            localized.append(
                {
                    "original_url": raw_url,
                    "resolved_url": resolved_url,
                    "kind": kind,
                    "mode": mode,
                    "target": replacement if mode == "localized_file" else "<data-uri>",
                    "mime": mime,
                    "bytes": len(data),
                    "sha256": digest,
                }
            )
            return replacement
        except (OSError, urllib.error.URLError, RuntimeError, ValueError) as exc:
            missing.append(
                {
                    "original_url": raw_url,
                    "resolved_url": resolved_url,
                    "kind": kind,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            cache[url] = raw_url
            return raw_url

    def _replace_tag(match: re.Match[str]) -> str:
        prefix = match.group("prefix")
        tag = match.group("tag").lower()
        attr = match.group("attr").lower()
        url = match.group("url")
        suffix = match.group("suffix")
        inline_ok = tag in {"img", "link"} and attr == "src"
        new_url = localize_ref(url, f"{tag}.{attr}", inline_data_uri=inline_ok)
        return f"{prefix}{new_url}{suffix}"

    def _replace_css_url(match: re.Match[str]) -> str:
        raw_url = match.group("url").strip()
        if raw_url.startswith(("data:", "#")):
            return match.group(0)
        new_url = localize_ref(raw_url, "css.url", inline_data_uri=True)
        return f"url('{new_url}')"

    # Preserve all DOM IDs and event hooks: only rewrite asset URLs
    bundled_html = ASSET_TAG_RE.sub(_replace_tag, html)
    bundled_html = CSS_URL_RE.sub(_replace_css_url, bundled_html)

    app_out = out_dir / "app.html"
    app_out.write_text(bundled_html, encoding="utf-8")

    manifest: dict[str, Any] = {
        "bundle_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_source": input_source,
        "output_html": str(app_out.name),
        "output_sha256": _sha256_bytes(bundled_html.encode("utf-8")),
        "localized_count": len(localized),
        "missing_count": len(missing),
        "localized_assets": localized,
        "missing_assets": missing,
    }
    manifest_out = out_dir / "manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    default_input = str(Path(__file__).resolve().parent / "engine_app.html")
    default_out = str(Path(__file__).resolve().parent / "bundle")

    parser = argparse.ArgumentParser(
        description="Fetch and localize an HTML app + assets into an offline bundle."
    )
    parser.add_argument(
        "--input",
        default=default_input,
        help="Local HTML path or HTTP(S) URL (default: offline_demo/engine_app.html)",
    )
    parser.add_argument(
        "--out",
        default=default_out,
        help="Output bundle directory (default: offline_demo/bundle)",
    )
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Do not fetch remote URLs; log them as missing in manifest.json",
    )
    args = parser.parse_args(argv)

    manifest = bundle_html(args.input, Path(args.out), offline_only=args.offline_only)
    print(
        f"Bundle written to {Path(args.out) / 'app.html'} "
        f"(localized={manifest['localized_count']}, missing={manifest['missing_count']})"
    )
    if manifest["missing_count"] > 0:
        print("Missing assets logged in manifest.json:", file=sys.stderr)
        for item in manifest["missing_assets"]:
            print(f"  - [{item['kind']}] {item['resolved_url']}: {item['error']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
