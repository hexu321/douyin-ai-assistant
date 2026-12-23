"""Douyin share-text / URL parser and defensive payload extractor.

Supports both legacy Douyin play_addr URI structures and newer direct-CDN URL formats.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse


URL_RE = re.compile(r"https?://[^\s<>\"'\]）}]+", re.IGNORECASE)
AWEME_ID_PATTERNS = [
    re.compile(r"/video/(\d{8,25})"),
    re.compile(r"/note/(\d{8,25})"),
    re.compile(r"modal_id=(\d{8,25})"),
    re.compile(r"aweme_id=(\d{8,25})"),
]
LEGACY_PLAY_URL_TEMPLATE = (
    "https://aweme.snssdk.com/aweme/v1/play/?video_id={uri}&ratio=720p&line=0"
)
DIRECT_CDN_HINTS = (
    "douyinvod.com",
    "zjcdn.com",
    "bytevcloudapi.com",
    "snssdk.com/aweme/v1/play",
)


@dataclass
class ParsedVideo:
    video_id: str
    title: str
    author: str = "未知作者"
    source_url: str = ""
    media_url: str | None = None
    duration_sec: float | None = None
    url_format: str = "unknown"
    warnings: list[str] = field(default_factory=list)


def extract_share_url(text: str) -> str | None:
    """Extract the first HTTP/HTTPS URL from a Douyin share string or raw URL."""
    if not text:
        return None
    match = URL_RE.search(text.strip())
    if not match:
        return None
    return match.group(0).rstrip(".,;!?，。；！？)）】」")


def extract_video_id(text_or_url: str) -> str:
    """Extract numeric Douyin aweme_id or derive a stable short hash ID."""
    if text_or_url:
        for pat in AWEME_ID_PATTERNS:
            m = pat.search(text_or_url)
            if m:
                return m.group(1)
    digest = hashlib.sha1((text_or_url or "empty").encode("utf-8")).hexdigest()[:12]
    return f"vid_{digest}"


def normalize_play_url(url_or_uri: str | None) -> tuple[str | None, str]:
    """Normalize legacy Douyin play URI or watermark URL into a playable direct URL.

    Returns (normalized_url, format_label).
    """
    if not url_or_uri or not isinstance(url_or_uri, str):
        return None, "missing"
    raw = url_or_uri.strip()
    if not raw:
        return None, "missing"

    if raw.startswith(("http://", "https://")):
        cleaned = raw.replace("/playwm/", "/play/")
        parsed = urlparse(cleaned)
        host_and_path = f"{parsed.netloc}{parsed.path}".lower()
        if any(hint in host_and_path for hint in DIRECT_CDN_HINTS):
            fmt = "legacy_playwm_normalized" if "/playwm/" in raw else "direct_cdn_url"
            return cleaned, fmt
        return cleaned, "generic_http_url"

    # Legacy Douyin video URI token (e.g. v0200fg10000xxxxxxxxxxxx)
    if re.fullmatch(r"[A-Za-z0-9_\-]{12,128}", raw):
        return LEGACY_PLAY_URL_TEMPLATE.format(uri=raw), "legacy_uri_template"

    return None, "unrecognized"


def _dig(obj: Any, *keys: str) -> Any:
    cur = obj
    for key in keys:
        if isinstance(cur, dict):
            cur = cur.get(key)
        else:
            return None
    return cur


def _unwrap_aweme(payload: dict[str, Any]) -> dict[str, Any]:
    """Unwrap common Douyin API response envelopes defensively."""
    if not isinstance(payload, dict):
        return {}
    if isinstance(payload.get("aweme_detail"), dict):
        return payload["aweme_detail"]
    item_list = payload.get("item_list")
    if isinstance(item_list, list) and item_list and isinstance(item_list[0], dict):
        return item_list[0]
    data = payload.get("data")
    if isinstance(data, dict):
        if isinstance(data.get("aweme_detail"), dict):
            return data["aweme_detail"]
        if isinstance(data.get("item_list"), list) and data["item_list"]:
            first = data["item_list"][0]
            if isinstance(first, dict):
                return first
        return data
    return payload


def parse_douyin_payload(payload: dict[str, Any], source_url: str = "") -> ParsedVideo:
    """Defensively parse Douyin API / scraper JSON into a normalized ParsedVideo."""
    warnings: list[str] = []
    item = _unwrap_aweme(payload)

    aweme_id = str(item.get("aweme_id") or item.get("video_id") or "").strip()
    if not aweme_id:
        aweme_id = extract_video_id(source_url or str(item.get("desc") or ""))
        warnings.append("missing_aweme_id_derived_hash")

    title = str(
        item.get("desc")
        or item.get("title")
        or _dig(item, "share_info", "share_title")
        or f"抖音视频 {aweme_id}"
    ).strip()

    author = str(
        _dig(item, "author", "nickname")
        or item.get("author_name")
        or (item.get("author") if isinstance(item.get("author"), str) else "")
        or "未知作者"
    ).strip()

    raw_duration = item.get("duration") or _dig(item, "video", "duration")
    duration_sec: float | None = None
    if isinstance(raw_duration, (int, float)) and raw_duration > 0:
        # Douyin API frequently reports duration in milliseconds
        duration_sec = round(raw_duration / 1000.0, 2) if raw_duration > 1000 else float(raw_duration)

    # Candidate extraction order:
    # 1. Direct CDN URL fields (newer format)
    # 2. video.play_addr.url_list (standard/new format)
    # 3. video.bit_rate[0].play_addr.url_list
    # 4. video.play_addr.uri (legacy URI token)
    candidates: list[str] = []
    for direct_key in ("media_url", "play_url", "video_url"):
        val = item.get(direct_key)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip())

    play_addr = _dig(item, "video", "play_addr") or item.get("play_addr")
    if isinstance(play_addr, dict):
        url_list = play_addr.get("url_list")
        if isinstance(url_list, list):
            for u in url_list:
                if isinstance(u, str) and u.strip():
                    candidates.append(u.strip())
        uri = play_addr.get("uri")
        if isinstance(uri, str) and uri.strip():
            candidates.append(uri.strip())

    bit_rate = _dig(item, "video", "bit_rate")
    if isinstance(bit_rate, list):
        for entry in bit_rate:
            url_list = _dig(entry, "play_addr", "url_list")
            if isinstance(url_list, list):
                for u in url_list:
                    if isinstance(u, str) and u.strip():
                        candidates.append(u.strip())

    media_url: str | None = None
    url_format = "missing"
    for cand in candidates:
        norm, fmt = normalize_play_url(cand)
        if norm:
            media_url = norm
            url_format = fmt
            break

    if not media_url:
        warnings.append("no_playable_media_url_found")

    return ParsedVideo(
        video_id=aweme_id,
        title=title,
        author=author,
        source_url=source_url or str(item.get("share_url") or ""),
        media_url=media_url,
        duration_sec=duration_sec,
        url_format=url_format,
        warnings=warnings,
    )


def parse_share_text(
    share_text: str,
    title_hint: str | None = None,
    author_hint: str | None = None,
    media_url_hint: str | None = None,
) -> ParsedVideo:
    """Parse a raw Douyin share string or URL into a ParsedVideo."""
    cleaned = (share_text or "").strip()
    url = extract_share_url(cleaned) or ""
    video_id = extract_video_id(url or cleaned)

    # Remove URL and boilerplate Douyin share noise to recover title
    text_wo_url = URL_RE.sub("", cleaned).strip()
    text_wo_url = re.sub(
        r"^\d+\.\d+\s+.*?复制打开抖音[，,、\s]*|打开抖音.*?查看.*?$|https?://\S+",
        "",
        text_wo_url,
    ).strip(" ：:，,。")

    title = (title_hint or text_wo_url or f"抖音视频 {video_id}").strip()
    author = (author_hint or "未知作者").strip()
    media_url, fmt = normalize_play_url(media_url_hint or (url if "douyinvod.com" in url else None))

    warnings: list[str] = []
    if not url:
        warnings.append("no_url_in_share_text")
    if not media_url:
        warnings.append("media_url_unresolved_offline")

    return ParsedVideo(
        video_id=video_id,
        title=title,
        author=author,
        source_url=url,
        media_url=media_url,
        url_format=fmt,
        warnings=warnings,
    )
