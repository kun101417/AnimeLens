"""Safe handling of official Bangumi character portrait URLs.

Pure functions, no network/file IO. Standard library only.
"""

import re
import urllib.parse

ALLOWED_HOSTS = frozenset({"api.bgm.tv", "lain.bgm.tv"})

_PLACEHOLDER_TOKENS = ("no_icon", "info_only", "default_avatar")
_SIZE_PREFIX_RE = re.compile(r"^/r/\d+/pic/crt/")
_SIZE_SUFFIX_RE = re.compile(r"^(/pic/crt/)[gmcs]/")

FALLBACK_URL_TEMPLATE = "https://api.bgm.tv/v0/characters/{bangumi_id}/image?type=large"


def _validate_bangumi_id(bangumi_id):
    if isinstance(bangumi_id, bool) or not isinstance(bangumi_id, int):
        raise ValueError(f"bangumi_id must be int, got {type(bangumi_id).__name__}")
    if bangumi_id <= 0:
        raise ValueError(f"bangumi_id must be > 0, got {bangumi_id}")


def is_allowed_bangumi_url(url):
    """True iff url is https and its hostname (case-insensitive) is an allowed host."""
    if not isinstance(url, str):
        return False
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    hostname = parts.hostname
    if parts.scheme != "https" or hostname is None:
        return False
    if parts.username is not None or parts.password is not None or parts.port is not None:
        return False
    return hostname.lower() in ALLOWED_HOSTS


def is_valid_bangumi_portrait_url(url):
    """True iff url is an https lain.bgm.tv portrait path without placeholder tokens."""
    if not is_allowed_bangumi_url(url):
        return False
    parts = urllib.parse.urlsplit(url)
    if parts.hostname.lower() != "lain.bgm.tv":
        return False
    path = parts.path or ""
    if "/pic/crt/" not in path:
        return False
    lowered = path.lower()
    return not any(token in lowered for token in _PLACEHOLDER_TOKENS)


def canonical_bangumi_portrait_url(image_url, bangumi_id):
    """Return a safe official portrait URL for the character.

    Uses the original lain.bgm.tv /pic/crt/ URL (normalized to the large
    variant) when valid; otherwise falls back to the official v0 API
    endpoint for the given character id.
    """
    _validate_bangumi_id(bangumi_id)

    fallback = FALLBACK_URL_TEMPLATE.format(bangumi_id=bangumi_id)

    if not is_valid_bangumi_portrait_url(image_url):
        return fallback

    parts = urllib.parse.urlsplit(image_url)
    path = parts.path

    # Normalize size-prefixed paths: /r/400/pic/crt/... -> /pic/crt/...
    path = _SIZE_PREFIX_RE.sub("/pic/crt/", path)
    # Normalize variant letter to large: /pic/crt/g/... -> /pic/crt/l/...
    path = _SIZE_SUFFIX_RE.sub(r"\1l/", path)

    return urllib.parse.urlunsplit(("https", "lain.bgm.tv", path, "", ""))


def min_portrait_side(source_site):
    """Minimum acceptable portrait side length for a source site."""
    return 64 if source_site == "bangumi" else 128


def select_portrait_crop(regions, source_site):
    """Pick the best crop box from detected person regions."""
    if not regions:
        return None
    if len(regions) == 1:
        return regions[0]["box"]
    if source_site != "bangumi":
        raise ValueError("Multiple detected persons: needs crop identity annotations")

    def score(region):
        x1, y1, x2, y2 = region["box"]
        area = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
        return area * max(0.0, float(region.get("detection_score", 0.0)))

    def detection(region):
        return max(0.0, float(region.get("detection_score", 0.0)))

    def area(region):
        x1, y1, x2, y2 = region["box"]
        return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))

    best = max(regions, key=lambda r: (score(r), detection(r), area(r)))
    return best["box"]


def source_group_keys(row, source_key_fn):
    """Non-empty grouping keys for dataset source deduplication."""
    keys = []
    skey = source_key_fn(row)
    if skey:
        keys.append(str(skey))
    site = row.get("source_site") or "danbooru"
    if site == "danbooru":
        if row.get("parent_id"):
            keys.append(f"danbooru-parent:{row['parent_id']}")
        if row.get("post_id"):
            keys.append(f"danbooru-parent:{row['post_id']}")
    return keys

