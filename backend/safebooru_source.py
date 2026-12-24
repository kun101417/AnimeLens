"""Conservative Safebooru post filtering and URL validation (stdlib only, no IO)."""

from __future__ import annotations

import urllib.parse

ALLOWED_SAFEBOORU_HOSTS = frozenset({"safebooru.org"})

ALLOWED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})

MULTI_OR_NON_SOLO_TAGS = frozenset({
    "2girls",
    "3girls",
    "4girls",
    "5girls",
    "6+girls",
    "multiple_girls",
    "2boys",
    "3boys",
    "4boys",
    "5boys",
    "6+boys",
    "multiple_boys",
    "multiple_others",
    "group",
    "crowd",
    "cosplay",
    "photo",
    "comic",
    "4koma",
    "2koma",
    "crossover",
})


def is_allowed_safebooru_url(url: object) -> bool:
    """True iff url is https on safebooru.org with no credentials or custom port."""
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        parts = urllib.parse.urlsplit(url.strip())
    except ValueError:
        return False
    hostname = parts.hostname
    if parts.scheme != "https" or hostname is None:
        return False
    if parts.username is not None or parts.password is not None or parts.port is not None:
        return False
    return hostname.lower() in ALLOWED_SAFEBOORU_HOSTS


def safebooru_image_url(post: dict) -> str | None:
    """Prefer valid https safebooru sample_url, falling back to file_url."""
    if not isinstance(post, dict):
        return None
    for field in ("sample_url", "file_url"):
        candidate = post.get(field)
        if not is_allowed_safebooru_url(candidate):
            continue
        path = (urllib.parse.urlsplit(candidate.strip()).path or "").lower()
        if any(path.endswith(ext) for ext in ALLOWED_IMAGE_EXTENSIONS):
            return candidate.strip()
    return None


def is_eligible_safebooru_post(
    post: object,
    target_tag: str,
    known_character_tags=None,
    existing_md5s=None,
) -> tuple[bool, str]:
    """Validate a Safebooru post conservatively for single-character SFW collection."""
    if not isinstance(post, dict):
        return False, "invalid_post"
    post_id = post.get("id")
    if isinstance(post_id, bool) or not isinstance(post_id, int) or post_id <= 0:
        return False, "invalid_post_id"
    status = str(post.get("status") or "").lower()
    if status in {"deleted", "banned"}:
        return False, "deleted_or_banned"
    rating = str(post.get("rating") or "").lower()
    if rating not in {"safe", "general"}:
        return False, "non_safe_rating"
    md5 = str(post.get("hash") or "").lower()
    if existing_md5s and md5 and md5 in existing_md5s:
        return False, "duplicate_md5"
    width = post.get("width")
    height = post.get("height")
    if (
        isinstance(width, (int, float))
        and not isinstance(width, bool)
        and isinstance(height, (int, float))
        and not isinstance(height, bool)
    ):
        if width < 128 or height < 128 or width * height > 24_000_000:
            return False, "invalid_dimensions"
    tags = set(str(post.get("tags") or "").split())
    if target_tag not in tags or "solo" not in tags:
        return False, "missing_target_or_solo"
    if tags & MULTI_OR_NON_SOLO_TAGS:
        return False, "non_solo_or_excluded_tag"
    if known_character_tags is not None:
        other_chars = (tags & known_character_tags) - {target_tag}
        if other_chars:
            return False, "multiple_character_tags"
    if safebooru_image_url(post) is None:
        return False, "invalid_url"
    return True, "ok"


def build_safebooru_manifest_record(
    post: dict,
    character_id: str,
    target_tag: str,
    rel_path: str,
    download_url: str,
    file_sha256: str,
    collected_at: str,
) -> dict:
    """Build an AnimeLens manifest.jsonl record for a Safebooru image."""
    post_id = int(post["id"])
    raw_parent = post.get("parent_id")
    parent_id = (
        int(raw_parent)
        if isinstance(raw_parent, int) and not isinstance(raw_parent, bool) and raw_parent > 0
        else None
    )
    md5 = str(post.get("hash") or "").lower() or None
    return {
        "path": rel_path,
        "character_id": str(character_id),
        "source_site": "safebooru",
        "post_id": post_id,
        "post_url": f"https://safebooru.org/index.php?page=post&s=view&id={post_id}",
        "original_source": str(post.get("source") or ""),
        "parent_id": parent_id,
        "tags": str(post.get("tags") or "").split(),
        "artist_tags": [],
        "character_tag": target_tag,
        "rating": "g",
        "source_md5": md5,
        "copyright_tags": [],
        "work_verification": {"status": "matched", "method": "safebooru_danbooru_tag_v1"},
        "sha256": file_sha256,
        "download_url": download_url,
        "rights_status": "source_rights_not_transferred",
        "collected_at": collected_at,
    }
