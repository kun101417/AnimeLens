from backend.safebooru_source import (
    build_safebooru_manifest_record,
    is_allowed_safebooru_url,
    is_eligible_safebooru_post,
    safebooru_image_url,
)


def test_safebooru_url_and_post_filtering():
    assert is_allowed_safebooru_url("https://safebooru.org/images/1/abc.jpg")
    assert not is_allowed_safebooru_url("http://safebooru.org/images/1/abc.jpg")
    assert not is_allowed_safebooru_url("https://evil.example/images/1/abc.jpg")
    assert not is_allowed_safebooru_url("https://user:pass@safebooru.org/images/1/abc.jpg")
    assert not is_allowed_safebooru_url("https://safebooru.org:8443/images/1/abc.jpg")

    good_post = {
        "id": 1998243,
        "rating": "safe",
        "status": "active",
        "hash": "abc123",
        "width": 600,
        "height": 849,
        "tags": "1girl izumi_curtis solo fullmetal_alchemist",
        "sample_url": "https://safebooru.org/images/1916/sample.jpg",
        "file_url": "https://safebooru.org/images/1916/full.png",
        "source": "https://pixiv.net/artworks/123",
        "parent_id": 0,
    }
    known = frozenset({"izumi_curtis", "edward_elric"})

    assert safebooru_image_url(good_post) == "https://safebooru.org/images/1916/sample.jpg"
    assert is_eligible_safebooru_post(good_post, "izumi_curtis", known, {"other"}) == (True, "ok")

    # Reject duplicate MD5
    assert is_eligible_safebooru_post(good_post, "izumi_curtis", known, {"abc123"}) == (False, "duplicate_md5")

    # Reject non-safe rating
    assert is_eligible_safebooru_post(dict(good_post, rating="questionable"), "izumi_curtis", known)[0] is False

    # Reject multiple character tags
    multi_char = dict(good_post, tags="1girl izumi_curtis edward_elric solo")
    assert is_eligible_safebooru_post(multi_char, "izumi_curtis", known) == (False, "multiple_character_tags")

    # Reject non-solo / comic tags
    comic_post = dict(good_post, tags="1girl izumi_curtis solo 4koma")
    assert is_eligible_safebooru_post(comic_post, "izumi_curtis", known) == (False, "non_solo_or_excluded_tag")

    rec = build_safebooru_manifest_record(
        good_post, "42", "izumi_curtis", "images/safebooru_1998243.jpg", safebooru_image_url(good_post), "deadbeef", "2026-12-08T00:00:00Z"
    )
    assert rec["source_site"] == "safebooru"
    assert rec["character_id"] == "42"
    assert rec["parent_id"] is None
    assert rec["source_md5"] == "abc123"
    assert rec["rating"] == "g"
