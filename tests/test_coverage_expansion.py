import io
import json
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from backend.bangumi_portraits import (
    canonical_bangumi_portrait_url,
    is_allowed_bangumi_url,
    is_valid_bangumi_portrait_url,
)
from backend.sources import normalize
from backend.tag_disambiguation import select_danbooru_wiki
from scripts import collect_bangumi_portraits as portraits


def test_bangumi_portrait_url_normalization_and_placeholder_rejection():
    assert canonical_bangumi_portrait_url(
        "https://lain.bgm.tv/r/400/pic/crt/l/a5/77/38_test.jpg?r=123", 38
    ) == "https://lain.bgm.tv/pic/crt/l/a5/77/38_test.jpg"
    assert canonical_bangumi_portrait_url(
        "https://lain.bgm.tv/pic/crt/m/b9/3b/50_crt.jpg", 50
    ) == "https://lain.bgm.tv/pic/crt/l/b9/3b/50_crt.jpg"
    assert canonical_bangumi_portrait_url(
        "https://lain.bgm.tv/img/no_icon_subject.png", 156457
    ) == "https://api.bgm.tv/v0/characters/156457/image?type=large"
    assert canonical_bangumi_portrait_url(None, 99) == "https://api.bgm.tv/v0/characters/99/image?type=large"

    assert is_allowed_bangumi_url("https://api.bgm.tv/v0/characters/1/image?type=large")
    assert is_allowed_bangumi_url("https://lain.bgm.tv/pic/crt/l/1.jpg")
    assert not is_allowed_bangumi_url("http://lain.bgm.tv/pic/crt/l/1.jpg")
    assert not is_allowed_bangumi_url("https://evil.example/pic/crt/l/1.jpg")
    assert not is_allowed_bangumi_url("https://user:pass@lain.bgm.tv/pic/crt/l/1.jpg")
    assert not is_valid_bangumi_portrait_url("https://lain.bgm.tv/img/no_icon_subject.png")
    assert not is_valid_bangumi_portrait_url("https://api.bgm.tv/v0/characters/1/image?type=large")

    for bad_id in (0, -5, True, "12"):
        with pytest.raises(ValueError):
            canonical_bangumi_portrait_url(None, bad_id)


def test_tag_disambiguation_handles_variant_base_and_work_qualifier_without_false_early_return():
    index = {
        normalize("朝比奈みくる"): [
            {"id": 1, "title": "asahina_mikuru", "other_names": ["朝比奈みくる"], "body": ""},
            {"id": 2, "title": "asahina_mikuru_(adult)", "other_names": ["朝比奈みくる"], "body": ""},
        ],
        normalize("フランケン=シュタイン"): [
            {"id": 10, "title": "franken_stein_(soul_eater)", "other_names": [], "body": ""},
            {"id": 11, "title": "frankenstein_(masterwork_apocalypse)", "other_names": [], "body": ""},
        ],
        normalize("弗兰肯斯坦"): [
            {"id": 11, "title": "frankenstein_(masterwork_apocalypse)", "other_names": [], "body": ""},
        ],
        normalize("エリザベス"): [
            {"id": 20, "title": "elizabeth_(azur_lane)", "other_names": [], "body": ""},
            {"id": 21, "title": "elizabeth_(persona)", "other_names": [], "body": ""},
        ],
    }

    wiki, strategy = select_danbooru_wiki(["朝比奈みくる"], {"涼宮ハルヒの憂鬱"}, lambda k: index.get(k, []), normalize)
    assert wiki["title"] == "asahina_mikuru" and strategy == "variant_base_tag"

    # Must NOT return wrong frankenstein_(masterwork_apocalypse) when primary name was ambiguous
    wiki, strategy = select_danbooru_wiki(
        ["フランケン=シュタイン", "弗兰肯斯坦"], {"Soul Eater", "噬魂师"}, lambda k: index.get(k, []), normalize
    )
    assert wiki["title"] == "franken_stein_(soul_eater)" and strategy == "work_qualifier_disambiguated"

    # Unresolved ambiguity returns None
    wiki, strategy = select_danbooru_wiki(["エリザベス"], {"银魂"}, lambda k: index.get(k, []), normalize)
    assert wiki is None and strategy is None


def test_resolve_and_download_portrait_skips_placeholder_and_rejects_untrusted_redirect(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (200, 300), (40, 80, 120)).save(buf, format="JPEG")
    jpg = buf.getvalue()

    class FakeRes:
        def __init__(self, status=200, location="", body=b""):
            self.status_code = status
            self.headers = {"location": location} if location else {}
            self.is_redirect = status in {301, 302, 303, 307, 308}
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            if self.status_code >= 400:
                req = httpx.Request("GET", "https://api.bgm.tv/test")
                raise httpx.HTTPStatusError("err", request=req, response=httpx.Response(self.status_code, request=req))

        def iter_bytes(self, size):
            yield self._body

    class FakeHttp:
        def __init__(self, responses):
            self._responses = responses

        def stream(self, method, url, follow_redirects=False):
            return self._responses[url]

    # 1. Valid redirect to lain.bgm.tv portrait saves RGB JPEG
    http_ok = FakeHttp({
        "https://api.bgm.tv/v0/characters/50/image?type=large": FakeRes(302, "https://lain.bgm.tv/pic/crt/l/50.jpg"),
        "https://lain.bgm.tv/pic/crt/l/50.jpg": FakeRes(200, body=jpg),
    })
    out = tmp_path / "bangumi_50.jpg"
    outcome, final_url = portraits.resolve_and_download_portrait(
        http_ok, "https://api.bgm.tv/v0/characters/50/image?type=large", out
    )
    assert outcome == "downloaded" and final_url == "https://lain.bgm.tv/pic/crt/l/50.jpg" and out.exists()

    # 2. Redirect to Bangumi placeholder returns no_portrait without writing
    http_placeholder = FakeHttp({
        "https://api.bgm.tv/v0/characters/99/image?type=large": FakeRes(302, "https://lain.bgm.tv/img/no_icon_subject.png"),
    })
    out2 = tmp_path / "bangumi_99.jpg"
    outcome2, _ = portraits.resolve_and_download_portrait(
        http_placeholder, "https://api.bgm.tv/v0/characters/99/image?type=large", out2
    )
    assert outcome2 == "no_portrait" and not out2.exists()

    # 3. Redirect to untrusted host raises ValueError
    http_evil = FakeHttp({
        "https://api.bgm.tv/v0/characters/77/image?type=large": FakeRes(302, "https://127.0.0.1/secret.jpg"),
    })
    with pytest.raises(ValueError):
        portraits.resolve_and_download_portrait(
            http_evil, "https://api.bgm.tv/v0/characters/77/image?type=large", tmp_path / "evil.jpg"
        )


def test_bangumi_portrait_recovery_crop_min_side_and_cross_site_group_isolation(tmp_path):
    from backend.bangumi_portraits import (
        min_portrait_side,
        select_portrait_crop,
        source_group_keys,
    )
    from scripts.prepare_dataset import prepare, source_key

    assert min_portrait_side("bangumi") == 64
    assert min_portrait_side("danbooru") == 128
    assert min_portrait_side(None) == 128

    regions = [
        {"box": [0, 0, 50, 100], "detection_score": 0.9},
        {"box": [100, 0, 260, 200], "detection_score": 0.8},
    ]
    assert select_portrait_crop(regions, "bangumi") == [100, 0, 260, 200]
    with pytest.raises(ValueError, match="Multiple detected persons"):
        select_portrait_crop(regions, "danbooru")

    # Cross-site post_id collision must NOT link a bangumi portrait to a danbooru post.
    bgm_keys = source_group_keys({"source_site": "bangumi", "post_id": 12345, "original_source": "https://lain.bgm.tv/pic/crt/l/12345.jpg"}, source_key)
    dan_keys = source_group_keys({"source_site": "danbooru", "post_id": 12345, "original_source": "https://pixiv.net/artworks/999"}, source_key)
    assert not (set(bgm_keys) & set(dan_keys))

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    p_bgm = img_dir / "bangumi_12345.jpg"
    p_dan = img_dir / "danbooru_12345.jpg"
    p_small_dan = img_dir / "danbooru_small.jpg"
    # Distinct pixel patterns so dHash does not collide
    im_bgm = Image.new("RGB", (96, 96), (20, 40, 200))
    for x in range(48):
        for y in range(96):
            im_bgm.putpixel((x, y), (240, 200, 10))
    im_bgm.save(p_bgm, format="JPEG")
    im_dan = Image.new("RGB", (200, 200), (200, 20, 40))
    for x in range(200):
        for y in range(100):
            im_dan.putpixel((x, y), (10, 240, 200))
    im_dan.save(p_dan, format="JPEG")
    im_bgm.save(p_small_dan, format="JPEG")

    rows = [
        {"path": "images/bangumi_12345.jpg", "character_id": "101", "source_site": "bangumi", "post_id": 12345, "original_source": "https://lain.bgm.tv/pic/crt/l/12345.jpg"},
        {"path": "images/danbooru_12345.jpg", "character_id": "202", "source_site": "danbooru", "post_id": 12345, "original_source": "https://pixiv.net/artworks/999", "work_verification": {"status": "matched"}},
        {"path": "images/danbooru_small.jpg", "character_id": "303", "source_site": "danbooru", "post_id": 99999, "original_source": "https://pixiv.net/artworks/888", "work_verification": {"status": "matched"}},
    ]
    accepted, rejected, _ = prepare(rows, tmp_path, detect_people=False)
    accepted_ids = {r["character_id"] for r in accepted}
    assert accepted_ids == {"101", "202"}
    assert any(r["path"] == "images/danbooru_small.jpg" and "128" in r["reason"] for r in rejected)

