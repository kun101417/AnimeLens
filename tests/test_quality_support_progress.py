from argparse import Namespace
import csv
import json
from pathlib import Path

from backend.quality_support import REQUIRED, read_character_support
from scripts import collect_safebooru as safe


def write_support(path, train):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(REQUIRED)
        writer.writerow(["1", "name", "tag", 100, train, 2, 3, train >= 50, train >= 100])


def test_cached_support_replace_and_invalid(tmp_path):
    path = tmp_path / "support.csv"
    assert read_character_support(path, "1") is None
    write_support(path, 48)
    first = read_character_support(path, "1")
    assert first["train_groups"] == 48 and first["qualified"] is False
    first["train_groups"] = 500
    assert read_character_support(path, "1")["train_groups"] == 48
    replacement = tmp_path / "new.csv"
    write_support(replacement, 100)
    replacement.replace(path)
    assert read_character_support(path, "1")["target_reached"] is True
    path.write_text("bad header\n", encoding="utf8")
    assert read_character_support(path, "1") is None
    path.unlink()
    assert read_character_support(path, "1") is None


def test_safebooru_empty_pass_publishes_absolute_manifest_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(safe, "DATA", tmp_path)
    monkeypatch.setattr(safe, "initialize", lambda: None)
    monkeypatch.setattr(safe, "all_rows", lambda _: [])
    monkeypatch.setattr(safe, "scoped_character_order", lambda rows: rows)
    existing = [{"source_site":"danbooru","post_id":1,"character_id":"1"},
                {"source_site":"bangumi","post_id":2,"character_id":"1"}]
    monkeypatch.setattr(safe, "read_manifest", lambda path: existing)
    (tmp_path / "collection_status.json").write_text(json.dumps({"images":999,"state":"running"}))
    args = Namespace(max_images=500000, quota_file="", per_character=50,
                     max_characters=0, retry_checked=True, batch_size=30)
    counts=safe.collect_safebooru(args)
    status=json.loads((tmp_path/"collection_status.json").read_text())
    assert counts["downloaded"]==0
    assert (status["images"],status["characters_with_images"],status["state"])==(2,1,"finished_pass")
