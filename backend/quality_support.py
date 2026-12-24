# backend/quality_support.py
import csv
import os
import threading
from pathlib import Path

REQUIRED = ("character_id", "name", "tag", "raw_images",
            "train_groups", "val_groups", "test_groups",
            "qualified", "target_reached")

_lock = threading.Lock()
_cache = {}  # path -> (stat_sig, {cid: dict})


def _sig(p: Path):
    st = os.stat(p)
    return (st.st_mtime_ns, st.st_size)


def _parse_bool(v: str):
    if v == "True":
        return True
    if v == "False":
        return False
    raise ValueError(f"bad bool: {v!r}")


def _parse_int(v: str):
    if not v.isdigit():
        raise ValueError(f"bad int: {v!r}")
    return int(v)


def _load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != REQUIRED:
            raise ValueError("bad header")
        out = {}
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError("malformed row")
            cid = row["character_id"]
            if not cid:
                raise ValueError("empty cid")
            if cid in out:
                raise ValueError("duplicate cid")
            out[cid] = {
                "character_id": cid,
                "name": row["name"],
                "tag": row["tag"],
                "raw_images": _parse_int(row["raw_images"]),
                "train_groups": _parse_int(row["train_groups"]),
                "val_groups": _parse_int(row["val_groups"]),
                "test_groups": _parse_int(row["test_groups"]),
                "qualified": _parse_bool(row["qualified"]),
                "target_reached": _parse_bool(row["target_reached"]),
            }
    return out


def read_character_support(path: Path, cid: str) -> dict | None:
    try:
        path = Path(path)
        with _lock:
            for attempt in range(2):
                try:
                    sig_before = _sig(path)
                except OSError:
                    _cache.pop(path, None)
                    return None
                cached = _cache.get(path)
                if cached is None or cached[0] != sig_before:
                    try:
                        data = _load(path)
                        sig_after = _sig(path)
                    except (OSError, ValueError, KeyError, csv.Error, UnicodeDecodeError):
                        _cache.pop(path, None)
                        return None
                    if sig_after != sig_before:
                        _cache.pop(path, None)  # 旧缓存不可冒充
                        if attempt == 0:
                            continue
                        return None
                    _cache[path] = (sig_after, data)
                    cached = _cache[path]
                rec = cached[1].get(cid)
                return dict(rec) if rec else None
    except Exception:
        return None
    return None
