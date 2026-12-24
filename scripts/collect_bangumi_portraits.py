"""Resumable official Bangumi character portrait collector for long-tail catalog coverage.

Downloads 1:1 bangumi_id-verified character portraits from official Bangumi endpoints
(lain.bgm.tv / api.bgm.tv) for catalog characters with no collected images, skipping
placeholders and tiny images without weakening TLS or following untrusted redirects.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urljoin
import httpx
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import DATA, USER_AGENT
from backend.collection_policy import raw_image_limit
from backend.db import initialize, all_rows, event
from backend.jobs import check_pause, collection_lock
from backend.curriculum import scoped_character_order
from backend.source_failures import call_with_retry, retryable_source_error
from backend.bangumi_portraits import (
    canonical_bangumi_portrait_url,
    is_allowed_bangumi_url,
    is_valid_bangumi_portrait_url,
    min_portrait_side,
)
from scripts.collect import atomic_json, read_manifest


def resolve_and_download_portrait(http, start_url, target, *, max_redirects=4, before_retry=None):
    """Follow only allowed Bangumi HTTPS redirects, reject placeholders, save RGB JPEG."""
    if not is_allowed_bangumi_url(start_url):
        raise ValueError("Disallowed Bangumi URL")

    def fetch():
        url = start_url
        for _ in range(max_redirects + 1):
            if not is_allowed_bangumi_url(url):
                raise ValueError("Disallowed Bangumi redirect host")
            if url.startswith("https://lain.bgm.tv/") and not is_valid_bangumi_portrait_url(url):
                return ("no_portrait", url, None)
            with http.stream("GET", url, follow_redirects=False) as res:
                if res.is_redirect:
                    loc = res.headers.get("location", "")
                    if not loc:
                        return ("no_portrait", url, None)
                    url = urljoin(url, loc)
                    continue
                if res.status_code == 404:
                    return ("no_portrait", url, None)
                res.raise_for_status()
                if not is_valid_bangumi_portrait_url(url):
                    return ("no_portrait", url, None)
                content = bytearray()
                for chunk in res.iter_bytes(65536):
                    content.extend(chunk)
                    if len(content) > 20 * 1024 * 1024:
                        raise ValueError("Image exceeds 20 MiB")
                return ("ok", url, bytes(content))
        raise ValueError("Too many Bangumi redirects")

    status, final_url, raw = call_with_retry(fetch, attempts=4, base_delay=0.75, before_retry=before_retry)
    if status != "ok" or not raw:
        return status, final_url

    im = Image.open(io.BytesIO(raw))
    min_side = min_portrait_side("bangumi")
    if im.width < min_side or im.height < min_side:
        return "too_small", final_url
    if im.width * im.height > 24_000_000:
        raise ValueError("Image exceeds 24 megapixels")
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    im.save(target, format="JPEG", quality=93)
    return "downloaded", final_url


def make_http_client():
    return httpx.Client(
        timeout=httpx.Timeout(25.0, connect=10.0, read=20.0, write=10.0, pool=15.0),
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=15.0),
        follow_redirects=False,
        headers={"User-Agent": USER_AGENT},
    )


def collect_portraits(args):
    initialize()
    manifest_path = DATA / "manifest.jsonl"
    rows = read_manifest(manifest_path)
    policy_path=DATA/"collection_policy.json"
    raw_cap=raw_image_limit(json.loads(policy_path.read_text(encoding="utf-8")) if policy_path.exists() else None)
    existing_keys = {(r["source_site"], r["post_id"]) for r in rows}
    per_char = Counter(r["character_id"] for r in rows)

    checked_path = DATA / "bangumi_portrait_checked.json"
    checked = json.loads(checked_path.read_text(encoding="utf-8")) if checked_path.exists() else {}

    indexed_train = None
    if getattr(args, "missing_indexed", False):
        splits_path = DATA / "splits.jsonl"
        indexed_train = set()
        if splits_path.exists():
            for line in splits_path.open(encoding="utf-8"):
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("split") == "train":
                    indexed_train.add(str(rec["character_id"]))

    characters = scoped_character_order(all_rows("characters"))
    skip_statuses = {"no_portrait", "invalid_image"}
    if not getattr(args, "retry_too_small", False):
        skip_statuses.add("too_small")
    todo = []
    for row in characters:
        cid = str(row["id"])
        bid = row.get("bangumi_id")
        if not isinstance(bid, int) or isinstance(bid, bool) or bid <= 0:
            continue
        if indexed_train is not None:
            if cid in indexed_train:
                continue
        elif per_char[cid] >= args.min_images:
            continue
        if ("bangumi", bid) in existing_keys:
            continue
        if not args.retry_skipped and checked.get(str(bid)) in skip_statuses:
            continue
        todo.append(row)
    if args.max_characters:
        todo = todo[: args.max_characters]

    image_dir = DATA / "images"
    image_dir.mkdir(exist_ok=True)

    counts = Counter()
    consecutive_transport_errors = 0
    api_lock = threading.Lock()
    last_api = [0.0]

    def process_chunk(chunk):
        out = []
        with make_http_client() as http:
            for row in chunk:
                check_pause()
                bid = int(row["bangumi_id"])
                url = canonical_bangumi_portrait_url(row.get("image"), bid)
                if url.startswith("https://api.bgm.tv/"):
                    with api_lock:
                        wait = last_api[0] + args.api_interval - time.monotonic()
                        if wait > 0:
                            time.sleep(wait)
                        last_api[0] = time.monotonic()
                target = image_dir / f"bangumi_{bid}.jpg"
                try:
                    outcome, final_url = resolve_and_download_portrait(http, url, target, before_retry=check_pause)
                    out.append((row, target, outcome, final_url, None))
                except Exception as err:
                    out.append((row, target, "error", url, err))
        return out

    total_todo = len(todo)
    print(json.dumps({"stage": "bangumi_portraits_start", "todo": total_todo, "existing_manifest": len(rows)}, ensure_ascii=False), flush=True)

    for start in range(0, total_todo, args.batch_size):
        check_pause()
        remaining=args.batch_size if raw_cap is None else min(args.batch_size, raw_cap-len(rows)-counts["downloaded"])
        if remaining<=0:break
        batch = todo[start : start + remaining]
        worker_count = max(1, min(args.workers, len(batch)))
        chunks = [batch[i::worker_count] for i in range(worker_count)]
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            chunk_results = list(pool.map(process_chunk, chunks))
        results = [item for part in chunk_results for item in part]

        new_lines = []
        for row, target, outcome, final_url, err in results:
            cid = str(row["id"])
            bid = int(row["bangumi_id"])
            if err is not None:
                if isinstance(err, (InterruptedError, KeyboardInterrupt)):
                    raise err
                if retryable_source_error(err):
                    counts["transport_error"] += 1
                    consecutive_transport_errors += 1
                    event("bangumi_portrait_error", f"{bid}: {type(err).__name__}: {err}")
                    if consecutive_transport_errors >= args.max_transport_errors:
                        atomic_json(checked_path, checked)
                        raise err
                    continue
                checked[str(bid)] = "invalid_image"
                counts["invalid_image"] += 1
                consecutive_transport_errors = 0
                continue

            consecutive_transport_errors = 0
            if outcome == "downloaded":
                with target.open("rb") as stream:
                    file_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
                record = {
                    "path": str(target.relative_to(DATA)).replace("\\", "/"),
                    "character_id": cid,
                    "source_site": "bangumi",
                    "post_id": bid,
                    "post_url": f"https://bgm.tv/character/{bid}",
                    "original_source": final_url,
                    "parent_id": None,
                    "tags": [],
                    "artist_tags": [],
                    "character_tag": None,
                    "rating": "g",
                    "source_md5": None,
                    "copyright_tags": [],
                    "work_verification": {"status": "matched", "method": "bangumi_character_id_v1"},
                    "sha256": file_sha256,
                    "download_url": final_url,
                    "rights_status": "source_rights_not_transferred",
                    "collected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                new_lines.append(json.dumps(record, ensure_ascii=False) + "\n")
                existing_keys.add(("bangumi", bid))
                per_char[cid] += 1
                checked[str(bid)] = "downloaded"
                counts["downloaded"] += 1
            else:
                checked[str(bid)] = outcome
                counts[outcome] += 1

        if new_lines:
            with manifest_path.open("a", encoding="utf-8") as out:
                out.writelines(new_lines)
        atomic_json(checked_path, checked)
        status = {
            "stage": "bangumi_portraits",
            "processed": min(start + len(batch), total_todo),
            "todo": total_todo,
            "downloaded": counts["downloaded"],
            "no_portrait": counts["no_portrait"],
            "too_small": counts["too_small"],
            "invalid_image": counts["invalid_image"],
            "transport_error": counts["transport_error"],
            "characters_with_images": sum(1 for v in per_char.values() if v > 0),
            "manifest_images": len(rows) + counts["downloaded"],
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        atomic_json(DATA / "bangumi_portrait_status.json", status)
        print(json.dumps(status, ensure_ascii=False), flush=True)

    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-images", type=int, default=1)
    p.add_argument("--max-characters", type=int, default=0)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--api-interval", type=float, default=0.15)
    p.add_argument("--max-transport-errors", type=int, default=40)
    p.add_argument("--retry-skipped", action="store_true")
    p.add_argument("--retry-too-small", action="store_true")
    p.add_argument("--missing-indexed", action="store_true")
    args = p.parse_args()
    with collection_lock():
        collect_portraits(args)


if __name__ == "__main__":
    main()
