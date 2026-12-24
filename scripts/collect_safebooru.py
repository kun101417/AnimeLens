"""Resumable Safebooru SFW single-character multi-image collector for low-support roles.

Supplements mapped catalog characters that have few or zero Danbooru rating:g images
using Safebooru's SFW catalog, with strict HTTPS allowlist, MD5 deduplication against
existing manifest rows, single-character tag filtering, and per-worker HTTP pooling.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import sqlite3
import sys
import threading
import time
from pathlib import Path
import httpx
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import DATA, USER_AGENT
from backend.collection_policy import raw_image_limit
from backend.db import initialize, all_rows, event
from backend.jobs import check_pause, collection_lock
from backend.curriculum import scoped_character_order
from backend.source_failures import call_with_retry, retryable_source_error
from backend.safebooru_source import (
    build_safebooru_manifest_record,
    is_allowed_safebooru_url,
    is_eligible_safebooru_post,
    safebooru_image_url,
)
from scripts.collect import atomic_json, read_manifest


def make_http_client():
    return httpx.Client(
        timeout=httpx.Timeout(25.0, connect=10.0, read=20.0, write=10.0, pool=15.0),
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=15.0),
        follow_redirects=False,
        headers={"User-Agent": USER_AGENT},
    )


def load_known_character_tags():
    db_path = DATA / "danbooru_names.sqlite3"
    if not db_path.exists():
        return frozenset()
    with sqlite3.connect(db_path) as db:
        return frozenset(row[0] for row in db.execute("SELECT title FROM wikis"))


def fetch_safebooru_posts(http, tag, limit=40, before_retry=None, page=0):
    def do_get():
        res = http.get(
            "https://safebooru.org/index.php",
            params={"page": "dapi", "s": "post", "q": "index", "json": "1", "tags": f"{tag} solo", "limit": str(limit), "pid": str(page)},
        )
        res.raise_for_status()
        text = res.text.strip()
        if not text:
            return []
        data = res.json()
        return data if isinstance(data, list) else []

    return call_with_retry(do_get, attempts=4, base_delay=0.75, before_retry=before_retry)


def download_safebooru_image(http, url, target, before_retry=None):
    if not is_allowed_safebooru_url(url):
        raise ValueError("Disallowed Safebooru URL")

    def do_fetch():
        content = bytearray()
        with http.stream("GET", url, follow_redirects=False) as res:
            if res.is_redirect:
                raise ValueError("Unexpected Safebooru redirect")
            res.raise_for_status()
            for chunk in res.iter_bytes(65536):
                content.extend(chunk)
                if len(content) > 20 * 1024 * 1024:
                    raise ValueError("Image exceeds 20 MiB")
        return bytes(content)

    raw = call_with_retry(do_fetch, attempts=4, base_delay=0.75, before_retry=before_retry)
    im = Image.open(io.BytesIO(raw))
    if im.width < 128 or im.height < 128:
        raise ValueError("Image smaller than 128 px")
    if im.width * im.height > 24_000_000:
        raise ValueError("Image exceeds 24 megapixels")
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    im.save(target, format="JPEG", quality=93)


def collect_safebooru(args):
    initialize()
    policy_path=DATA/'collection_policy.json'
    limit=raw_image_limit(json.loads(policy_path.read_text(encoding='utf-8')) if policy_path.exists() else None)
    if limit is not None:
        args.max_images=min(args.max_images or limit,limit)
    manifest_path = DATA / "manifest.jsonl"
    rows = read_manifest(manifest_path)
    existing_keys = {(r["source_site"], r["post_id"]) for r in rows}
    existing_md5s = {str(r.get("source_md5") or "").lower() for r in rows if r.get("source_md5")}
    per_char_non_bgm = Counter(r["character_id"] for r in rows if r.get("source_site") != "bangumi")

    per_char_raw=Counter(str(r["character_id"]) for r in rows)
    raw_quotas={}
    if getattr(args,"quota_file",None):
        plan=json.loads(Path(args.quota_file).read_text(encoding="utf-8"))
        if not plan["quotas"]:
            raise ValueError("Empty collection plan")
        for item in plan["quotas"]:
            cid=str(item["character_id"])
            quota=item["raw_quota"]
            if type(quota) is not int or quota<1 or cid in raw_quotas:
                raise ValueError("Invalid character quota")
            raw_quotas[cid]=quota
    checked_path = DATA / "safebooru_checked.json"
    checked = json.loads(checked_path.read_text(encoding="utf-8")) if checked_path.exists() else {}

    known_tags = load_known_character_tags()
    characters = scoped_character_order(all_rows("characters"))
    # Avoid ambiguous Danbooru tags shared by multiple catalog IDs.
    tag_owners = Counter(r.get("danbooru_tag") for r in characters if r.get("danbooru_tag"))

    todo = []
    for row in characters:
        cid = str(row["id"])
        tag = row.get("danbooru_tag")
        if not tag or row.get("mapping_work_status") != "matched":
            continue
        if tag_owners[tag] != 1 or row.get("tag_status")=="needs_review":
            continue
        if raw_quotas:
            if cid not in raw_quotas or per_char_raw[cid]>=raw_quotas[cid]:
                continue
        else:
            if per_char_non_bgm[cid] >= args.per_character:
                continue
            if not args.retry_checked and checked.get(cid) == args.per_character:
                continue
        todo.append(row)
    if raw_quotas:
        lookup={str(r["id"]):r for r in todo}
        todo=[lookup[cid] for cid in raw_quotas if cid in lookup]
    if args.max_characters:
        todo = todo[: args.max_characters]

    image_dir = DATA / "images"
    image_dir.mkdir(exist_ok=True)
    counts = Counter()
    api_lock = threading.Lock()
    last_api = [0.0]
    total_todo = len(todo)
    print(
        json.dumps(
            {"stage": "safebooru_start", "todo_characters": total_todo, "existing_manifest": len(rows), "per_character": args.per_character},
            ensure_ascii=False,
        ),
        flush=True,
    )

    def publish_collection_progress(state):
        atomic_json(DATA / "collection_status.json", {
            "images": len(rows) + counts["downloaded"],
            "characters_with_images": sum(1 for n in per_char_raw.values() if n > 0),
            "target_images": args.max_images,
            "state": state,
            "stage": "safebooru",
            "added_this_run": counts["downloaded"],
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })

    consecutive_errors = 0
    for start in range(0, total_todo, args.batch_size):
        check_pause()
        if args.max_images and len(rows) + counts["downloaded"] >= args.max_images:
            break
        batch = todo[start : start + args.batch_size]
        with make_http_client() as api_http:
            download_jobs = []
            batch_checked = []
            for row in batch:
                check_pause()
                cid = str(row["id"])
                tag = row["danbooru_tag"]
                need = max(0, raw_quotas[cid]-per_char_raw[cid] if raw_quotas else args.per_character-per_char_non_bgm[cid])
                if args.max_images:
                    need=min(need,max(0,args.max_images-len(rows)-counts["downloaded"]-len(download_jobs)))
                if need <= 0:
                    batch_checked.append(cid)
                    continue
                picked = 0
                seen_pages=set()
                for page in range(12 if raw_quotas else 1):
                    check_pause()
                    with api_lock:
                        wait = last_api[0] + args.api_interval - time.monotonic()
                        if wait > 0:
                            time.sleep(wait)
                        last_api[0] = time.monotonic()
                    try:
                        posts = fetch_safebooru_posts(api_http, tag, limit=100, before_retry=check_pause, page=page)
                        consecutive_errors = 0
                    except Exception as err:
                        if isinstance(err, (InterruptedError, KeyboardInterrupt)):
                            raise
                        if retryable_source_error(err):
                            counts["api_error"] += 1
                            consecutive_errors += 1
                            event("safebooru_api_error", f"{cid}/{tag}: {type(err).__name__}: {err}")
                            if consecutive_errors >= args.max_transport_errors:
                                atomic_json(checked_path, checked)
                                raise
                            break
                        counts["api_error"] += 1
                        break
                    if not posts or posts[0].get("id") in seen_pages:break
                    seen_pages.add(posts[0].get("id"))
                    for post in posts:
                        if picked >= need:
                            break
                        pid = post.get("id")
                        if ("safebooru", pid) in existing_keys:
                            continue
                        ok, _ = is_eligible_safebooru_post(post, tag, known_tags, existing_md5s)
                        if not ok:
                            continue
                        url = safebooru_image_url(post)
                        target = image_dir / f"safebooru_{pid}.jpg"
                        md5 = str(post.get("hash") or "").lower()
                        if md5:
                            existing_md5s.add(md5)
                        existing_keys.add(("safebooru", pid))
                        download_jobs.append((row, post, url, target))
                        picked += 1
                    if picked >= need or len(posts)<100:
                        break
                batch_checked.append(cid)

        # Download images concurrently using per-worker clients.
        def worker_chunk(chunk):
            res = []
            with make_http_client() as http:
                for row, post, url, target in chunk:
                    check_pause()
                    try:
                        download_safebooru_image(http, url, target, before_retry=check_pause)
                        res.append((row, post, url, target, None))
                    except Exception as err:
                        res.append((row, post, url, target, err))
            return res

        new_lines = []
        if download_jobs:
            w = max(1, min(args.workers, len(download_jobs)))
            chunks = [download_jobs[i::w] for i in range(w)]
            with ThreadPoolExecutor(max_workers=w) as pool:
                parts = list(pool.map(worker_chunk, chunks))
            for part in parts:
                for row, post, url, target, err in part:
                    if err is not None:
                        if isinstance(err, (InterruptedError, KeyboardInterrupt)):
                            raise err
                        counts["download_skipped"] += 1
                        continue
                    cid = str(row["id"])
                    with target.open("rb") as stream:
                        file_sha = hashlib.file_digest(stream, "sha256").hexdigest()
                    rec = build_safebooru_manifest_record(
                        post=post,
                        character_id=cid,
                        target_tag=row["danbooru_tag"],
                        rel_path=str(target.relative_to(DATA)).replace("\\", "/"),
                        download_url=url,
                        file_sha256=file_sha,
                        collected_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    )
                    new_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
                    per_char_non_bgm[cid] += 1
                    per_char_raw[cid] += 1
                    counts["downloaded"] += 1
                    if args.max_images and len(rows) + counts["downloaded"] >= args.max_images:
                        break

        if new_lines:
            with manifest_path.open("a", encoding="utf-8") as out:
                out.writelines(new_lines)
        for cid in batch_checked:
            if not raw_quotas:checked[cid] = args.per_character
        atomic_json(checked_path, checked)
        status = {
            "stage": "safebooru",
            "processed_characters": min(start + len(batch), total_todo),
            "todo_characters": total_todo,
            "downloaded": counts["downloaded"],
            "download_skipped": counts["download_skipped"],
            "api_error": counts["api_error"],
            "multi_image_characters": sum(1 for v in per_char_non_bgm.values() if v >= 3),
            "manifest_images": len(rows) + counts["downloaded"],
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        atomic_json(DATA / "safebooru_status.json", status)
        publish_collection_progress("running")
        print(json.dumps(status, ensure_ascii=False), flush=True)

    publish_collection_progress("finished_pass")
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-character", type=int, default=20)
    p.add_argument("--max-images", type=int, default=350000)
    p.add_argument("--max-characters", type=int, default=0)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    p.add_argument("--batch-size", type=int, default=40)
    p.add_argument("--api-interval", type=float, default=0.2)
    p.add_argument("--max-transport-errors", type=int, default=30)
    p.add_argument("--retry-checked", action="store_true")
    p.add_argument("--quota-file", default="")
    args = p.parse_args()
    with collection_lock():
        collect_safebooru(args)


if __name__ == "__main__":
    main()
