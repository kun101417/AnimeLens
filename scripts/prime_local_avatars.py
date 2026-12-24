"""Warm the existing read-only avatar endpoint from verified local portraits, without network or copies."""
from pathlib import Path
import re
import hashlib
import json
import os
from collections import Counter

def prime(data):
    cache = data / 'avatar_cache'
    cache.mkdir(exist_ok=True)
    stats = Counter()
    with (data / 'manifest.jsonl').open('rb') as manifest:
        for line in manifest:
            if b'images/bangumi_' not in line or not line.endswith(b'\n'):
                continue
            row = json.loads(line)
            if row.get('source_site') != 'bangumi' or row.get('work_verification',{}).get('status') != 'matched':
                continue
            cid, bid = str(row['character_id']), str(row['post_id'])
            if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', cid) or not bid.isdecimal():
                continue
            src = data / 'images' / f'bangumi_{bid}.jpg'
            dst = cache / f'{cid}.bin'
            if dst.exists():
                stats['cached'] += 1
                continue
            if src.is_symlink() or row.get('path') != src.relative_to(data).as_posix() or not src.is_file():
                continue
            try:
                buf = src.read_bytes()
                if len(buf) <= 200 or hashlib.sha256(buf).hexdigest() != row.get('sha256'):
                    stats['invalid'] += 1
                    continue
                # The cache writer replaces by rename. Never overwrite an existing cache.
                os.link(src, dst)
                stats['local'] += 1
            except OSError:
                stats['skipped'] += 1
    return dict(stats)

if __name__ == '__main__':
    print(prime(Path(__file__).resolve().parents[1] / 'data'))
