"""Download version-pinned ONNX weights and verify upstream SHA256 digests."""
from pathlib import Path
import hashlib
import json
import sys
import time
import httpx
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import MODELS

FILES = [
    ('deepghs/ccip_onnx', 'ccip-caformer-24-randaug-pruned/model_feat.onnx', 'ccip.onnx', '4ea118d16496274f4f6e08d3afc768cc592389e8f7f32f8732ce2215c228ac5f'),
    ('deepghs/ccip_onnx', 'ccip-caformer-24-randaug-pruned/model_metrics.onnx', 'metric.onnx', '7e4646fdfbe369ad485b227ec47ac4092c98b8deef3af44e19fdbd8ba7bc25c1'),
    ('deepghs/anime_person_detection', 'person_detect_v1.1_n/model.onnx', 'detector.onnx', '6fcdfc6af18b3a26aca62aad0e00faffbeea23413abf868808d2d98d399999c9'),
]

def main():
    MODELS.mkdir(exist_ok=True)
    receipts = []
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for repo, remote, local, digest in FILES:
            target = MODELS / local
            if target.exists() and hashlib.file_digest(target.open('rb'), 'sha256').hexdigest() == digest:
                print(f'{local}: verified', flush=True)
                continue
            revision = client.get(f'https://huggingface.co/api/models/{repo}').raise_for_status().json()['sha']
            url = f'https://huggingface.co/{repo}/resolve/{revision}/{remote}'
            part = target.with_suffix('.part')
            for attempt in range(3):
                try:
                    with client.stream('GET', url) as res:
                        res.raise_for_status()
                        total = 0
                        h = hashlib.sha256()
                        with part.open('wb') as out:
                            for chunk in res.iter_bytes(1024 * 1024):
                                out.write(chunk)
                                h.update(chunk)
                                total += len(chunk)
                                if total % (10 * 1024 * 1024) == 0:
                                    print(f'{local}: {total // 1048576} MiB', flush=True)
                    if h.hexdigest() != digest:
                        raise ValueError(f'Upstream hash mismatch for {local}; do not use unverified weights')
                    part.replace(target)
                    receipts.append({'repo': repo, 'revision': revision, 'file': remote, 'sha256': digest})
                    print(f'{local}: ready', flush=True)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
    if receipts:
        (MODELS / 'provenance.json').write_text(json.dumps(receipts, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
