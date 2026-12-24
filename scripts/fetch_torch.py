"""Resumable ranged download from the official PyTorch CDN; verify its index SHA256."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import hashlib
import sys
import time
import httpx
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.jobs import check_pause

URL='https://download-r2.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp313-cp313-win_amd64.whl'
SIZE=3273029450
SHA256='500ad5b670483f62d4052e41948a3fb19e8c8de65b99f8d418d879cbb15a82d6'
CHUNK=16*1024*1024

if __name__=='__main__':
    folder=DATA/'dependencies';parts=folder/'torch_parts';parts.mkdir(parents=True,exist_ok=True)
    target=folder/'torch-2.7.1+cu128-cp313-cp313-win_amd64.whl'
    if target.exists() and hashlib.file_digest(target.open('rb'),'sha256').hexdigest()==SHA256:
        print('PyTorch wheel already verified');raise SystemExit(0)
    def fetch(i):
        start=i*CHUNK;end=min(SIZE,start+CHUNK)-1;path=parts/f'{i:04d}.bin'
        if path.exists() and path.stat().st_size==end-start+1:return i
        for attempt in range(5):
            check_pause()
            try:
                with httpx.Client(timeout=120,follow_redirects=True,transport=httpx.HTTPTransport(retries=2)) as client:
                    with client.stream('GET',URL,headers={'Range':f'bytes={start}-{end}'}) as r:
                        r.raise_for_status()
                        if r.status_code!=206 or r.headers.get('content-range')!=f'bytes {start}-{end}/{SIZE}':
                            raise ValueError('Unexpected range response')
                        with path.with_suffix('.part').open('wb') as out:
                            for chunk in r.iter_bytes(128*1024):check_pause();out.write(chunk)
                if path.with_suffix('.part').stat().st_size!=end-start+1:raise ValueError('Truncated chunk')
                path.with_suffix('.part').replace(path);return i
            except InterruptedError:raise
            except Exception:
                if attempt==4:raise
                time.sleep(2**attempt)
    count=(SIZE+CHUNK-1)//CHUNK;done=0
    with ThreadPoolExecutor(max_workers=24) as pool:
        for future in as_completed([pool.submit(fetch,i) for i in range(count)]):
            future.result();done+=1
            print(f'PyTorch chunks: {done}/{count}',flush=True)
    h=hashlib.sha256();tmp=target.with_suffix('.part')
    with tmp.open('wb') as out:
        for i in range(count):
            with (parts/f'{i:04d}.bin').open('rb') as source:
                while chunk:=source.read(1024*1024):h.update(chunk);out.write(chunk)
    if h.hexdigest()!=SHA256:raise ValueError('PyTorch wheel SHA256 mismatch')
    tmp.replace(target);print(str(target),flush=True)
