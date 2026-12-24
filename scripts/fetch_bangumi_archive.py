"""Fetch Bangumi's official bulk export, using its published SHA256 receipt."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import httpx
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA,USER_AGENT

if __name__=='__main__':
    with httpx.Client(timeout=120,follow_redirects=True,headers={'User-Agent':USER_AGENT}) as client:
        info=client.get('https://raw.githubusercontent.com/bangumi/Archive/master/aux/latest.json').raise_for_status().json()
        folder=DATA/'bangumi_archive';folder.mkdir(exist_ok=True)
        target=folder/info['name']
        expected=info['digest'].removeprefix('sha256:')
        if not target.exists() or hashlib.file_digest(target.open('rb'),'sha256').hexdigest()!=expected:
            tmp=target.with_suffix('.part');total=0;h=hashlib.sha256()
            with client.stream('GET',info['browser_download_url']) as response:
                response.raise_for_status()
                with tmp.open('wb') as out:
                    for chunk in response.iter_bytes(1024*1024):
                        h.update(chunk);out.write(chunk);total+=len(chunk)
                        if total%(25*1024*1024)==0:print(f'Bangumi archive: {total//1048576} MiB',flush=True)
            if h.hexdigest()!=expected:raise ValueError('Archive checksum mismatch')
            tmp.replace(target)
        (folder/'receipt.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        with zipfile.ZipFile(target) as z:
            print([(m.filename,m.file_size) for m in z.infolist()],flush=True)
