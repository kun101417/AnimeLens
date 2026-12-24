"""Import labelled local/Kaggle files from a CSV. Downloaded files must already be local."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image,ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.db import all_rows
from backend.jobs import collection_lock,check_pause
from backend.collection_policy import raw_image_limit
from scripts.collect import read_manifest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--csv',type=Path,required=True);a=p.parse_args()
    known={r['id'] for r in all_rows('characters')};folder=DATA/'images';folder.mkdir(exist_ok=True)
    with collection_lock():
        manifest=DATA/'manifest.jsonl';records=read_manifest(manifest)
        existing={r['post_id'] for r in records if r['source_site']=='local'}
        raw_total=len(records);del records
        policy=DATA/'collection_policy.json'
        limit=raw_image_limit(json.loads(policy.read_text(encoding='utf-8')) if policy.exists() else None)
        count=0
        with a.csv.open(encoding='utf-8-sig',newline='') as source:
            for row in csv.DictReader(source):
                check_pause()
                if limit is not None and raw_total+count>=limit:break
                cid=row['character_id'].strip()
                if cid not in known:raise ValueError(f'Unknown character_id {cid}')
                if row.get('rating','g')!='g':continue
                path=Path(row['source_image_path']).expanduser()
                if not path.is_absolute():path=a.csv.parent/path
                identity=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
                if identity in existing:continue
                dest=folder/f'local_{identity[:24]}.jpg'
                with Image.open(path) as im:
                    if im.width*im.height>24_000_000:raise ValueError('Pixel limit exceeded')
                    image=ImageOps.exif_transpose(im).convert('RGB');image.thumbnail((1280,1280),Image.Resampling.LANCZOS)
                    image.save(dest,format='JPEG',quality=93)
                record={'path':str(dest.relative_to(DATA)).replace('\\','/'),'character_id':cid,
                    'source_site':'local','post_id':identity,'original_source':row.get('source_url',''),
                    'post_url':row.get('source_url',''),'rating':'g','tags':[],
                    'source_license':row.get('source_license','unspecified'),
                    'sha256':hashlib.file_digest(dest.open('rb'),'sha256').hexdigest()}
                with manifest.open('a',encoding='utf-8') as out:out.write(json.dumps(record,ensure_ascii=False)+'\n')
                existing.add(identity);count+=1
        print(f'{count} labelled local images imported')
