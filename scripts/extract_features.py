"""Cache frozen deep features to memory-mapped files; do not load 200k images into RAM."""
import argparse
import hashlib
import json
import sys
import sqlite3
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA,CCIP_MODEL
from backend.vision import extract,single_crop
from backend.jobs import check_pause,locked_stage
from backend.artifacts import new_snapshot,publish_snapshot,write_json

@locked_stage
def main(batch_size):
    manifest=(DATA/'splits.jsonl').read_bytes()
    rows=[json.loads(l) for l in manifest.decode('utf-8').splitlines() if l.strip()]
    stats_path=DATA/'dataset_stats.json'
    source_images=json.loads(stats_path.read_text(encoding='utf-8'))['input_images'] if stats_path.exists() else len(rows)
    if not rows:raise ValueError('No accepted images')
    folder=new_snapshot('features')
    vectors=np.lib.format.open_memmap(folder/'vectors.npy',mode='w+',dtype='float32',shape=(len(rows),768))
    accepted=[]; rejected=[]; batch=[]; batch_rows=[];cache_hits=0;computed_rows=0
    cache=sqlite3.connect(DATA/'features/cache.sqlite3')
    cache.execute('CREATE TABLE IF NOT EXISTS features(key TEXT PRIMARY KEY,vector BLOB NOT NULL)')
    def cache_key(row):
        return hashlib.sha256(json.dumps([CCIP_MODEL,row['sha256'],row.get('crop_box'),'preprocess-v1']).encode()).hexdigest()
    def flush():
        nonlocal computed_rows
        if not batch:return
        features=extract(batch)
        computed_rows+=len(features)
        start=len(accepted)
        vectors[start:start+len(features)]=features
        cache.executemany('INSERT OR REPLACE INTO features VALUES (?,?)',
            [(cache_key(row),np.asarray(vector,dtype=np.float32).tobytes()) for row,vector in zip(batch_rows,features)])
        cache.commit()
        accepted.extend(batch_rows)
        batch.clear();batch_rows.clear()
        vectors.flush()
        print(f'features {len(accepted)}/{len(rows)}',flush=True)
    for row in rows:
        check_pause()
        try:
            hit=cache.execute('SELECT vector FROM features WHERE key=?',(cache_key(row),)).fetchone()
            if hit and len(hit[0])==768*4:
                flush()
                vectors[len(accepted)]=np.frombuffer(hit[0],dtype=np.float32)
                accepted.append(row)
                cache_hits+=1
                continue
            with Image.open(DATA/row['path']) as im:
                image=ImageOps.exif_transpose(im).convert('RGB')
                if 'crop_box' in row:
                    if row['crop_box']:image=image.crop(row['crop_box'])
                else:
                    image=single_crop(image)
            batch.append(image);batch_rows.append(row)
            if len(batch)>=batch_size:flush()
        except Exception as e:
            rejected.append({'path':row['path'],'reason':str(e)})
    flush()
    check_pause()
    vectors.flush();del vectors;cache.close()
    (folder/'records.json').write_text(json.dumps(accepted,ensure_ascii=False),encoding='utf-8')
    (folder/'rejected.json').write_text(json.dumps(rejected,ensure_ascii=False,indent=2),encoding='utf-8')
    meta={'model':CCIP_MODEL,'rows':len(accepted),'dimension':768,'crop':'detector_single_or_whole',
          'manifest_sha256':hashlib.sha256(manifest).hexdigest(),'source_images':source_images,
          'transfer_strategy':'frozen_pretrained_backbone',
          'cache_hits':cache_hits,'computed_rows':computed_rows,
          'cache_hit_rate':cache_hits/max(len(accepted),1)}
    if not accepted:raise ValueError('No valid feature rows; previous snapshot retained')
    write_json(folder/'meta.json',meta)
    publish_snapshot('features',folder)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--batch-size',type=int,default=8)
    main(p.parse_args().batch_size)
