"""Quality checks, exact/near duplicate grouping, source-aware stratified splitting."""
import argparse
import hashlib
import json
import random
from collections import Counter,defaultdict
from pathlib import Path
from urllib.parse import urlsplit
import sys
import sqlite3
import numpy as np
from PIL import Image,ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.sample_quality import IDENTITY_HOLDS
from backend.jobs import check_pause,locked_stage
from backend.artifacts import write_json,write_text
from backend.bangumi_portraits import min_portrait_side,select_portrait_crop,source_group_keys
from backend.profiles import refresh_profiles
from backend.hash_index import MultiIndexHash

class UnionFind:
    def __init__(self,n):self.parent=list(range(n))
    def find(self,x):
        while x!=self.parent[x]:
            self.parent[x]=self.parent[self.parent[x]]
            x=self.parent[x]
        return x
    def union(self,a,b):
        self.parent[self.find(a)]=self.find(b)

class BKTree:
    def __init__(self):self.root=None
    def add(self,value,index):
        if self.root is None:
            self.root=(value,index,{})
            return
        node=self.root
        while True:
            distance=(node[0]^value).bit_count()
            if distance==0:return
            if distance not in node[2]:
                node[2][distance]=(value,index,{})
                return
            node=node[2][distance]
    def query(self,value,radius):
        stack=[self.root] if self.root else []
        result=[]
        while stack:
            current=stack.pop()
            d=(current[0]^value).bit_count()
            if d<=radius:result.append(current[1])
            stack.extend(v for k,v in current[2].items() if d-radius<=k<=d+radius)
        return result

def dhash(image):
    a=np.asarray(image.convert('L').resize((9,8),Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(a[:,1:]>a[:,:-1]).tobytes(),'big')

def source_key(row):
    source=row.get('original_source')
    if not isinstance(source,str):return None
    source=source.strip()
    if not source:return None
    try:
        u=urlsplit(source)
        host=u.hostname
    except ValueError:
        # Source metadata can be free-form text or malformed URLs. Preserve
        # exact-source grouping without letting a bad address stop evaluation.
        return source
    if not host:return source
    # Pixiv's ?illust_id= format must keep its identifying query string.
    return host.lower()+u.path+(('?'+u.query) if 'illust_id=' in u.query else '')

def registry_key(row):
    return row['path']+'|'+row.get('sha256','')


def ambiguous_character_tags(rows):
    labels=defaultdict(set)
    for row in rows:
        if (row.get('source_site')=='danbooru' and row.get('character_tag')
                and row.get('work_verification',{}).get('status')=='matched'):
            labels[row['character_tag']].add(str(row['character_id']))
    return {tag:sorted(ids) for tag,ids in labels.items() if len(ids)>1}

def prepare(rows,root,seed=42,detect_people=False,registry=None):
    registry=registry or {}
    ambiguous=ambiguous_character_tags(rows)
    uf=UnionFind(len(rows)); tree=MultiIndexHash(); exact={}; digests={}; sources={}; valid=[]; rejected=[]
    quality=None
    if detect_people:
        quality=sqlite3.connect(root/'.quality_cache.sqlite3')
        quality.execute('CREATE TABLE IF NOT EXISTS results(key TEXT PRIMARY KEY,payload TEXT)')
    for i,row in enumerate(rows):
        check_pause()
        try:
            if str(row.get('character_id')) in IDENTITY_HOLDS:
                raise ValueError(IDENTITY_HOLDS[str(row['character_id'])])
            if row.get('source_site')=='danbooru' and row.get('work_verification',{}).get('status')!='matched':
                raise ValueError('Copyright/franchise identity requires review; run audit_manifest.py')
            if row.get('source_site')=='danbooru' and row.get('character_tag') in ambiguous:
                raise ValueError('Ambiguous character tag across IDs; identity review required: '+row['character_tag'])
            path=(root/row['path']).resolve()
            if not path.is_relative_to(root.resolve()):raise ValueError('Path outside data root')
            with path.open('rb') as stream:
                digest=hashlib.file_digest(stream,'sha256').hexdigest()
            digests[i]=digest
            if row.get('sha256') and digest!=row['sha256']:raise ValueError('Image digest changed')
            site=row.get('source_site') or 'danbooru'
            min_side=min_portrait_side(site)
            base_key=digest+':person-v1.1_n-960-0.35-quality-v1'
            cache_key=base_key
            cached=quality.execute('SELECT payload FROM results WHERE key=?',(base_key,)).fetchone() if quality else None
            if site=='bangumi' and cached:
                base_res=json.loads(cached[0])
                if base_res.get('error'):
                    cache_key=digest+':person-v1.1_n-960-0.35-bangumi-v2'
                    cached=quality.execute('SELECT payload FROM results WHERE key=?',(cache_key,)).fetchone()
            elif site=='bangumi' and quality:
                cache_key=digest+':person-v1.1_n-960-0.35-bangumi-v2'
                cached=quality.execute('SELECT payload FROM results WHERE key=?',(cache_key,)).fetchone()
            if cached:
                result=json.loads(cached[0])
                if result.get('error'):raise ValueError(result['error'])
                value=result['dhash'];row['crop_box']=result.get('crop_box')
            else:
                with Image.open(path) as im:
                    if im.width<min_side or im.height<min_side:raise ValueError(f'Image smaller than {min_side} px')
                    if im.width*im.height>24_000_000:raise ValueError('Image exceeds pixel limit')
                    im.load()
                    if detect_people:
                        from backend.vision import detect
                        regions=detect(ImageOps.exif_transpose(im).convert('RGB'))
                        try:
                            row['crop_box']=select_portrait_crop(regions,site)
                        except ValueError as err:
                            quality.execute('INSERT OR REPLACE INTO results VALUES (?,?)',
                                (cache_key,json.dumps({'error':str(err)})))
                            raise
                    value=dhash(ImageOps.exif_transpose(im))
                if quality:
                    quality.execute('INSERT OR REPLACE INTO results VALUES (?,?)',
                        (cache_key,json.dumps({'dhash':value,'crop_box':row.get('crop_box')})))
            if digest in exact:uf.union(i,exact[digest])
            exact[digest]=i
            # Group near duplicates rather than allowing them to cross split boundaries.
            for j in tree.query(value,3):uf.union(i,j)
            tree.add(value,i)
            for key in source_group_keys(row,source_key):
                if key in sources:uf.union(i,sources[key])
                sources[key]=i
            valid.append(i)
        except Exception as e:
            rejected.append({'path':row.get('path'),'reason':str(e)})
        if quality and i%100==0:quality.commit()
        if quality and (i+1)%1000==0:
            print(json.dumps({'stage':'quality_and_grouping','processed':i+1,'total':len(rows)}),flush=True)
    if quality:quality.commit();quality.close()
    groups=defaultdict(list)
    for i in valid:groups[uf.find(i)].append(i)
    by_character=defaultdict(list)
    for indices in groups.values():
        labels={str(rows[i]['character_id']) for i in indices}
        if len(labels)>1:
            rejected.extend({'path':rows[i]['path'],'reason':'Conflicting labels in duplicate/source group'} for i in indices)
            continue
        # Only one representative from each exact digest remains. Other variants stay grouped.
        seen=set(); unique=[]
        for i in indices:
            digest=digests[i]
            if digest not in seen:unique.append(i);seen.add(digest)
            else:rejected.append({'path':rows[i]['path'],'reason':'Exact duplicate'})
        by_character[next(iter(labels))].append(unique)
    result=[]; insufficient=[]
    rng=random.Random(seed)
    for cid,group_rows in sorted(by_character.items()):
        rng.shuffle(group_rows)
        n=len(group_rows)
        if n<3:
            insufficient.append(cid)
        splits=[]
        for group in group_rows:
            previous={registry.get(registry_key(rows[i])) for i in group}
            # A new duplicate/source bridge can promote a group to held out, never demote it to training.
            splits.append('test' if 'test' in previous else 'val' if 'val' in previous else 'train' if 'train' in previous else None)
        target=max(1,round(n*.1)) if n>=3 else 0
        for split in ['val','test']:
            need=max(0,target-splits.count(split))
            for j in [j for j,s in enumerate(splits) if s is None][:need]:splits[j]=split
        splits=[s or 'train' for s in splits]
        for group,split in zip(group_rows,splits):
            gid=hashlib.sha256('|'.join(sorted(rows[i]['path'] for i in group)).encode()).hexdigest()[:20]
            result.extend(dict(rows[i],split=split,group_id=gid) for i in group)
    stats={'input_images':len(rows),'accepted_images':len(result),'quarantined_images':len(rejected),
        'ambiguous_character_tags':ambiguous,
        'characters':len(by_character),'groups':sum(map(len,by_character.values())),
        'splits':dict(Counter(r['split'] for r in result)), 'insufficient_group_character_ids':insufficient,
        'seed':seed,'near_duplicate_method':'64-bit dHash, Hamming <= 3; source/parent groups',
        'note':'Near duplicate grouping does not guarantee removal of all crops, mirrored images or redraws.'}
    return result,rejected,stats

@locked_stage
def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,default=DATA/'manifest.jsonl');p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    rows=[json.loads(l) for l in a.manifest.read_text(encoding='utf-8').splitlines() if l.strip()]
    registry_path=DATA/'split_registry.json'
    if registry_path.exists():
        registry=json.loads(registry_path.read_text(encoding='utf-8'))
    elif (DATA/'splits.jsonl').exists():
        previous=[json.loads(l) for l in (DATA/'splits.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
        registry={registry_key(r):r['split'] for r in previous}
    else:registry={}
    rows,rejected,stats=prepare(rows,DATA,a.seed,detect_people=True,registry=registry)
    check_pause()
    registry.update({registry_key(r):r['split'] for r in rows})
    write_json(registry_path,registry)
    write_text(DATA/'splits.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    write_json(DATA/'quarantine.json',rejected)
    write_json(DATA/'dataset_stats.json',stats)
    write_json(DATA/'reports/ambiguous_character_tags.json',{'policy':'quarantine_pending_identity_review',
        'tags':stats['ambiguous_character_tags'],'tag_count':len(stats['ambiguous_character_tags']),
        'note':'Different character IDs share a training source tag. Original images remain stored; no automatic identity merge.'})
    print(json.dumps(refresh_profiles(rows),ensure_ascii=False),flush=True)
    print(json.dumps(stats,ensure_ascii=False))

if __name__=='__main__':main()
