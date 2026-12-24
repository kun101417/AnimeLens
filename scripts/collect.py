"""Resumable, capped Danbooru collection. Store provenance for every local image."""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps
import httpx
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.db import initialize, all_rows, patch_character, connect, event
from backend.sources import SourceClient
from backend.search import translated_attributes,TAG_ZH
from backend.jobs import check_pause,collection_lock
from backend.provenance import WorkVerifier
from backend.curriculum import scoped_character_order
from backend.source_failures import retryable_source_error,call_with_retry
from backend.source_payload import SourcePayloadError
from backend.collection_policy import raw_image_limit

def values(v):
    if isinstance(v,str):
        return [v]
    if isinstance(v,list):
        return [s for x in v for s in values(x)]
    if isinstance(v,dict):
        return values(v.get('v',v.get('value','')))
    return []

def save_enrichment(row):
    fields=['name_cn','aliases','summary','image','danbooru_tag','tag_status','mapping_evidence',
            'mapping_work_status','attributes','attribute_evidence']
    patch_character(row['id'],{key:row[key] for key in fields if key in row})

def enrich(client,row):
    if not row.get('archive'):
        detail=client.character(row['bangumi_id'])
        aliases=[]
        for info in detail.get('infobox',[]):
            val=values(info.get('value'))
            if info['key'] in {'简体中文名','中文名'} and val:
                row['name_cn']=val[0]
            if '名' in info['key']:
                aliases.extend(val)
        row['aliases']=list(dict.fromkeys(aliases))
        row['summary']=detail.get('summary') or row.get('summary','')
        row['image']=detail.get('images',{}).get('medium') or row.get('image')
    wiki=client.find_danbooru_tag([row['name'],row.get('name_cn',''),*row.get('aliases',[])[:8]])
    if wiki:
        row.update(danbooru_tag=wiki['title'],tag_status='exact_alias',
                   attributes=translated_attributes(wiki.get('body','')),
                   mapping_evidence={'wiki_id':wiki['id'],'aliases':wiki.get('other_names',[]),
                                     'url':'https://danbooru.donmai.us/wiki_pages/'+wiki['title']})
    else:
        row['tag_status']='needs_review'
    save_enrichment(row)
    return row

def atomic_json(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(tmp,path)

def read_manifest(path):
    if not path.exists():
        return []
    lines=path.read_text(encoding='utf-8').splitlines()
    result=[]
    for i,line in enumerate(lines):
        if not line.strip():continue
        try:result.append(json.loads(line))
        except json.JSONDecodeError:
            if i!=len(lines)-1:raise ValueError(f'Invalid manifest line {i+1}; repair before resuming')
            path.with_suffix('.interrupted-line.txt').write_text(line,encoding='utf-8')
            path.write_text('\n'.join(lines[:i])+'\n',encoding='utf-8')
    return result

def download_image(client,url,target):
    allowed={'cdn.donmai.us','cdn-sfw.donmai.us','danbooru.donmai.us'}
    if httpx.URL(url).host not in allowed or httpx.URL(url).scheme!='https':
        raise ValueError('Unrecognized image CDN')
    def fetch_bytes():
        content=bytearray()
        # Do not follow an arbitrary redirect to a private/local host.
        with client.http.stream('GET',url,follow_redirects=False) as res:
            res.raise_for_status()
            if res.is_redirect:
                raise ValueError('Unexpected CDN redirect')
            for chunk in res.iter_bytes(65536):
                content.extend(chunk)
                if len(content)>20*1024*1024:
                    raise ValueError('Image exceeds 20 MiB')
        return content
    content=call_with_retry(fetch_bytes,attempts=5,base_delay=0.5,before_retry=check_pause)
    im=Image.open(io.BytesIO(content))
    if im.width*im.height>24_000_000:
        raise ValueError('Image exceeds 24 megapixels')
    im=ImageOps.exif_transpose(im).convert('RGB')
    im.thumbnail((1280,1280),Image.Resampling.LANCZOS)
    im.save(target,format='JPEG',quality=93)


def download_batch(client,items,workers):
    """Only downloads run concurrently; provenance and manifest writes are serial."""
    def fetch(item):
        post,evidence,url,target=item
        try:
            check_pause()
            download_image(client,url,target)
            return item,None
        except Exception as error:return item,error
    with ThreadPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(fetch,items)

def collect(args):
    policy_path=DATA/'collection_policy.json'
    limit=raw_image_limit(json.loads(policy_path.read_text(encoding='utf-8')) if policy_path.exists() else None)
    if limit is not None:args.max_images=min(args.max_images,limit)
    initialize()
    client=SourceClient()
    verifier=WorkVerifier(client)
    manifest=DATA/'manifest.jsonl'
    rows=read_manifest(manifest)
    existing={(r['source_site'],r['post_id']) for r in rows}
    existing_md5={str(r['source_md5']).lower() for r in rows if r.get('source_md5')}
    per={}
    for r in rows:
        if r['source_site']!='danbooru' or r.get('work_verification',{}).get('status')=='matched':
            per[r['character_id']]=per.get(r['character_id'],0)+1
    characters=all_rows('characters')
    index_status=DATA/'name_index_status.json'
    if index_status.exists() and json.loads(index_status.read_text(encoding='utf-8')).get('complete') and not args.retry_unmapped:
        characters=[r for r in characters if r.get('danbooru_tag')]
    if args.work:
        with connect() as c:
            ids={cid for cid,payload in c.execute('SELECT r.character_id,w.payload FROM relations r JOIN works w ON r.work_id=w.id')
                 if args.work in json.loads(payload)['title']}
        characters=[r for r in characters if r['id'] in ids]
    if getattr(args,'ids_file',None):
        raw_ids=json.loads(Path(args.ids_file).read_text(encoding='utf-8'))
        id_list=raw_ids.get('newly_mapped_ids',[]) if isinstance(raw_ids,dict) else raw_ids
        wanted={str(x) for x in id_list}
        characters=[r for r in characters if str(r['id']) in wanted]
    # Cover different works before exhausting one franchise's cast.
    characters=scoped_character_order(characters)
    quotas={}
    if getattr(args,'quota_file',None):
        plan=json.loads(Path(args.quota_file).read_text(encoding='utf-8'))
        if not plan['quotas']:raise ValueError('Empty collection plan')
        for item in plan['quotas']:
            cid=str(item['character_id'])
            quota=item['raw_quota']
            if type(quota) is not int or quota<1 or cid in quotas:
                raise ValueError('Invalid character quota')
            quotas[cid]=quota
        lookup={str(r['id']):r for r in characters}
        characters=[lookup[cid] for cid in quotas if cid in lookup]
    if args.max_characters:
        characters=characters[:args.max_characters]
    characters=characters[getattr(args,'character_offset',0):]
    if args.per_character==0:
        args.per_character=max(8,int(np_ceil(args.max_images/max(len(characters),1))))
    by_character={}
    for r in rows:by_character.setdefault(r['character_id'],[]).append(r)
    image_dir=DATA/'images'
    image_dir.mkdir(exist_ok=True)
    added=0
    processed=0
    for row in characters:
        if len(rows)>=args.max_images:
            break
        try:
            check_pause()
            if row.get('tag_status')=='needs_review' and not args.retry_unmapped:
                continue
            if not row.get('danbooru_tag'):
                row=enrich(client,row)
            if not row.get('danbooru_tag'):
                print(f'UNMAPPED {row["name"]}',flush=True)
                continue
            tag=row['danbooru_tag']
            quota=quotas.get(str(row['id']),args.per_character)
            before=None
            attempts=0
            while per.get(row['id'],0)<quota and len(rows)<args.max_images:
                posts=client.posts(tag,before,100)
                if not posts:
                    break
                attempts+=1
                eligible=[]
                remaining=min(quota-per.get(row['id'],0),args.max_images-len(rows))
                for post in posts:
                    check_pause()
                    key=('danbooru',post['id'])
                    labels=post.get('tag_string_character','').split()
                    md5=str(post.get('md5') or '').lower()
                    if md5 and md5 in existing_md5:continue
                    if key in existing or post.get('rating')!='g' or labels!=[tag] or post.get('is_deleted') or post.get('is_banned'):
                        continue
                    copyright_tags=post.get('tag_string_copyright','').split()
                    evidence=verifier.match(row['id'],copyright_tags)
                    if evidence['status']!='matched':continue
                    url=post.get('large_file_url') or post.get('file_url')
                    if not url or post.get('file_ext') not in {'png','jpg','jpeg','webp'}:
                        continue
                    target=image_dir/f'danbooru_{post["id"]}.jpg'
                    eligible.append((post,evidence,url,target))
                    if len(eligible)>=remaining:break
                for (post,evidence,url,target),error in download_batch(client,eligible,getattr(args,'download_workers',4)):
                    check_pause()
                    if error is not None:
                        if retryable_source_error(error):raise error
                        event('image_skipped',f'{post["id"]}: {type(error).__name__}')
                        continue
                    key=('danbooru',post['id'])
                    copyright_tags=post.get('tag_string_copyright','').split()
                    with target.open('rb') as image_stream:
                        file_sha256=hashlib.file_digest(image_stream,'sha256').hexdigest()
                    record={'path':str(target.relative_to(DATA)).replace('\\','/'),'character_id':row['id'],
                        'source_site':'danbooru','post_id':post['id'],'post_url':f'https://danbooru.donmai.us/posts/{post["id"]}',
                        'original_source':post.get('source',''),'parent_id':post.get('parent_id'),
                        'tags':post.get('tag_string_general','').split(),'artist_tags':post.get('tag_string_artist','').split(),
                        'character_tag':tag,'rating':'g','source_md5':post.get('md5'),
                        'copyright_tags':copyright_tags,'work_verification':evidence,
                        'sha256':file_sha256,
                        'download_url':url,'rights_status':'source_rights_not_transferred',
                        'collected_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
                    with manifest.open('a',encoding='utf-8') as out:
                        out.write(json.dumps(record,ensure_ascii=False)+'\n')
                    rows.append(record)
                    by_character.setdefault(row['id'],[]).append(record)
                    existing.add(key)
                    if post.get('md5'):existing_md5.add(str(post['md5']).lower())
                    per[row['id']]=per.get(row['id'],0)+1
                    added+=1
                    if per[row['id']]>=quota or len(rows)>=args.max_images:
                        break
                before=min(p['id'] for p in posts)
                if len(posts)<100 or attempts>=args.max_pages:
                    break
            processed+=1
            owned=[r for r in by_character.get(row['id'],[]) if r.get('work_verification',{}).get('status')=='matched' or r['source_site']!='danbooru']
            row['mapping_work_status']='matched' if owned else 'unconfirmed'
            if row.get('attribute_evidence',{}).get('split')!='train':
                row['attributes']=row.get('manual_attributes',[])
                row['attribute_evidence']={'images':0,'minimum_frequency':.6,'split':'awaiting_training_split','counts':{}}
            # Appearance evidence is rebuilt by prepare_dataset from TRAIN only.
            save_enrichment(row)
            print(f'{row.get("name_cn") or row["name"]} / {tag}: {per.get(row["id"],0)} images; total={len(rows)}',flush=True)
            atomic_json(DATA/'collection_status.json',{'images':len(rows),'characters_with_images':len(by_character),
                'last_character':row.get('name_cn') or row['name'],'processed_characters':processed,
                'target_images':args.max_images,'state':'running'})
        except InterruptedError:
            atomic_json(DATA/'collection_status.json',{'images':len(rows),'characters_with_images':len(by_character),
                'target_images':args.max_images,'state':'paused'})
            raise
        except Exception as e:
            event('collection_error',f'{row["name"]}: {e}')
            if retryable_source_error(e) or isinstance(e,SourcePayloadError):
                atomic_json(DATA/'collection_status.json',{'images':len(rows),'characters_with_images':len(by_character),
                    'target_images':args.max_images,'state':'failed','retryable':retryable_source_error(e),
                    'failed_character_id':row['id'],'error_type':type(e).__name__})
                raise
            print(f'ERROR {row["name"]}: {e}',flush=True)
    atomic_json(DATA/'collection_status.json',{'images':len(rows),'characters_with_images':len(by_character),
        'added_this_run':added,'target_images':args.max_images,'state':'finished_pass'})
    if quotas and len(rows)<args.max_images:
        from argparse import Namespace
        from scripts.collect_safebooru import collect_safebooru
        print('Quality quota fallback: Safebooru',flush=True)
        previous_total=len(rows)
        # Free manifest records before opening the second source.
        rows.clear();by_character.clear()
        supplement=collect_safebooru(Namespace(
            quota_file=args.quota_file,per_character=100,max_images=args.max_images,max_characters=0,
            workers=4,batch_size=30,api_interval=1.05,max_transport_errors=8,retry_checked=True))
        total=previous_total+supplement["downloaded"]
        with manifest.open(encoding='utf-8') as stream:
            represented={str(json.loads(line)['character_id']) for line in stream if line.strip()}
        atomic_json(DATA/'collection_status.json',{'images':total,
            'characters_with_images':len(represented),
            'added_this_run':added+supplement["downloaded"],'target_images':args.max_images,'state':'finished_pass'})

def np_ceil(value):
    import math
    return math.ceil(value)

def main(args):
    with collection_lock():
        collect(args)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--work',default='')
    p.add_argument('--max-characters',type=int)
    p.add_argument('--character-offset',type=int,default=0)
    p.add_argument('--per-character',type=int,default=0,help='0 allocates a balanced quota from total budget')
    p.add_argument('--max-images',type=int,default=200000)
    p.add_argument('--max-pages',type=int,default=20)
    p.add_argument('--download-workers',type=int,choices=range(1,5),default=4)
    p.add_argument('--retry-unmapped',action='store_true')
    p.add_argument('--ids-file',default='')
    p.add_argument('--quota-file',default='',help='Ordered per-character raw quotas from sample support audit')
    main(p.parse_args())

