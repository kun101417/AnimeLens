"""Separate, image-level two-identity probe; no bounding-box ground truth or tuning."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.artifacts import write_json
from backend.config import DATA
from backend.db import all_rows
from backend.jobs import check_pause,writer_lock
from backend.provenance import WorkVerifier
from backend.sources import SourceClient
from backend.vision import Gallery
from scripts.collect import download_image,read_manifest
from scripts.prepare_dataset import dhash,source_key

PAIRS=[('suzumiya_haruhi','nagato_yuki'),('lelouch_vi_britannia','kouzuki_kallen'),
       ('sheryl_nome','ranka_lee'),('oshino_shinobu','araragi_koyomi'),
       ('izumi_konata','hiiragi_kagami')]


def presence_metrics(results):
    correct=predicted=expected=exact=complete=duplicates=0
    for row in results:
        gold=set(row['expected_ids']);guesses=row['accepted_ids'];found=set(guesses)
        correct+=len(gold & found);predicted+=len(found);expected+=len(gold)
        exact+=found==gold;complete+=gold.issubset(found)
        duplicates+=len(guesses)-len(found)
    return {'images':len(results),'identity_precision':correct/predicted if predicted else 0,
            'identity_recall':correct/expected if expected else 0,
            'exact_identity_set_rate':exact/len(results) if results else 0,
            'full_identity_recall_rate':complete/len(results) if results else 0,
            'duplicate_accepted_crops':duplicates}


def reviewed_rows(rows,review):
    decisions=review.get('decisions',{})
    if any(str(row['post_id']) not in decisions for row in rows):
        raise ValueError('Every multi-probe image requires a visual review decision')
    return [row for row in rows if decisions[str(row['post_id'])]['include']]


def unindexed_identities(rows,available):
    return sorted({str(cid) for row in rows for cid in row['character_ids']}-set(map(str,available)))


def training_exclusions(training):
    cached={}
    path=DATA/'.quality_cache.sqlite3'
    if path.exists():
        with sqlite3.connect(path) as db:
            for key,payload in db.execute('SELECT key,payload FROM results'):
                value=json.loads(payload).get('dhash')
                if value is not None:cached[key.split(':',1)[0]]=value
    hashes=[]
    for row in training:
        check_pause()
        value=cached.get(row.get('sha256'))
        if value is None:
            with Image.open(DATA/row['path']) as image:value=dhash(image)
        hashes.append(value)
    return ({r.get('post_id') for r in training},
            {source_key(r) for r in training if source_key(r)},
            {r.get('sha256') for r in training if r.get('sha256')},hashes)


def assert_disjoint(rows,exclusions):
    posts,sources,digests,hashes=exclusions
    for row in rows:
        if (row['post_id'] in posts or row['sha256'] in digests
                or (source_key(row) and source_key(row) in sources)
                or any((row['dhash']^value).bit_count()<=3 for value in hashes)):
            raise ValueError('Multi probe overlaps training by post, source, digest or near duplicate')


def collect_probe(folder,per_pair,gallery,training):
    path=folder/'manifest.json'
    rows=json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    if all(sum(r['pair']==' '.join(pair) for r in rows)>=per_pair for pair in PAIRS):return rows
    used={r['post_id'] for r in rows}|{r.get('post_id') for r in training}
    _,sources,_,hashes=training_exclusions(training)
    candidates={}
    for row in all_rows('characters'):
        if row['id'] in gallery.by_character and row.get('mapping_work_status')=='matched':
            candidates.setdefault(row.get('danbooru_tag'),[]).append(row['id'])
    client=SourceClient();verifier=WorkVerifier(client)
    for pair in PAIRS:
        check_pause()
        key=' '.join(pair)
        if any(len(candidates.get(tag,[]))!=1 for tag in pair):continue
        count=sum(r['pair']==key for r in rows)
        if count>=per_pair:continue
        posts=client.request('GET','https://danbooru.donmai.us/posts.json',
                             params={'tags':key+' rating:g','limit':100})
        for post in posts:
            check_pause()
            if post['id'] in used or post.get('rating')!='g' or post.get('is_deleted') or post.get('is_banned'):continue
            if set(post.get('tag_string_character','').split())!=set(pair):continue
            if source_key({'original_source':post.get('source','')}) in sources:continue
            ids=[candidates[tag][0] for tag in pair]
            evidence=[verifier.match(cid,post.get('tag_string_copyright','').split()) for cid in ids]
            if any(item['status']!='matched' for item in evidence):continue
            url=post.get('large_file_url') or post.get('file_url')
            if not url or post.get('file_ext') not in {'png','jpg','jpeg','webp'}:continue
            target=folder/f'{post["id"]}.jpg'
            try:
                download_image(client,url,target)
                with Image.open(target) as image:value=dhash(image)
            except Exception as error:
                print('Multi probe skipped:',post['id'],type(error).__name__,flush=True);continue
            if any((value^other).bit_count()<=3 for other in hashes):continue
            rows.append({'post_id':post['id'],'pair':key,'character_ids':ids,'file':target.name,
                         'character_tags':list(pair),'rating':'g','dhash':value,
                         'sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),
                         'original_source':post.get('source',''),'work_verification':evidence,
                         'post_url':f'https://danbooru.donmai.us/posts/{post["id"]}',
                         'use':'image_level_multi_identity_evaluation_only'})
            used.add(post['id']);count+=1;write_json(path,rows)
            if count>=per_pair:break
        print(json.dumps({'pair':key,'images':count}),flush=True)
    return rows


def main(per_pair,collect_only=False):
    with writer_lock('multi_probe'):
        folder=DATA/'multi_probe';folder.mkdir(exist_ok=True)
        gallery=Gallery();gallery.load()
        training=read_manifest(DATA/'manifest.jsonl')
        rows=collect_probe(folder,per_pair,gallery,training)
        if not rows:raise ValueError('No eligible multi-identity probe images')
        if collect_only:return
        review_path=folder/'review.json'
        review=json.loads(review_path.read_text(encoding='utf-8'))
        review_sha=hashlib.file_digest(review_path.open('rb'),'sha256').hexdigest()
        raw_count=len(rows);rows=reviewed_rows(rows,review)
        if not rows:raise ValueError('No visually reviewed two-person probe images')
        write_json(folder/'ready.json',{'images':len(rows),'raw_images':raw_count,
            'review_complete':True,'pairs':dict(Counter(r['pair'] for r in rows)),
            'review_sha256':review_sha,
            'requested_per_pair':per_pair,'use':'evaluation_only'})
        # Refuse a contaminated report even if the training manifest later changes.
        assert_disjoint(rows,training_exclusions(read_manifest(DATA/'manifest.jsonl')))
        version=gallery.meta['version'];results={method:[] for method in ['gallery','classifier']}
        unavailable=unindexed_identities(rows,gallery.by_character)
        for row in rows:
            check_pause()
            target=folder/row['file']
            if hashlib.file_digest(target.open('rb'),'sha256').hexdigest()!=row['sha256']:
                raise ValueError('Probe image digest changed')
            with Image.open(target) as image:
                for method in results:
                    prediction=gallery.recognize(image.convert('RGB'),multi=True,top_k=1,method=method)
                    if prediction['gallery_version']!=version:raise RuntimeError('Gallery changed during evaluation; rerun')
                    people=prediction['persons']
                    accepted=[p['candidates'][0]['character_id'] for p in people if not p['unknown'] and p['candidates']]
                    results[method].append({'post_id':row['post_id'],'expected_ids':row['character_ids'],
                        'accepted_ids':accepted,'detected_crops':len(people),
                        'rejected_crops':sum(p['unknown'] for p in people)})
        report={'gallery_version':version,'feature_manifest_sha256':gallery.meta['feature_manifest_sha256'],
                'distance_threshold':gallery.meta['distance_threshold'],
                'queries':len(rows),'pairs':len({r['pair'] for r in rows}),
                'unindexed_expected_ids':unavailable,
                'raw_probe_images':raw_count,'excluded_after_visual_review':raw_count-len(rows),
                'review_policy':review['policy'],
                'review_sha256':review_sha,
                'metrics':{method:presence_metrics(items) for method,items in results.items()},
                'used_for_training':False,'used_for_threshold_selection':False,
                'caveat':'Small visually reviewed subset of five proposed character pairs, with image-level identity labels only. '
                         'No box annotations; these are identity-presence metrics, not detection mAP or crop identity accuracy.',
                'results':results}
        write_json(DATA/'reports/multi_probe.json',report)
        print(json.dumps({k:v for k,v in report.items() if k!='results'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--per-pair',type=int,default=4)
    parser.add_argument('--collect-only',action='store_true');args=parser.parse_args()
    if not 1<=args.per_pair<=20:parser.error('Per-pair count must be between 1 and 20')
    main(args.per_pair,args.collect_only)
