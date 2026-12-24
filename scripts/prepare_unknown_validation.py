"""Prepare unknown identities for validation only; separate from the held-out probe."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.artifacts import write_json
from backend.config import DATA,MODELS,CCIP_MODEL
from backend.db import all_rows
from backend.jobs import check_pause,writer_lock
from backend.sources import SourceClient
from backend.vision import single_crop,extract
from scripts.collect import download_image,read_manifest
from scripts.prepare_dataset import dhash,source_key
from scripts.evaluate_multi import training_exclusions,assert_disjoint

TAGS=['march_7th_(honkai:_star_rail)','herta_(honkai:_star_rail)',
      'sparkle_(honkai:_star_rail)','nahida_(genshin_impact)','raiden_shogun']


def main(per_character):
    with writer_lock('unknown_validation'):
        folder=DATA/'unknown_validation';folder.mkdir(exist_ok=True)
        manifest=folder/'manifest.json'
        rows=json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else []
        known={r.get('danbooru_tag') for r in all_rows('characters')}
        if known & set(TAGS):raise ValueError('Validation identity is already in catalog')
        training=read_manifest(DATA/'manifest.jsonl');exclusions=training_exclusions(training)
        test_path=DATA/'unknown_probe/manifest.json'
        test=json.loads(test_path.read_text(encoding='utf-8')) if test_path.exists() else []
        if set(TAGS)&{r['character_tag'] for r in test}:raise ValueError('Validation and test identities overlap')
        used={r['post_id'] for r in rows}|exclusions[0]|{r['post_id'] for r in test}
        client=SourceClient()
        for tag in TAGS:
            owned=sum(r['character_tag']==tag for r in rows)
            if owned>=per_character:continue
            before=None
            for _ in range(3):
                posts=client.posts(tag,before=before,limit=100)
                if not posts:break
                for post in posts:
                    check_pause()
                    if post['id'] in used or post.get('rating')!='g' or post.get('is_deleted') or post.get('is_banned'):continue
                    if post.get('tag_string_character','').split()!=[tag]:continue
                    if post.get('file_ext') not in {'png','jpg','jpeg','webp'}:continue
                    if source_key({'original_source':post.get('source','')}) in exclusions[1]:continue
                    url=post.get('large_file_url') or post.get('file_url')
                    if not url:continue
                    target=folder/f'{post["id"]}.jpg'
                    try:
                        download_image(client,url,target)
                        with Image.open(target) as image:
                            single_crop(image.convert('RGB'));value=dhash(image)
                        row={'post_id':post['id'],'character_tag':tag,'file':target.name,'rating':'g',
                             'post_url':f'https://danbooru.donmai.us/posts/{post["id"]}',
                             'original_source':post.get('source',''),'dhash':value,
                             'sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),
                             'use':'unknown_identity_validation_only'}
                        assert_disjoint([row],exclusions)
                    except Exception as error:
                        print('Validation image skipped:',post['id'],type(error).__name__,flush=True);continue
                    rows.append(row);used.add(post['id']);owned+=1;write_json(manifest,rows)
                    if owned>=per_character:break
                if owned>=per_character:break
                before=min(p['id'] for p in posts)
            print(json.dumps({'tag':tag,'validation_images':owned}),flush=True)
        # Some identities have few general-rated single-person images. Record
        # actual counts and require a minimum per identity rather than padding.
        if any(sum(r['character_tag']==tag for r in rows)<min(per_character,10) for tag in TAGS):
            raise ValueError('Unknown validation collection incomplete; resume preparation')
        assert_disjoint(rows,training_exclusions(read_manifest(DATA/'manifest.jsonl')))
        model_sha={name:hashlib.file_digest((MODELS/(name+'.onnx')).open('rb'),'sha256').hexdigest()
                   for name in ['ccip','detector']}
        features=[]
        for row in rows:
            check_pause();target=folder/row['file']
            if hashlib.file_digest(target.open('rb'),'sha256').hexdigest()!=row['sha256']:raise ValueError('Validation image changed')
            with Image.open(target) as image:features.append(extract([single_crop(image.convert('RGB'))])[0])
        temporary=folder/'features.tmp.npz';np.savez(temporary,features=np.asarray(features,dtype=np.float32))
        temporary.replace(folder/'features.npz')
        ready={'manifest_sha256':hashlib.file_digest(manifest.open('rb'),'sha256').hexdigest(),
               'features_sha256':hashlib.file_digest((folder/'features.npz').open('rb'),'sha256').hexdigest(),
               'feature_model':CCIP_MODEL,'model_sha256':model_sha,'images':len(rows),'identities':len(TAGS),
               'requested_per_identity':per_character,
               'counts':{tag:sum(r['character_tag']==tag for r in rows) for tag in TAGS},
               'use':'threshold_selection_only_not_heldout_test'}
        write_json(folder/'ready.json',ready);print(json.dumps(ready),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--per-character',type=int,default=20);args=parser.parse_args()
    if not 1<=args.per_character<=100:parser.error('Per-character count must be between 1 and 100')
    main(args.per_character)
