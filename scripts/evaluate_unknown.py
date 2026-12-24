"""Collect a separate general-rated unknown-identity probe; never insert into training."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.db import all_rows
from backend.sources import SourceClient
from backend.vision import Gallery,single_crop,extract,rank_features
from backend.classifier import predict
from backend.artifacts import write_json,snapshot_folder
from backend.jobs import check_pause,writer_lock
from scripts.collect import download_image

PROBES=['firefly_(honkai:_star_rail)','kafka_(honkai:_star_rail)',
        'robin_(honkai:_star_rail)','furina_(genshin_impact)','neuvillette_(genshin_impact)']

def main(per_character):
    with writer_lock('unknown_probe'):
        folder=DATA/'unknown_probe';folder.mkdir(exist_ok=True)
        manifest=folder/'manifest.json'
        rows=json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else []
        existing={r['post_id'] for r in rows}
        client=SourceClient()
        # Exclude any identity already mapped anywhere in the project catalog.
        known_tags={r.get('danbooru_tag') for r in all_rows('characters')}
        for tag in PROBES:
            check_pause()
            if tag in known_tags:continue
            owned=sum(r['character_tag']==tag for r in rows)
            if owned>=per_character:continue
            posts=client.posts(tag,limit=100)
            for post in posts:
                check_pause()
                if post['id'] in existing or post.get('rating')!='g' or post.get('is_deleted') or post.get('is_banned'):continue
                if post.get('tag_string_character','').split()!=[tag]:continue
                if post.get('file_ext') not in {'jpg','png','jpeg','webp'}:continue
                url=post.get('large_file_url') or post.get('file_url')
                if not url:continue
                target=folder/f'{post["id"]}.jpg'
                try:
                    download_image(client,url,target)
                    with Image.open(target) as image:single_crop(image.convert('RGB'))
                except Exception as error:
                    print('Probe image skipped:',type(error).__name__,flush=True);continue
                row={'post_id':post['id'],'character_tag':tag,'rating':'g','file':target.name,
                     'post_url':f'https://danbooru.donmai.us/posts/{post["id"]}',
                     'download_url':url,'original_source':post.get('source',''),
                     'use':'unknown_identity_evaluation_only'}
                rows.append(row);existing.add(post['id']);owned+=1
                write_json(manifest,rows)
                if owned>=per_character:break
            print(json.dumps({'tag':tag,'probe_images':owned}),flush=True)
        gallery=Gallery();gallery.load()
        classifier=snapshot_folder('classifier',gallery.meta.get('classifier_version','legacy'))
        head=dict(np.load(classifier/'head.npz',allow_pickle=False))
        classifier_info=json.loads((classifier/'meta.json').read_text(encoding='utf-8'))
        if classifier_info['feature_manifest_sha256']!=gallery.meta['feature_manifest_sha256']:raise ValueError('Classifier version mismatch')
        result=[]
        for row in rows:
            check_pause()
            if row['character_tag'] in known_tags:continue
            with Image.open(folder/row['file']) as image:feature=extract([single_crop(image.convert('RGB'))])[0]
            ranks=rank_features(feature,gallery.raw,gallery.norm,gallery.labels,5,vector_index=gallery.vector_index)
            gap=ranks[1]['distance']-ranks[0]['distance'] if len(ranks)>1 else float('inf')
            gallery_accept=ranks[0]['distance']<=gallery.meta['distance_threshold'] and gap>=gallery.meta.get('ambiguity_margin',.01)
            probability=predict(feature[None],head)[0];best=int(probability.argmax());cid=str(head['labels'][best])
            indices=gallery.by_character.get(cid,np.empty(0,dtype=np.int64))
            verified=rank_features(feature,gallery.raw[indices],gallery.norm[indices],gallery.labels[indices],1,32,True)
            classifier_accept=bool(verified) and probability[best]>=classifier_info['unknown_threshold'] and verified[0]['distance']<=gallery.meta['distance_threshold']
            result.append({'post_id':row['post_id'],'unknown_tag':row['character_tag'],
                           'gallery_false_accept':bool(gallery_accept),'classifier_false_accept':bool(classifier_accept),
                           'gallery_candidate':ranks[0]['character_id'],'distance':ranks[0]['distance'],'distance_gap':gap})
        if not result:raise ValueError('No eligible unknown probe images')
        n=len(result)
        report={'gallery_version':gallery.meta['version'],'feature_manifest_sha256':gallery.meta['feature_manifest_sha256'],
                'distance_threshold':gallery.meta['distance_threshold'],
                'queries':n,'unknown_identities':len({r['unknown_tag'] for r in result}),
                'gallery_false_accept_rate':sum(r['gallery_false_accept'] for r in result)/n,
                'classifier_false_accept_rate':sum(r['classifier_false_accept'] for r in result)/n,
                'used_for_training':False,'used_for_threshold_selection':False,
                'preprocessing':'same detector single-person crop as training; no-person fallback to whole image',
                'caveat':'Small five-game-character probe only; not a representative open-set benchmark or a multi-person identity test.',
                'results':result}
        write_json(DATA/'reports/unknown_probe.json',report)
        write_json(folder/'ready.json',{'identities':report['unknown_identities'],'images':n,'use':'evaluation_only'})
        print(json.dumps({k:v for k,v in report.items() if k!='results'}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--per-character',type=int,default=20)
    args=parser.parse_args()
    if not 1<=args.per_character<=100:parser.error('Probe size must be between 1 and 100 per identity')
    main(args.per_character)
