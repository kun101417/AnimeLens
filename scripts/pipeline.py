"""Run the authorized collection/training project in resumable, visible stages."""
import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA,ROOT
from backend.db import all_rows,initialize
from backend.jobs import writer_lock,check_pause
from scripts.collect import atomic_json,read_manifest
from backend.artifacts import snapshot_folder
from backend.curriculum import scoped_character_order
from backend.collection_resume import collection_order_digest,resume_collection_cursor
from backend.training_config import training_arguments
from backend.collection_policy import raw_image_limit
TARGET_IMAGES=200000

def progress(stage,state='running',**extra):
    record={'pid':os.getpid(),'stage':stage,'state':state,'updated_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'target_images':TARGET_IMAGES,**extra}
    record.setdefault('target_reached',record.get('images',0)>=record['target_images'])
    atomic_json(DATA/'job_status.json',record)
    print(json.dumps(record,ensure_ascii=False),flush=True)

def run(script,*args):
    check_pause();progress(script)
    command=[sys.executable,'-u',str(ROOT/'scripts'/script),*map(str,args)]
    environment=os.environ.copy()
    environment['ANIMELENS_PIPELINE_PID']=str(os.getpid())
    result=subprocess.run(command,cwd=ROOT,env=environment)
    if result.returncode:
        check_pause()
        raise RuntimeError(f'{script} exited with code {result.returncode}')

def count_images():return len(read_manifest(DATA/'manifest.jsonl'))


def resume_collection_order(ids,quota,target):
    """Migrate only verified legacy cursors while the caller holds pipeline lock."""
    ids=list(ids)
    for name in ['pipeline_cursor.json','topup_cursor.json']:
        path=DATA/name
        cursor=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        resumed=resume_collection_cursor(cursor,ids,quota,target)
        if resumed and resumed!=cursor:atomic_json(path,resumed)
    return collection_order_digest(ids)


def finish_published_evaluation():
    """Resume interrupted calibration/reporting before collecting more images."""
    pointer=DATA/'gallery/current.json'
    if not pointer.exists():return None
    version=json.loads(pointer.read_text(encoding='utf-8'))['version']
    meta=json.loads((pointer.parent/version/'meta.json').read_text(encoding='utf-8'))
    classifier=snapshot_folder('classifier',meta.get('classifier_version','legacy'))
    classifier_ready=(classifier/'head.npz').exists() and (classifier/'meta.json').exists()
    if classifier_ready:
        trained=json.loads((classifier/'meta.json').read_text(encoding='utf-8'))
        classifier_ready=trained.get('feature_manifest_sha256')==meta['feature_manifest_sha256']
    names=['gallery_val','gallery_test']+(['classifier_test'] if classifier_ready else [])
    incomplete=meta.get('threshold_origin')=='upstream_unvalidated'
    unknown_validation=DATA/'unknown_validation/ready.json'
    if unknown_validation.exists():
        validation=json.loads(unknown_validation.read_text(encoding='utf-8'))
        incomplete |= meta.get('unknown_validation_sha256')!=validation['manifest_sha256']
    for name in names:
        report_path=DATA/'reports'/f'{name}.json'
        try:report=json.loads(report_path.read_text(encoding='utf-8'))
        except (OSError,ValueError):report={}
        incomplete |= report.get('gallery_version')!=version or report.get('feature_manifest_sha256')!=meta['feature_manifest_sha256']
        incomplete |= report.get('distance_threshold')!=meta.get('distance_threshold')
    if incomplete:
        run('evaluate.py','--split','val','--calibrate')
        run('evaluate.py','--split','test')
        if classifier_ready:run('evaluate.py','--split','test','--method','classifier')
        run('make_examples.py')
        run('coverage_report.py')
        meta=json.loads((pointer.parent/version/'meta.json').read_text(encoding='utf-8'))
    if (DATA/'unknown_probe/ready.json').exists():
        probe_path=DATA/'reports/unknown_probe.json'
        try:probe=json.loads(probe_path.read_text(encoding='utf-8'))
        except (OSError,ValueError):probe={}
        if incomplete or probe.get('gallery_version')!=version or probe.get('distance_threshold')!=meta.get('distance_threshold'):
            run('evaluate_unknown.py','--per-character',20)
    if (DATA/'multi_probe/ready.json').exists():
        probe_path=DATA/'reports/multi_probe.json'
        try:probe=json.loads(probe_path.read_text(encoding='utf-8'))
        except (OSError,ValueError):probe={}
        review=DATA/'multi_probe/review.json'
        review_sha=hashlib.file_digest(review.open('rb'),'sha256').hexdigest() if review.exists() else None
        if incomplete or probe.get('gallery_version')!=version or probe.get('distance_threshold')!=meta.get('distance_threshold') or probe.get('review_sha256')!=review_sha:
            run('evaluate_multi.py','--per-pair',4)
    return meta

def publish(epochs):
    config_path=DATA/'training_config.json'
    config=json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    training=training_arguments(config)
    run('prepare_dataset.py')
    run('extract_features.py','--batch-size',8)
    if importlib.util.find_spec('torch'):
        run('train_gpu.py','--epochs',epochs,*training)
    else:
        run('train_classifier.py','--epochs',epochs,*training)
    run('build_index.py')
    finish_published_evaluation()
    progress('阶段模型已发布',images=count_images())

def top_up_batches(args,characters,initial_quota,order_digest,last_publish):
    """Keep top-up passes resumable and publish between bounded character batches."""
    path=DATA/'topup_cursor.json'
    cursor=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    if cursor.get('order_digest')!=order_digest:cursor={}
    quota=cursor.get('quota',initial_quota)
    for pass_index in range(cursor.get('pass_index',0),args.topup_passes):
        if count_images()>=args.target_images:break
        if cursor.get('pass_index')==pass_index and cursor.get('started'):
            offset=cursor['next_character']
            started_with=cursor['pass_start_images']
        else:
            rows=read_manifest(DATA/'manifest.jsonl')
            represented=len({r['character_id'] for r in rows})
            quota=max(quota*2,math.ceil(args.target_images/max(represented,1)))
            offset=0;started_with=count_images()
        cursor={'order_digest':order_digest,'pass_index':pass_index,'started':True,
                'next_character':offset,'quota':quota,'pass_start_images':started_with}
        atomic_json(path,cursor)
        for end in range(offset+args.character_batch,characters+args.character_batch,args.character_batch):
            limit=min(end,characters)
            run('collect.py','--max-characters',limit,'--character-offset',offset,
                '--per-character',quota,'--max-images',args.target_images)
            offset=limit
            cursor['next_character']=offset
            atomic_json(path,cursor)
            total=count_images()
            if total-last_publish>=args.checkpoint_images:
                publish(args.epochs);last_publish=total
            if total>=args.target_images:break
        # Mark a completed pass only after every successful batch is committed.
        cursor.update(pass_index=pass_index+1,started=False,next_character=0)
        atomic_json(path,cursor)
        if count_images()==started_with:break
    return last_publish

def main(args):
    global TARGET_IMAGES
    policy_path=DATA/'collection_policy.json'
    limit=raw_image_limit(json.loads(policy_path.read_text(encoding='utf-8')) if policy_path.exists() else None)
    if limit is not None:args.target_images=min(args.target_images,limit)
    TARGET_IMAGES=args.target_images
    initialize()
    with writer_lock('pipeline'):
        try:
            check_pause()
            if not (DATA/'scope.json').exists():raise ValueError('Import the scope list first')
            if not all_rows('characters'):
                run('fetch_bangumi_archive.py');run('import_archive.py')
            candidates=all_rows('characters')
            index_status=DATA/'name_index_status.json'
            if index_status.exists() and json.loads(index_status.read_text(encoding='utf-8')).get('complete'):
                candidates=[r for r in candidates if r.get('danbooru_tag')]
            characters=len(candidates)
            if not characters:raise ValueError('No mapped characters; run map_characters.py')
            quota=max(8,math.ceil(args.target_images/characters))
            candidates=scoped_character_order(candidates)
            order_digest=resume_collection_order([r['id'] for r in candidates],quota,args.target_images)
            cursor_path=DATA/'pipeline_cursor.json'
            cursor=json.loads(cursor_path.read_text(encoding='utf-8')) if cursor_path.exists() else {}
            offset=cursor.get('next_character',0) if cursor.get('order_digest')==order_digest else 0
            published=finish_published_evaluation()
            last_publish=published.get('source_images',0) if published else 0
            # Legacy galleries predate source_images; derive it from their bound
            # records rather than treating newly collected images as published.
            if published and not last_publish:
                feature_records=snapshot_folder('features',published.get('feature_version','legacy'))/'records.json'
                last_publish=len(json.loads(feature_records.read_text(encoding='utf-8')))
            if count_images()-last_publish>=args.checkpoint_images or (last_publish<500 and count_images()>=500):
                publish(args.epochs);last_publish=count_images()
            for end in range(offset+args.character_batch,characters+args.character_batch,args.character_batch):
                limit=min(end,characters)
                run('collect.py','--max-characters',limit,'--character-offset',offset,'--per-character',quota,'--max-images',args.target_images)
                offset=limit
                atomic_json(cursor_path,{'order_digest':order_digest,'next_character':offset,'mapped_characters':characters,'quota':quota})
                total=count_images()
                if total-last_publish>=args.checkpoint_images or (last_publish<500 and total>=500):
                    publish(args.epochs);last_publish=total
                if total>=args.target_images:break
            # Top-ups use the same bounded publication cadence as the first pass.
            last_publish=top_up_batches(args,characters,quota,order_digest,last_publish)
            if count_images()>last_publish:publish(args.epochs)
            actual=count_images()
            run('coverage_report.py')
            if actual>=args.target_images:run('package_project.py')
            progress('本轮处理完成','finished_pass',images=actual,target_images=args.target_images,
                     target_reached=actual>=args.target_images,
                     note='Image availability and unmapped characters still require coverage review.')
        except InterruptedError:
            progress('已暂停','paused',images=count_images())
            return 130
        except Exception as e:
            progress('处理失败','failed',error=str(e),images=count_images())
            raise
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--target-images',type=int,default=200000)
    p.add_argument('--character-batch',type=int,default=250);p.add_argument('--checkpoint-images',type=int,default=5000)
    p.add_argument('--epochs',type=int,default=100);p.add_argument('--topup-passes',type=int,default=8)
    a=p.parse_args()
    if min(a.target_images,a.character_batch,a.checkpoint_images,a.epochs)<=0:p.error('Counts must be positive')
    raise SystemExit(main(a))
