"""Bounded cold/warm head comparison on frozen TRAIN/VAL; never deploys a model."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.artifacts import snapshot_folder,write_json
from backend.config import DATA,ROOT,CCIP_MODEL
from backend.transfer_learning import validate_transfer_source


def main(args):
    source_meta=json.loads((DATA/'gallery'/args.source_gallery/'meta.json').read_text(encoding='utf-8'))
    source=snapshot_folder('classifier',source_meta['classifier_version'])
    source_features=snapshot_folder('features',source_meta['feature_version'])
    current=snapshot_folder('features')
    records=json.loads((current/'records.json').read_text(encoding='utf-8'))
    current_meta=json.loads((current/'meta.json').read_text(encoding='utf-8'))
    guard=validate_transfer_source(json.loads((source/'meta.json').read_text(encoding='utf-8')),
        json.loads((source_features/'meta.json').read_text(encoding='utf-8')),
        json.loads((source_features/'records.json').read_text(encoding='utf-8')),records,CCIP_MODEL)
    output=DATA/'experiments'/('transfer-'+time.strftime('%Y%m%d-%H%M%S')+f'-{os.getpid()}')
    results={}
    for mode in ['cold','warm']:
        target=output/mode;features=target/'features';features.mkdir(parents=True)
        for name in ['records.json','meta.json','vectors.npy']:
            try:os.link(current/name,features/name)
            except OSError:shutil.copy2(current/name,features/name)
        environment=os.environ.copy();environment['ANIMELENS_DATA']=str(target)
        command=[sys.executable,'-u',str(ROOT/'scripts/train_gpu.py'),'--epochs',str(args.epochs),
                 '--hidden','256','--learning-rate','.0005','--batch-size','256','--seed','42']
        if mode=='warm':command.extend(['--warm-start',str(source),'--warm-start-features',str(source_features)])
        start=time.perf_counter()
        with (target/'training.log').open('w',encoding='utf-8') as stream:
            subprocess.run(command,cwd=ROOT,env=environment,stdout=stream,stderr=subprocess.STDOUT,check=True)
        elapsed=time.perf_counter()-start
        version=json.loads((target/'classifier/current.json').read_text(encoding='utf-8'))['version']
        info=json.loads((target/'classifier'/version/'meta.json').read_text(encoding='utf-8'))
        results[mode]={'seconds':elapsed,'epochs':info['epochs'],'best_val_loss':info['best_val_loss'],
            'best_val_accuracy':info['best_val_accuracy'],'train_images':info['train_images'],
            'val_images':info['val_images'],'device':info['device'],'gpu':info['gpu'],
            'transfer_learning':info['transfer_learning'],'classifier_folder':str(target/'classifier'/version)}
        print(mode,json.dumps(results[mode],ensure_ascii=False),flush=True)
    report={'source_gallery_version':args.source_gallery,'source_manifest_sha256':guard['source_manifest_sha256'],
        'current_feature_manifest_sha256':current_meta['manifest_sha256'],'guard':guard,
        'results':results,'test_used':False,'published':False,
        'caveat':'Comparison of bounded additional training at fixed seed42; prior checkpoint training cost excluded. '
                 'Warm training retains its initial checkpoint unless VAL loss improves. No claim about all datasets or TEST accuracy.'}
    write_json(output/'comparison.json',report)
    write_json(DATA/'reports/transfer_learning_benchmark.json',report)
    print('report',output/'comparison.json',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-gallery',required=True)
    p.add_argument('--epochs',type=int,default=10)
    args=p.parse_args()
    if not 1<=args.epochs<=60:p.error('--epochs must be in 1..60')
    main(args)
