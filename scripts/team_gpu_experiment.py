"""Run isolated train/validation trials; never load or score held-out test data."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT,DATA
from backend.artifacts import snapshot_folder,write_json
from backend.jobs import writer_lock,check_pause

TRIALS=[{'hidden':128,'learning_rate':.001},
        {'hidden':256,'learning_rate':.001},
        {'hidden':256,'learning_rate':.0005}]


def validate_packet(root):
    task=json.loads((root/'task.json').read_text(encoding='utf-8'))
    for relative,expected in task['input_sha256'].items():
        path=(root/relative).resolve()
        if not path.is_relative_to(root.resolve()):raise ValueError('Input outside task folder')
        if hashlib.file_digest(path.open('rb'),'sha256').hexdigest()!=expected:
            raise ValueError('Task input changed: '+relative)
    folder=root/'data/features/versions/team-input'
    rows=json.loads((folder/'records.json').read_text(encoding='utf-8'))
    if not rows or any(row['split'] not in {'train','val'} for row in rows):
        raise ValueError('GPU packet must contain train/validation rows only')
    groups={split:{row['group_id'] for row in rows if row['split']==split} for split in ['train','val']}
    if not all(groups.values()) or groups['train'] & groups['val']:raise ValueError('Split groups overlap or are empty')
    vectors=np.load(folder/'vectors.npy',mmap_mode='r',allow_pickle=False)
    if vectors.shape!=(len(rows),768):raise ValueError('Feature shape mismatch')
    return task


def main(epochs=60,allow_cpu=False):
    import torch
    task=validate_packet(ROOT)
    if DATA!=(ROOT/'data').resolve():raise ValueError('Run inside the isolated packet with its default data folder')
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError('CUDA unavailable: report the driver/device error; GPU task must not silently use CPU')
    if torch.cuda.is_available():
        probe=torch.ones((16,16),device='cuda');_=probe@probe;torch.cuda.synchronize()
    with writer_lock('team_experiments'):
        folder=DATA/'team_trials';folder.mkdir(exist_ok=True)
        summary=[]
        for index,parameters in enumerate(TRIALS):
            check_pause()
            result_path=folder/f'trial-{index}.json'
            cached=json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else {}
            if (cached.get('task_id')==task['task_id'] and cached.get('epochs_budget')==epochs
                    and cached.get('parameters')==parameters and (allow_cpu or cached.get('device')=='cuda')
                    and (DATA/cached.get('classifier_version','missing')/'head.npz').exists()):
                summary.append(cached);continue
            command=[sys.executable,'-u',str(ROOT/'scripts/train_gpu.py'),'--epochs',str(epochs),
                     '--hidden',str(parameters['hidden']),'--learning-rate',str(parameters['learning_rate'])]
            if 'seed' in parameters:command.extend(['--seed',str(parameters['seed'])])
            with (folder/f'trial-{index}.log').open('w',encoding='utf-8') as output:
                subprocess.run(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,check=True)
            trained=snapshot_folder('classifier')
            meta=json.loads((trained/'meta.json').read_text(encoding='utf-8'))
            if meta['device']!='cuda' and not allow_cpu:raise RuntimeError('Trial did not use CUDA')
            history=json.loads((trained/'history.json').read_text(encoding='utf-8'))
            best=min(history,key=lambda row:row['val_loss'])
            record={'task_id':task['task_id'],'parameters':parameters,'epochs_budget':epochs,
                    'classifier_version':trained.relative_to(DATA).as_posix(),
                    'best_val_loss':best['val_loss'],'val_accuracy_at_best_loss':best['val_accuracy'],
                    'device':meta['device'],'gpu':meta['gpu'],'trainer':meta['trainer'],
                    'source_feature_manifest_sha256':task['source_feature_manifest_sha256'],
                    'test_used_for_selection':False}
            write_json(result_path,record);summary.append(record)
            print(json.dumps(record,ensure_ascii=False),flush=True)
        winner=min(summary,key=lambda row:row['best_val_loss'])
        report={'task_id':task['task_id'],'trials':summary,'selected':winner,
                'selection_rule':'minimum validation cross entropy; test features are absent',
                'source_gallery_version':task['source_gallery_version'],
                'source_feature_manifest_sha256':task['source_feature_manifest_sha256'],
                'test_used_for_selection':False,
                'integration':'Review parameters centrally; do not replace the live classifier with this historical-snapshot candidate.'}
        output=ROOT/'handoff';output.mkdir(exist_ok=True)
        write_json(output/'gpu_report.json',report)
        target=output/'GPU实验结果.zip';temporary=output/'GPU实验结果.tmp.zip'
        selected=DATA/winner['classifier_version']
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as archive:
            archive.write(output/'gpu_report.json','gpu_report.json')
            archive.write(ROOT/'task.json','task.json')
            for name in ['head.npz','meta.json','history.json']:archive.write(selected/name,'selected/'+name)
            for index,trial in enumerate(summary):
                if 'seed' in trial['parameters']:
                    for name in ['head.npz','meta.json','history.json']:
                        archive.write(DATA/trial['classifier_version']/name,f'trials/models/{index}/'+name)
            for path in sorted(folder.glob('trial-*')):archive.write(path,'trials/'+path.name)
        temporary.replace(target);print(str(target),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=60)
    parser.add_argument('--allow-cpu',action='store_true',help='Local smoke tests only; not the assigned GPU experiment')
    args=parser.parse_args()
    if args.epochs<1:parser.error('Epoch budget must be positive')
    main(args.epochs,args.allow_cpu)
