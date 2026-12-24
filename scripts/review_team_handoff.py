"""Check returned task artifacts without executing code or publishing a model."""
import argparse
import ast
import csv
import io
import json
import math
import statistics
from pathlib import Path,PurePosixPath
import sys
import time
import zipfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.artifacts import write_json
from backend.config import DATA
from scripts.team_gpu_experiment import validate_packet
from backend.trial_weights import validated_trial_head


def checked_members(archive):
    names=[];total=0
    for info in archive.infolist():
        name=info.filename;path=PurePosixPath(name)
        if not path.parts or path.is_absolute() or '..' in path.parts or '\\' in name or ':' in path.parts[0]:
            raise ValueError('Unsafe result entry: '+name)
        if name in names:raise ValueError('Duplicate result entry: '+name)
        total+=info.file_size
        if total>256*1024*1024:raise ValueError('Result archive exceeds inspection size limit')
        names.append(name)
    return names


def validation_score(vectors,rows,head):
    labels=[str(x) for x in head['labels']];mapping={label:i for i,label in enumerate(labels)}
    selected=[i for i,row in enumerate(rows) if row['split']=='val' and str(row['character_id']) in mapping]
    if not selected:raise ValueError('No validation queries for returned labels')
    total_loss=0.;correct=0
    for start in range(0,len(selected),256):
        indices=selected[start:start+256]
        x=np.asarray(vectors[indices],dtype=np.float32)
        x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
        logits=(np.maximum(((x-head['mean'])/head['std'])@head['w1']+head['b1'],0)@head['w2']+head['b2']).astype(np.float64)
        targets=np.asarray([mapping[str(rows[i]['character_id'])] for i in indices])
        peak=logits.max(axis=1)
        log_partition=peak+np.log(np.exp(logits-peak[:,None]).sum(axis=1))
        total_loss+=float((log_partition-logits[np.arange(len(indices)),targets]).sum())
        correct+=int((logits.argmax(axis=1)==targets).sum())
    return {'queries':len(selected),'val_loss':total_loss/len(selected),'val_accuracy':correct/len(selected)}


def review_gpu(folder,archive,names,task):
    expected={'gpu_report.json','task.json','selected/head.npz','selected/meta.json','selected/history.json'}
    if not expected.issubset(names):raise ValueError('Missing GPU report or selected model')
    if any(name not in expected and not name.startswith('trials/')
           and not (len(PurePosixPath(name).parts)==1 and PurePosixPath(name).suffix in {'.md','.txt'}) for name in names):
        raise ValueError('Unexpected GPU result files')
    validate_packet(folder)
    report=json.loads(archive.read('gpu_report.json'))
    if report['task_id']!=task['task_id'] or report.get('test_used_for_selection') is not False:
        raise ValueError('Task mismatch or test selection declaration missing')
    if report['source_feature_manifest_sha256']!=task['source_feature_manifest_sha256']:
        raise ValueError('Returned result belongs to another source snapshot')
    if report.get('source_gallery_version')!=task['source_gallery_version']:raise ValueError('Source gallery mismatch')
    # Read the grid from the sender's frozen packet rather than the main
    # branch, which may have changed since this historical task was assigned.
    frozen=ast.parse((folder/'scripts/team_gpu_experiment.py').read_text(encoding='utf-8'))
    grids=[ast.literal_eval(node.value) for node in frozen.body if isinstance(node,ast.Assign)
           and any(isinstance(target,ast.Name) and target.id=='TRIALS' for target in node.targets)]
    if len(grids)!=1:raise ValueError('Original packet trial grid is missing or ambiguous')
    expected_trials=grids[0];trials=report['trials']
    if len(trials)!=len(expected_trials) or [row['parameters'] for row in trials]!=expected_trials:
        raise ValueError('Incomplete or unexpected trial configurations')
    if any(row.get('test_used_for_selection') is not False or row.get('device')!='cuda' for row in trials):
        raise ValueError('Expected CUDA validation-only trial records')
    winner=min(trials,key=lambda row:row['best_val_loss'])
    if report['selected']!=winner:raise ValueError('Selected trial is not the validation-loss winner')
    model=json.loads(archive.read('selected/meta.json'))
    if 'seed' in winner['parameters'] and model.get('seed')!=winner['parameters']['seed']:
        raise ValueError('Selected model seed does not match assigned trial')
    source=folder/'data/features/versions/team-input'
    feature_meta=json.loads((source/'meta.json').read_text(encoding='utf-8'))
    if model['feature_manifest_sha256']!=feature_meta['manifest_sha256'] or model.get('test_used_for_training') is not False:
        raise ValueError('Selected model is not bound to exported train/validation data')
    if model.get('device')!='cuda':raise ValueError('Selected model metadata does not declare CUDA')
    raw=archive.read('selected/head.npz')
    with zipfile.ZipFile(io.BytesIO(raw)) as inner:
        if sum(info.file_size for info in inner.infolist())>128*1024*1024:raise ValueError('Selected arrays exceed size limit')
    with np.load(io.BytesIO(raw),allow_pickle=False) as weights:head=dict(weights)
    rows=json.loads((source/'records.json').read_text(encoding='utf-8'))
    expected_labels=sorted({str(row['character_id']) for row in rows if row['split']=='train'})
    if [str(x) for x in head['labels']]!=expected_labels:raise ValueError('Returned classifier labels changed')
    hidden=winner['parameters']['hidden'];classes=len(expected_labels)
    shapes={'w1':(768,hidden),'b1':(hidden,),'w2':(hidden,classes),'b2':(classes,),'mean':(768,),'std':(768,)}
    for key,shape in shapes.items():
        if head[key].shape!=shape or not np.isfinite(head[key]).all():raise ValueError('Invalid selected weights: '+key)
    if np.any(head['std']<=0):raise ValueError('Invalid normalization standard deviation')
    vectors=np.load(source/'vectors.npy',mmap_mode='r',allow_pickle=False)
    score=validation_score(vectors,rows,head)
    if abs(score['val_loss']-winner['best_val_loss'])>.002:
        raise ValueError('Exported weights do not reproduce the reported validation loss')
    if abs(score['val_accuracy']-winner['val_accuracy_at_best_loss'])>1/score['queries']+1e-8:
        raise ValueError('Exported weights do not reproduce the reported validation accuracy')
    seed_review=None
    if any('seed' in row['parameters'] for row in trials):
        if not all('seed' in row['parameters'] for row in trials):raise ValueError('Mixed seed trial definitions')
        recomputed=[]
        for index,trial in enumerate(trials):
            prefix=f'trials/models/{index}/'
            if not all(prefix+name in names for name in ['head.npz','meta.json','history.json']):
                raise ValueError('Missing per-seed model artifacts')
            metadata=json.loads(archive.read(prefix+'meta.json'))
            weights=validated_trial_head(archive.read(prefix+'head.npz'),metadata,trial['parameters'],
                                         expected_labels,feature_meta['manifest_sha256'])
            weights['labels']=np.asarray(expected_labels)
            actual=validation_score(vectors,rows,weights)
            loss=float(trial['best_val_loss']);accuracy=float(trial['val_accuracy_at_best_loss'])
            if not math.isfinite(loss) or not math.isfinite(accuracy):raise ValueError('Non-finite seed scores')
            if abs(actual['val_loss']-loss)>.002 or abs(actual['val_accuracy']-accuracy)>1/actual['queries']+1e-8:
                raise ValueError('Per-seed weights do not reproduce reported validation scores')
            recomputed.append({'parameters':trial['parameters'],'validation_recomputed':actual})
        accuracies=[row['validation_recomputed']['val_accuracy'] for row in recomputed]
        seed_review={'trials':recomputed,'accuracy_mean':statistics.fmean(accuracies),
                     'accuracy_min':min(accuracies),'accuracy_max':max(accuracies)}
    return {'role':'gpu_validation_experiment','task_id':task['task_id'],'validation_recomputed':score,
            'seed_validation':seed_review,
            'selected_parameters':winner['parameters'],'declared_gpu':model.get('gpu'),
            'source_gallery_version':task['source_gallery_version'],'automatic_publish':False,
            'note':'Checks file/data consistency and reproduced validation scores, not remote hardware attestation. Review parameters and retrain on the current main snapshot.'}


def review_office(folder,archive,names,task):
    required={'task.json','handoff/角色核对.csv','handoff/办公本报告.md'}
    if not required.issubset(names):raise ValueError('Missing office review table or report')
    tests=[]
    for name in names:
        path=PurePosixPath(name)
        if name in required:continue
        if len(path.parts)==2 and path.parts[0]=='handoff' and path.suffix in {'.csv','.md','.txt','.json'}:continue
        if len(path.parts)==2 and path.parts[0]=='tests' and path.name.startswith('team_office_') and path.suffix=='.py':
            ast.parse(archive.read(name).decode('utf-8-sig'),filename=name);tests.append(name);continue
        raise ValueError('Office result attempts to replace unexpected files: '+name)
    with (folder/'handoff/角色核对.csv').open(encoding='utf-8-sig',newline='') as stream:
        original=list(csv.DictReader(stream))
    returned=list(csv.DictReader(io.StringIO(archive.read('handoff/角色核对.csv').decode('utf-8-sig'))))
    if len(returned)!=len(original):raise ValueError('Review rows were removed or duplicated')
    editable={'result','corrected_tag','evidence_url','notes'};counts={}
    for before,after in zip(original,returned):
        if set(before)!=set(after) or any(before[key]!=after[key] for key in before if key not in editable):
            raise ValueError('Original character identifiers or candidate fields changed')
        result=after['result'].strip()
        if result not in {'','确认对应','对应错误','证据不足'}:raise ValueError('Unknown review decision')
        if result in {'确认对应','对应错误'} and not after['evidence_url'].strip().startswith('https://'):
            raise ValueError('A definitive identity decision requires a source URL')
        counts[result or '未处理']=counts.get(result or '未处理',0)+1
    return {'role':'identity_review_and_backend_tests','task_id':task['task_id'],'review_decisions':counts,
            'new_tests':tests,'tests_executed':False,'automatic_database_changes':False,
            'note':'Input columns and result structure checked; source evidence still needs central review. New code is parsed but never executed by this inspector.'}


def review(folder,result):
    folder=folder.resolve();task=json.loads((folder/'task.json').read_text(encoding='utf-8'))
    with zipfile.ZipFile(result) as archive:
        names=checked_members(archive)
        if 'task.json' not in names or json.loads(archive.read('task.json'))!=task:
            raise ValueError('Return task.json does not match the original assigned packet')
        if task['role']=='gpu_validation_experiment':return review_gpu(folder,archive,names,task)
        if task['role']=='identity_review_and_backend_tests':return review_office(folder,archive,names,task)
        raise ValueError('Unsupported task role')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--task-folder',type=Path,required=True)
    parser.add_argument('--result',type=Path,required=True);parser.add_argument('--report',type=Path)
    args=parser.parse_args();report=review(args.task_folder,args.result)
    path=args.report or DATA/'team_reviews'/time.strftime('review-%Y%m%d-%H%M%S.json')
    write_json(path,report);print(json.dumps(report,ensure_ascii=False));print(str(path))
