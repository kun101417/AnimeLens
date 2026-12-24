import csv
import hashlib
import io
import json
import math
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from scripts.export_team_packets import export_trainval
from scripts.review_team_handoff import review,checked_members
from scripts.team_gpu_experiment import TRIALS


def csv_text(rows):
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return stream.getvalue()


def office_result(tmp_path,change_input=False,no_evidence=False):
    folder=tmp_path/'office';(folder/'handoff').mkdir(parents=True)
    task={'task_id':'office-test','role':'identity_review_and_backend_tests'}
    (folder/'task.json').write_text(json.dumps(task))
    rows=[{'character_id':'a','candidate_tag':'candidate_a','result':'','corrected_tag':'','evidence_url':'','notes':''},
          {'character_id':'b','candidate_tag':'candidate_b','result':'','corrected_tag':'','evidence_url':'','notes':''}]
    (folder/'handoff/角色核对.csv').write_text(csv_text(rows),encoding='utf-8-sig')
    rows[0].update(result='确认对应',evidence_url='' if no_evidence else 'https://danbooru.donmai.us/wiki_pages/candidate_a')
    if change_input:rows[0]['character_id']='another'
    result=tmp_path/'office.zip'
    with zipfile.ZipFile(result,'w') as archive:
        archive.writestr('task.json',json.dumps(task));archive.writestr('handoff/角色核对.csv',csv_text(rows))
        archive.writestr('handoff/办公本报告.md','One reviewed, one remaining.')
        archive.writestr('tests/team_office_not_executed.py','raise RuntimeError("Inspection must not execute returned code")')
    return folder,result


def test_office_partial_review_is_checked_without_running_returned_code(tmp_path):
    folder,result=office_result(tmp_path)
    report=review(folder,result)
    assert report['review_decisions']=={'确认对应':1,'未处理':1}
    assert not report['tests_executed'] and not report['automatic_database_changes']
    assert report['new_tests']==['tests/team_office_not_executed.py']


@pytest.mark.parametrize('change_input,no_evidence',[(True,False),(False,True)])
def test_office_rejects_changed_identifiers_or_unsupported_decisions(tmp_path,change_input,no_evidence):
    folder,result=office_result(tmp_path,change_input,no_evidence)
    with pytest.raises(ValueError):review(folder,result)


@pytest.mark.parametrize('names',[
    ['../escape'],['C:/absolute'],['handoff\\wrong'],['same','same'],[''],
])
def test_return_archive_paths_are_checked_without_extraction(names):
    archive=SimpleNamespace(infolist=lambda:[SimpleNamespace(filename=name,file_size=0) for name in names])
    with pytest.raises(ValueError):checked_members(archive)


def gpu_result(tmp_path,wrong_loss=False):
    folder=tmp_path/'gpu';folder.mkdir();source=tmp_path/'source';source.mkdir()
    (folder/'scripts').mkdir()
    (folder/'scripts/team_gpu_experiment.py').write_text('TRIALS = '+repr(TRIALS))
    rows=[{'character_id':cid,'split':split,'group_id':cid+split} for split in ['train','val'] for cid in ['a','b']]
    (source/'records.json').write_text(json.dumps(rows));(source/'meta.json').write_text(json.dumps({'manifest_sha256':'source'}))
    np.save(source/'vectors.npy',np.ones((4,768),dtype=np.float32))
    features=folder/'data/features/versions/team-input';meta=export_trainval(source,features)
    task={'task_id':'gpu-test','role':'gpu_validation_experiment','source_feature_manifest_sha256':'source',
          'source_gallery_version':'source-gallery','input_sha256':{
              p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in features.iterdir()}}
    (folder/'task.json').write_text(json.dumps(task))
    trials=[{'parameters':parameters,'best_val_loss':(.1 if wrong_loss else math.log(2))+i,
             'val_accuracy_at_best_loss':.5,'device':'cuda','test_used_for_selection':False} for i,parameters in enumerate(TRIALS)]
    report={'task_id':'gpu-test','source_feature_manifest_sha256':'source','source_gallery_version':'source-gallery',
            'test_used_for_selection':False,'trials':trials,'selected':trials[0]}
    weights={'labels':np.asarray(['a','b']),'mean':np.zeros(768,dtype=np.float32),'std':np.ones(768,dtype=np.float32),
             'w1':np.zeros((768,128),dtype=np.float32),'b1':np.zeros(128,dtype=np.float32),
             'w2':np.zeros((128,2),dtype=np.float32),'b2':np.zeros(2,dtype=np.float32)}
    buffer=io.BytesIO();np.savez(buffer,**weights)
    result=tmp_path/'gpu.zip'
    with zipfile.ZipFile(result,'w') as archive:
        archive.writestr('task.json',json.dumps(task));archive.writestr('gpu_report.json',json.dumps(report))
        archive.writestr('selected/meta.json',json.dumps({'feature_manifest_sha256':meta['manifest_sha256'],
                            'test_used_for_training':False,'device':'cuda','gpu':'synthetic test fixture; no hardware claim'}))
        archive.writestr('selected/head.npz',buffer.getvalue());archive.writestr('selected/history.json','[]')
    return folder,result


def test_gpu_validation_is_recomputed_from_returned_weights(tmp_path):
    folder,result=gpu_result(tmp_path)
    report=review(folder,result)
    assert report['validation_recomputed']['val_loss']==pytest.approx(math.log(2))
    assert report['validation_recomputed']['val_accuracy']==.5
    assert not report['automatic_publish']


def test_gpu_falsely_reported_score_is_rejected(tmp_path):
    folder,result=gpu_result(tmp_path,wrong_loss=True)
    with pytest.raises(ValueError,match='validation loss'):review(folder,result)


def seeded_gpu_result(tmp_path):
    folder,result=gpu_result(tmp_path)
    grid=[dict(p,seed=17+i) for i,p in enumerate(TRIALS)]
    (folder/'scripts/team_gpu_experiment.py').write_text('TRIALS = '+repr(grid))
    with zipfile.ZipFile(result) as z:files={name:z.read(name) for name in z.namelist()}
    report=json.loads(files['gpu_report.json'])
    base_meta=json.loads(files['selected/meta.json'])
    for i,(row,parameters) in enumerate(zip(report['trials'],grid)):
        row.update(parameters=parameters,best_val_loss=math.log(2))
        hidden=parameters['hidden']
        weights={'labels':np.asarray(['a','b']),'mean':np.zeros(768,dtype=np.float32),
                 'std':np.ones(768,dtype=np.float32),'w1':np.zeros((768,hidden),dtype=np.float32),
                 'b1':np.zeros(hidden,dtype=np.float32),'w2':np.zeros((hidden,2),dtype=np.float32),
                 'b2':np.zeros(2,dtype=np.float32)}
        buffer=io.BytesIO();np.savez(buffer,**weights)
        prefix=f'trials/models/{i}/'
        files[prefix+'head.npz']=buffer.getvalue()
        files[prefix+'meta.json']=json.dumps(dict(base_meta,seed=parameters['seed'])).encode()
        files[prefix+'history.json']=b'[]'
    report['selected']=report['trials'][0]
    files['gpu_report.json']=json.dumps(report).encode()
    files['selected/meta.json']=json.dumps(dict(base_meta,seed=17)).encode()
    with zipfile.ZipFile(result,'w') as z:
        for name,value in files.items():z.writestr(name,value)
    return folder,result,files


@pytest.mark.parametrize('reported_seed,valid',[(17,True),(42,False)])
def test_assigned_seed_is_checked_against_selected_model_metadata(tmp_path,reported_seed,valid):
    folder,result,files=seeded_gpu_result(tmp_path)
    meta=json.loads(files['selected/meta.json']);meta['seed']=reported_seed
    files['selected/meta.json']=json.dumps(meta).encode()
    with zipfile.ZipFile(result,'w') as z:
        for name,value in files.items():z.writestr(name,value)
    if valid:
        report=review(folder,result)
        assert report['validation_recomputed']['val_accuracy']==.5
        assert len(report['seed_validation']['trials'])==3
        assert report['seed_validation']['accuracy_mean']==.5
    else:
        with pytest.raises(ValueError,match='seed'):review(folder,result)


@pytest.mark.parametrize('damage',['missing','wrong_seed','wrong_logits','bad_std'])
def test_non_selected_seed_artifacts_are_really_checked(tmp_path,damage):
    folder,result,files=seeded_gpu_result(tmp_path)
    prefix='trials/models/2/'
    if damage=='missing':del files[prefix+'head.npz']
    elif damage=='wrong_seed':
        meta=json.loads(files[prefix+'meta.json']);meta['seed']=999
        files[prefix+'meta.json']=json.dumps(meta).encode()
    else:
        with np.load(io.BytesIO(files[prefix+'head.npz']),allow_pickle=False) as z:weights=dict(z)
        if damage=='wrong_logits':weights['b2'][0]=8
        else:weights['std'][0]=0
        buffer=io.BytesIO();np.savez(buffer,**weights);files[prefix+'head.npz']=buffer.getvalue()
    with zipfile.ZipFile(result,'w') as z:
        for name,value in files.items():z.writestr(name,value)
    with pytest.raises(ValueError):review(folder,result)
