import json

import pytest
from scripts import pipeline


@pytest.mark.parametrize('gpu',[True,False])
def test_validated_parameters_reach_training_cli_on_both_backends(tmp_path,monkeypatch,gpu):
    (tmp_path/'training_config.json').write_text(json.dumps({'hidden':256,'learning_rate':.0005,'source':'validation'}))
    calls=[]
    monkeypatch.setattr(pipeline,'DATA',tmp_path)
    monkeypatch.setattr(pipeline.importlib.util,'find_spec',lambda name:object() if gpu else None)
    monkeypatch.setattr(pipeline,'run',lambda *args:calls.append(args))
    monkeypatch.setattr(pipeline,'finish_published_evaluation',lambda:None)
    monkeypatch.setattr(pipeline,'progress',lambda *args,**kwargs:None)
    monkeypatch.setattr(pipeline,'count_images',lambda:100)
    pipeline.publish(60)
    trainer='train_gpu.py' if gpu else 'train_classifier.py'
    assert (trainer,'--epochs',60,'--hidden',256,'--learning-rate',.0005) in calls
    assert calls[-1]==('build_index.py',)


def test_no_config_keeps_original_training_parameters(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(pipeline,'DATA',tmp_path)
    monkeypatch.setattr(pipeline.importlib.util,'find_spec',lambda name:object())
    monkeypatch.setattr(pipeline,'run',lambda *args:calls.append(args))
    monkeypatch.setattr(pipeline,'finish_published_evaluation',lambda:None)
    monkeypatch.setattr(pipeline,'progress',lambda *args,**kwargs:None)
    monkeypatch.setattr(pipeline,'count_images',lambda:100)
    pipeline.publish(60)
    assert ('train_gpu.py','--epochs',60,'--hidden',128,'--learning-rate',.001) in calls


@pytest.mark.parametrize('config',[
    [],{'hidden':-5},{'hidden':'abc'},{'hidden':None},{'hidden':True},
    {'learning_rate':0},{'learning_rate':-1},{'learning_rate':float('inf')},
    {'learning_rate':float('nan')},{'learning_rate':True},
])
def test_invalid_config_stops_before_any_cleaning_or_training(tmp_path,monkeypatch,config):
    (tmp_path/'training_config.json').write_text(json.dumps(config))
    calls=[]
    monkeypatch.setattr(pipeline,'DATA',tmp_path)
    monkeypatch.setattr(pipeline,'run',lambda *args:calls.append(args))
    with pytest.raises(ValueError):pipeline.publish(60)
    assert calls==[]
