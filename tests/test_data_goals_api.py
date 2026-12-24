import json
import threading
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend import app as server,db


def test_status_separates_raw_budget_clean_samples_and_indexed_count(tmp_path,monkeypatch):
    monkeypatch.setattr(server,'DATA',tmp_path);monkeypatch.setattr(db,'DATA',tmp_path)
    monkeypatch.setattr(db,'DB',tmp_path/'catalog.sqlite3')
    monkeypatch.setattr(server,'MODELS',tmp_path/'models')
    monkeypatch.setattr(server,'snapshot_folder',lambda *args:tmp_path/'classifier')
    monkeypatch.setattr(server,'provider_status',lambda:{'available':['CPUExecutionProvider']})
    gallery=SimpleNamespace(lock=threading.Lock(),load=lambda:None,labels=[str(i) for i in range(1200)],
        meta={'characters':1200,'version':'v1','feature_manifest_sha256':'f1','distance_threshold':.1})
    monkeypatch.setattr(server,'gallery',gallery)
    for name,value in {
        'collection_status.json':{'images':10000,'target_images':200000,'state':'running'},
        'dataset_stats.json':{'input_images':8000,'accepted_images':6000},
        'job_status.json':{'target_images':200000,'state':'running'},
    }.items():(tmp_path/name).write_text(json.dumps(value))
    with TestClient(server.app) as client:
        response=client.get('/api/status');assert response.status_code==200
        goals=response.json()['data_goals']
    assert goals['raw_images']==10000 and goals['processed_raw_images']==8000
    assert goals['usable_images']==6000 and goals['pending_raw_images']==2000
    assert goals['indexed_count_target_met'] and not goals['usable_target_met']
    assert not goals['volume_targets_met'] and goals['counts_only']
    assert goals['estimated_total_raw_images']==266667 and goals['raw_budget_may_be_insufficient']
