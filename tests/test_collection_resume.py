import hashlib
import json

from backend.collection_resume import collection_order_digest,resume_collection_cursor
from scripts import pipeline


def legacy_digest(ids,quota=19,target=200000):
    return hashlib.sha256(json.dumps(['work_round_robin_v1',ids,quota,target]).encode()).hexdigest()


def test_verified_legacy_migration_keeps_offsets_and_does_not_mutate_input():
    cursor={'order_digest':legacy_digest(['1','2']),'quota':38,'next_character':650,'pass_index':0,'started':True}
    original=dict(cursor)
    resumed=resume_collection_cursor(cursor,iter(['1','2']),19,200000)
    assert cursor==original and resumed is not cursor
    assert resumed==dict(cursor,order_digest=collection_order_digest(['1','2']))


def test_new_identity_survives_budget_and_initial_quota_change():
    cursor={'order_digest':collection_order_digest(['1','2']),'quota':38,'next_character':650}
    assert resume_collection_cursor(cursor,['1','2'],24,250000)==cursor
    assert resume_collection_cursor(cursor,['1','2'],19,200000)==cursor


def test_real_order_scope_and_unverified_legacy_parameters_invalidate_resume():
    stable={'order_digest':collection_order_digest(['1','2'])}
    for ids in [['2','1'],['1'],['1','2','3']]:
        assert resume_collection_cursor(stable,ids,19,200000)=={}
    old={'order_digest':legacy_digest(['1','2'])}
    assert resume_collection_cursor(old,['1','2'],24,250000)=={}
    assert resume_collection_cursor(None,['1','2'],19,200000)=={}


def test_pipeline_migrates_both_real_files_once_and_preserves_unknown_scope(tmp_path,monkeypatch):
    monkeypatch.setattr(pipeline,'DATA',tmp_path)
    for name in ['pipeline_cursor.json','topup_cursor.json']:
        (tmp_path/name).write_text(json.dumps({'order_digest':legacy_digest(['1','2']),
                                              'next_character':650,'quota':38}))
    digest=pipeline.resume_collection_order(['1','2'],19,200000)
    for name in ['pipeline_cursor.json','topup_cursor.json']:
        assert json.loads((tmp_path/name).read_text())=={'order_digest':digest,'next_character':650,'quota':38}
    assert pipeline.resume_collection_order(['1','2'],24,250000)==digest
    before=(tmp_path/'topup_cursor.json').read_bytes()
    assert pipeline.resume_collection_order(['2','1'],24,250000)!=digest
    assert (tmp_path/'topup_cursor.json').read_bytes()==before
