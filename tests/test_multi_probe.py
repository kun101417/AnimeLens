import pytest
import json

from scripts.evaluate_multi import presence_metrics,assert_disjoint,reviewed_rows


def test_presence_metrics_handle_missing_extra_and_duplicate_crops():
    rows=[{'expected_ids':['a','b'],'accepted_ids':['a','b','b']},
          {'expected_ids':['a','b'],'accepted_ids':['a','c']},
          {'expected_ids':['a','b'],'accepted_ids':[]}]
    metrics=presence_metrics(rows)
    assert metrics['identity_precision']==3/4
    assert metrics['identity_recall']==3/6
    assert metrics['exact_identity_set_rate']==1/3
    assert metrics['duplicate_accepted_crops']==1


@pytest.mark.parametrize('exclusions',[
    ({7},set(),set(),[]),
    (set(),{'www.pixiv.net/artworks/123'},set(),[]),
    (set(),set(),{'digest'},[]),
    (set(),set(),set(),[0b111]),
])
def test_multi_probe_refuses_contaminated_inputs(exclusions):
    rows=[{'post_id':7,'sha256':'digest','dhash':0,
           'original_source':'https://www.pixiv.net/artworks/123'}]
    with pytest.raises(ValueError,match='overlaps training'):
        assert_disjoint(rows,exclusions)
    assert_disjoint(rows,(set(),set(),set(),[0xffff]))


def test_unreviewed_or_ambiguous_tagged_images_do_not_enter_multi_metrics():
    rows=[{'post_id':1},{'post_id':2}]
    with pytest.raises(ValueError,match='visual review'):
        reviewed_rows(rows,{'decisions':{'1':{'include':True}}})
    assert reviewed_rows(rows,{'decisions':{'1':{'include':True},'2':{'include':False}}})==[rows[0]]


def test_review_change_rechecks_multi_report_without_recalibrating(tmp_path,monkeypatch):
    from scripts import pipeline
    monkeypatch.setattr(pipeline,'DATA',tmp_path)
    folder=tmp_path/'gallery/v1';folder.mkdir(parents=True)
    (folder.parent/'current.json').write_text(json.dumps({'version':'v1'}))
    meta={'version':'v1','feature_manifest_sha256':'features','distance_threshold':.1,
          'threshold_origin':'validation_known_95pct_no_unknown_fpr'}
    (folder/'meta.json').write_text(json.dumps(meta))
    reports=tmp_path/'reports';reports.mkdir()
    for name in ['gallery_val','gallery_test','multi_probe']:
        (reports/f'{name}.json').write_text(json.dumps(dict(meta,gallery_version='v1',review_sha256='old')))
    probe=tmp_path/'multi_probe';probe.mkdir()
    (probe/'ready.json').write_text('{}')
    (probe/'review.json').write_text('{"new_review":true}')
    monkeypatch.setattr(pipeline,'snapshot_folder',lambda *args:tmp_path/'classifier')
    calls=[];monkeypatch.setattr(pipeline,'run',lambda *args:calls.append(args))
    pipeline.finish_published_evaluation()
    assert calls==[('evaluate_multi.py','--per-pair',4)]
