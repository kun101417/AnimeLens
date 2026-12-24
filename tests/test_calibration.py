import math
import json
import numpy as np
import pytest

from backend.calibration import false_accept_cap


@pytest.mark.parametrize('distances,gates',[
    ([.1]*20,[True]*20),
    (list(np.linspace(.1,.3,100)),[True]*100),
    (list(np.linspace(.1,.3,100)),[i%2==0 for i in range(100)]),
    ([.1],[True]),
    ([.1]*20,[False]*20),
])
def test_false_accept_cap_inclusive_comparison_never_exceeds_budget(distances,gates):
    threshold=false_accept_cap(distances,gates)
    accepted=sum(distance<=threshold and eligible for distance,eligible in zip(distances,gates))
    assert accepted<=math.floor(.05*len(distances))


def test_cap_is_strictly_below_first_disallowed_distance_in_float64():
    distances=np.arange(100,dtype=np.float64)/100
    cap=false_accept_cap(distances,[True]*100)
    assert cap<distances[5]
    assert np.nextafter(cap,np.inf)==distances[5]
    assert sum(distances<=cap)==5
    assert math.isinf(false_accept_cap(distances,[False]*100))


@pytest.mark.parametrize('distances,gates',[
    ([],[]),([float('nan')],[True]),([float('inf')],[True]),([.1],[True,False]),
])
def test_invalid_calibration_inputs_fail_explicitly(distances,gates):
    with pytest.raises(ValueError):false_accept_cap(distances,gates)


def test_new_unknown_validation_repairs_same_version_reports(tmp_path,monkeypatch):
    from scripts import pipeline
    monkeypatch.setattr(pipeline,'DATA',tmp_path)
    folder=tmp_path/'gallery/v1';folder.mkdir(parents=True)
    (folder.parent/'current.json').write_text(json.dumps({'version':'v1'}))
    meta={'version':'v1','feature_manifest_sha256':'features','distance_threshold':.13,
          'threshold_origin':'validation_known_95pct_no_unknown_fpr'}
    (folder/'meta.json').write_text(json.dumps(meta))
    reports=tmp_path/'reports';reports.mkdir()
    for name in ['gallery_val','gallery_test','unknown_probe','multi_probe']:
        (reports/f'{name}.json').write_text(json.dumps(dict(meta,gallery_version='v1')))
    for name in ['unknown_validation','unknown_probe','multi_probe']:
        path=tmp_path/name;path.mkdir()
        (path/'ready.json').write_text(json.dumps({'manifest_sha256':'new-validation'}))
    monkeypatch.setattr(pipeline,'snapshot_folder',lambda *args:tmp_path/'classifier')
    calls=[];monkeypatch.setattr(pipeline,'run',lambda *args:calls.append(args))
    pipeline.finish_published_evaluation()
    assert calls[:2]==[('evaluate.py','--split','val','--calibrate'),('evaluate.py','--split','test')]
    assert ('evaluate_unknown.py','--per-character',20) in calls
    assert ('evaluate_multi.py','--per-pair',4) in calls
