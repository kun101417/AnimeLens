import json
import os

import numpy as np
import pytest

from backend import vision


OLD='20261205-100000-1'
NEW='20261205-110000-2'


def snapshot(data,version,calibrated):
    folder=data/'gallery'/version;folder.mkdir(parents=True)
    meta={'version':version,'model':vision.CCIP_MODEL,'characters':1,
          'threshold_origin':'validation_known_95pct_no_unknown_fpr' if calibrated else 'upstream_unvalidated',
          'distance_threshold':.1 if calibrated else .178}
    (folder/'meta.json').write_text(json.dumps(meta));(folder/'references.json').write_text('[]')
    np.save(folder/'raw.npy',np.ones((1,768),dtype=np.float32))
    np.save(folder/'norm.npy',np.ones((1,768),dtype=np.float32)/np.sqrt(768))
    np.save(folder/'labels.npy',np.asarray([version]))
    return folder


def point(data,version,tick):
    path=data/'gallery/current.json';path.write_text(json.dumps({'version':version}))
    stamp=1_700_000_000_000_000_000+tick*1_000_000
    os.utime(path,ns=(stamp,stamp))


def calibrate(folder):
    meta=json.loads((folder/'meta.json').read_text());meta.update(threshold_origin='validation_known_95pct_and_unknown_fpr_cap',distance_threshold=.09)
    (folder/'meta.json').write_text(json.dumps(meta))


def test_serving_keeps_old_model_until_candidate_calibration_finishes(tmp_path,monkeypatch):
    monkeypatch.setattr(vision,'DATA',tmp_path)
    snapshot(tmp_path,OLD,True);new=snapshot(tmp_path,NEW,False);point(tmp_path,OLD,1)
    serving=vision.Gallery(require_calibrated=True);serving.load();previous=serving.raw
    point(tmp_path,NEW,2);serving.load()
    assert serving.meta['version']==OLD and serving.raw is previous
    calibrate(new);point(tmp_path,NEW,3);serving.load()
    assert serving.meta['version']==NEW and serving.meta['distance_threshold']==.09


def test_restarted_service_can_find_previous_calibrated_gallery(tmp_path,monkeypatch):
    monkeypatch.setattr(vision,'DATA',tmp_path)
    snapshot(tmp_path,OLD,True);new=snapshot(tmp_path,NEW,False);point(tmp_path,NEW,1)
    serving=vision.Gallery(require_calibrated=True);serving.load()
    assert serving.meta['version']==OLD
    calibrate(new);point(tmp_path,NEW,2);serving.load()
    assert serving.meta['version']==NEW


def test_first_build_waits_for_calibration_but_offline_evaluator_can_load(tmp_path,monkeypatch):
    monkeypatch.setattr(vision,'DATA',tmp_path)
    snapshot(tmp_path,NEW,False);point(tmp_path,NEW,1)
    with pytest.raises(vision.NotReadyError,match='校准'):vision.Gallery(require_calibrated=True).load()
    offline=vision.Gallery();offline.load()
    assert offline.meta['version']==NEW
