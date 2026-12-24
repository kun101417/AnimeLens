import json

from backend import artifacts
from backend.config import CCIP_MODEL


def test_latest_calibrated_fallback_survives_many_uncalibrated_builds(tmp_path,monkeypatch):
    monkeypatch.setattr(artifacts,'DATA',tmp_path)
    versions=['20261205-100000-1','20261205-110000-2','20261205-120000-3']
    features=[]
    for i,version in enumerate(versions):
        feature=f'versions/20261205-100000-{i+1:012x}';features.append(feature)
        path=tmp_path/'features'/feature;path.mkdir(parents=True)
        (path/'meta.json').write_text(json.dumps({'model':CCIP_MODEL}));(path/'vectors.npy').write_bytes(b'generated')
        folder=tmp_path/'gallery'/version;folder.mkdir(parents=True)
        (folder/'meta.json').write_text(json.dumps({'model':CCIP_MODEL,'version':version,'feature_version':feature,
            'threshold_origin':'validation_known_95pct_no_unknown_fpr' if i==0 else 'upstream_unvalidated'}))
        for name in ['raw.npy','norm.npy']:(folder/name).write_bytes(b'generated')
    (tmp_path/'gallery/current.json').write_text(json.dumps({'version':versions[-1]}))
    (tmp_path/'features/current.json').write_text(json.dumps({'version':features[-1]}))
    artifacts.prune_generated_arrays(keep=1)
    assert (tmp_path/'gallery'/versions[0]/'raw.npy').exists()
    assert (tmp_path/'gallery'/versions[0]/'norm.npy').exists()
    assert (tmp_path/'features'/features[0]/'vectors.npy').exists()
    assert not (tmp_path/'gallery'/versions[1]/'raw.npy').exists()
    assert not (tmp_path/'features'/features[1]/'vectors.npy').exists()
