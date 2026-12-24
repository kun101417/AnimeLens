import hashlib
import json

import numpy as np
import pytest

from scripts.export_team_packets import export_trainval
from scripts.team_gpu_experiment import validate_packet


def make_features(folder,overlap=False):
    folder.mkdir()
    rows=[{'character_id':'a','split':'train','group_id':'g1','private':'original source'},
          {'character_id':'a','split':'val','group_id':'g1' if overlap else 'g2'},
          {'character_id':'a','split':'test','group_id':'secret-test'}]
    (folder/'records.json').write_text(json.dumps(rows))
    (folder/'meta.json').write_text(json.dumps({'manifest_sha256':'original-snapshot'}))
    np.save(folder/'vectors.npy',np.arange(3*768,dtype=np.float32).reshape(3,768))


def test_export_physically_excludes_test_features_and_unneeded_source_fields(tmp_path):
    source=tmp_path/'source';make_features(source)
    packet=tmp_path/'packet';destination=packet/'data/features/versions/team-input'
    info=export_trainval(source,destination)
    assert info['source_feature_manifest_sha256']=='original-snapshot'
    assert info['test_rows_exported']==0 and info['rows']==2
    vectors=np.load(destination/'vectors.npy')
    np.testing.assert_array_equal(vectors,np.arange(3*768,dtype=np.float32).reshape(3,768)[:2])
    rows=json.loads((destination/'records.json').read_text())
    assert {row['split'] for row in rows}=={'train','val'}
    assert all('private' not in row for row in rows)
    checks={p.relative_to(packet).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in destination.iterdir()}
    (packet/'task.json').write_text(json.dumps({'input_sha256':checks}))
    validate_packet(packet)
    (destination/'records.json').write_text('[]')
    with pytest.raises(ValueError,match='input changed'):validate_packet(packet)


def test_export_rejects_leaking_groups(tmp_path):
    source=tmp_path/'source';make_features(source,overlap=True)
    with pytest.raises(ValueError,match='groups'):export_trainval(source,tmp_path/'output')
