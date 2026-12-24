import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from scripts.prepare_dataset import prepare,ambiguous_character_tags
from scripts.evaluate_multi import unindexed_identities,presence_metrics
from backend import db


@pytest.fixture(autouse=True)
def isolate_prepare_pause(monkeypatch):
    # These tests prepare temporary images independently of the live build.
    monkeypatch.setattr('scripts.prepare_dataset.check_pause',lambda:None)


def record(root,index,cid,tag,matched=True):
    path=root/f'{index}.png'
    Image.fromarray(np.random.default_rng(index).integers(0,256,(160,160,3),dtype=np.uint8)).save(path)
    return {'path':path.name,'character_id':cid,'character_tag':tag,'source_site':'danbooru',
            'work_verification':{'status':'matched' if matched else 'needs_review'},
            'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest()}


def test_shared_source_tag_is_quarantined_without_merging_or_deleting(tmp_path):
    rows=[record(tmp_path,1,'a','shared'),record(tmp_path,2,'b','shared'),record(tmp_path,3,'c','unambiguous')]
    accepted,rejected,stats=prepare(rows,tmp_path)
    assert [row['character_id'] for row in accepted]==['c']
    assert len(rejected)==2 and all('Ambiguous character tag' in row['reason'] for row in rejected)
    assert stats['ambiguous_character_tags']=={'shared':['a','b']}
    assert all((tmp_path/row['path']).exists() for row in rows)
    assert [row['character_id'] for row in rows]==['a','b','c']


def test_unverified_wrong_work_candidate_cannot_poison_valid_tag(tmp_path):
    rows=[record(tmp_path,1,'a','same'),record(tmp_path,2,'other','same',matched=False)]
    assert ambiguous_character_tags(rows)=={}
    accepted,rejected,stats=prepare(rows,tmp_path)
    assert [row['character_id'] for row in accepted]==['a']
    assert len(rejected)==1 and 'Copyright/franchise' in rejected[0]['reason']


def test_missing_multi_probe_identity_remains_in_recall_denominator():
    rows=[{'character_ids':['present','missing']}]
    assert unindexed_identities(rows,{'present':[1]})==['missing']
    metrics=presence_metrics([{'expected_ids':rows[0]['character_ids'],'accepted_ids':['present']}])
    assert metrics['identity_precision']==1 and metrics['identity_recall']==.5
    assert metrics['exact_identity_set_rate']==0


def test_identity_review_flag_survives_raw_work_match_and_blocks_canonical_links(tmp_path,monkeypatch):
    monkeypatch.setattr(db,'DATA',tmp_path);monkeypatch.setattr(db,'DB',tmp_path/'catalog.sqlite3')
    db.initialize();folder=tmp_path/'reports';folder.mkdir()
    (folder/'ambiguous_character_tags.json').write_text(json.dumps({'tags':{'shared':['a','b']}}))
    row={'id':'a','bangumi_id':1,'name':'同名角色','danbooru_tag':'shared','mapping_work_status':'matched'}
    db.save('characters',row)
    detail=db.get_character('a')
    assert detail['identity_review_required']
    assert not any('tags=shared' in item['url'] for item in db.links(detail))
    assert any('other_names_match' in item['url'] for item in db.links(detail))
    row['danbooru_tag']='correct_distinct_tag';db.save('characters',row)
    assert not db.get_character('a')['identity_review_required']
    assert any('tags=correct_distinct_tag' in item['url'] for item in db.links(db.get_character('a')))
