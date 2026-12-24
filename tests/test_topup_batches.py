import json
from types import SimpleNamespace

import pytest

from scripts import pipeline


def setup_topups(tmp_path,monkeypatch,target=100):
    monkeypatch.setattr(pipeline,'DATA',tmp_path)
    rows=[{'character_id':'seed'}]
    monkeypatch.setattr(pipeline,'read_manifest',lambda path:list(rows))
    monkeypatch.setattr(pipeline,'count_images',lambda:len(rows))
    publications=[]
    monkeypatch.setattr(pipeline,'publish',lambda epochs:publications.append(len(rows)))
    args=SimpleNamespace(target_images=target,topup_passes=1,character_batch=2,
                         checkpoint_images=3,epochs=1)
    return args,rows,publications


def test_topups_resume_failed_batch_with_same_quota_and_publish(tmp_path,monkeypatch):
    args,rows,publications=setup_topups(tmp_path,monkeypatch)
    calls=[]

    def collect(script,*argv):
        flags=dict(zip(argv[::2],argv[1::2]))
        calls.append(flags)
        if len(calls)==2:raise RuntimeError('temporary source outage')
        rows.extend([{'character_id':'new'}]*4)

    monkeypatch.setattr(pipeline,'run',collect)
    with pytest.raises(RuntimeError,match='temporary'):
        pipeline.top_up_batches(args,6,8,'order',1)
    saved=json.loads((tmp_path/'topup_cursor.json').read_text(encoding='utf-8'))
    assert saved['next_character']==2
    assert saved['pass_start_images']==1
    assert saved['started']
    assert publications==[5]
    # More represented identities would change a newly computed quota, but a
    # resume must retain the original pass's allocation and repeat failed work.
    pipeline.top_up_batches(args,6,8,'order',5)
    assert [c['--character-offset'] for c in calls]==[0,2,2,4]
    assert {c['--per-character'] for c in calls}=={100}
    assert publications==[5,9,13]
    saved=json.loads((tmp_path/'topup_cursor.json').read_text(encoding='utf-8'))
    assert saved['pass_index']==1 and not saved['started']
    assert saved['quota']==100
    # A restart between passes must double the retained quota, rather than
    # starting again from the original per-character allowance.
    args.topup_passes=2
    pipeline.top_up_batches(args,6,8,'order',13)
    assert [c['--per-character'] for c in calls[-3:]]==[200,200,200]


def test_topups_stop_at_cap_and_discard_cursor_from_other_scope(tmp_path,monkeypatch):
    args,rows,publications=setup_topups(tmp_path,monkeypatch,target=5)
    (tmp_path/'topup_cursor.json').write_text(
        json.dumps({'order_digest':'old','pass_index':50,'quota':999}),encoding='utf-8')
    offsets=[]

    def collect(script,*argv):
        flags=dict(zip(argv[::2],argv[1::2]))
        offsets.append(flags['--character-offset'])
        rows.extend([{'character_id':'new'}]*4)

    monkeypatch.setattr(pipeline,'run',collect)
    assert pipeline.top_up_batches(args,6,8,'new',1)==5
    assert offsets==[0]
    assert publications==[5]
