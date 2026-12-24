import json
from types import SimpleNamespace
import pytest
from backend.collection_policy import raw_image_limit,enforce_goal_policy
from backend.goal_controller import run_goal
from backend import jobs
from scripts import run_dataset_goal as cli,collect


def config():
    return {'raw_initial':20,'raw_cap':20,'max_phases':1,'usable_target':20,
            'role_target':1000,'completion_mode':'raw_limit'}


def test_raw_limit_finishes_after_child_even_with_zero_usable_or_roles():
    calls=[];states=[]
    def launch(budget):calls.append(budget);return 0
    result=run_goal(config(),lambda budget:{'raw_images':20,'usable_images':0,
        'usable_target_met':False,'indexed_count_target_met':False,'volume_targets_met':False},
        launch,states.append,lambda:False)
    assert result==0 and calls==[20]
    assert states[-1]['state']=='raw_limit_complete' and states[-1]['reason']=='user_raw_limit'
    assert states[-1]['goals']['usable_images']==0
    assert not any(s['state']=='pending' for s in states)


@pytest.mark.parametrize('raw,code,state',[(19,0,'needs_data'),(20,7,'failed'),(20,130,'paused')])
def test_short_supply_and_finalization_errors_are_not_success(raw,code,state):
    calls=[];states=[]
    rc=run_goal(config(),lambda budget:{'raw_images':raw},lambda budget:calls.append(budget) or code,
                states.append,lambda:False)
    assert rc!=0 and calls==[20] and states[-1]['state']==state


def test_raw_mode_resume_ignores_changed_usable_and_role_achievement():
    states=[];cfg=config()
    settings={k:v for k,v in cfg.items() if k!='max_phases'}
    previous={'settings':settings,'raw_budget':20,'phase_index':0}
    assert run_goal(cfg,lambda budget:{'raw_images':20},lambda budget:0,
                    states.append,lambda:False,previous)==0
    assert states[-1]['phase_index']==0 and states[-1]['settings']['raw_cap']==20


@pytest.mark.parametrize('policy',[{},[],{'completion_mode':'raw_limit','raw_limit':True},
                                  {'completion_mode':'raw_limit','raw_limit':0}])
def test_invalid_policy_fails_closed(policy):
    with pytest.raises(ValueError):raw_image_limit(policy)


def test_policy_overrides_old_300k_arguments_without_mutating_original():
    old=dict(config(),raw_initial=10,raw_cap=30,max_phases=4,completion_mode='usable_target')
    new=enforce_goal_policy(old,{'completion_mode':'raw_limit','raw_limit':20})
    assert new['raw_initial']==new['raw_cap']==20 and new['max_phases']==1
    assert new['completion_mode']=='raw_limit' and old['raw_cap']==30
    assert raw_image_limit(None) is None


def test_cli_persisted_policy_wins_and_low_role_count_does_not_top_up(tmp_path,monkeypatch):
    monkeypatch.setattr(cli,'DATA',tmp_path);monkeypatch.setattr(jobs,'DATA',tmp_path)
    (tmp_path/'collection_policy.json').write_text(json.dumps({'completion_mode':'raw_limit','raw_limit':20}))
    calls=[]
    def launch(command,cwd):
        budget=int(command[command.index('--target-images')+1]);calls.append(budget)
        (tmp_path/'manifest.jsonl').write_text('{}\n'*20)
        (tmp_path/'dataset_stats.json').write_text(json.dumps({'input_images':20,'accepted_images':12}))
        folder=tmp_path/'gallery/v1';folder.mkdir(parents=True)
        (folder/'meta.json').write_text(json.dumps({'characters':1}))
        (folder.parent/'current.json').write_text(json.dumps({'version':'v1'}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(cli.subprocess,'run',launch)
    args=SimpleNamespace(raw_initial=20,raw_cap=30,max_phases=4,usable_target=20,role_target=1000,
                         completion_mode='usable_target',character_batch=2,checkpoint_images=10,epochs=1)
    assert cli.main(args)==0 and calls==[20]
    state=json.loads((tmp_path/'dataset_goal_status.json').read_text())
    assert state['state']=='raw_limit_complete' and state['phase_limit']==1
    assert state['settings']['raw_cap']==20 and not state['goals']['volume_targets_met']


def test_collector_limits_parallel_batch_to_remaining_slot_and_stops_at_cap(tmp_path,monkeypatch):
    monkeypatch.setattr(collect,'DATA',tmp_path)
    for name in ['initialize','check_pause']:monkeypatch.setattr(collect,name,lambda:None)
    monkeypatch.setattr(collect,'save_enrichment',lambda row:None)
    row={'id':'a','name':'A','danbooru_tag':'a'}
    monkeypatch.setattr(collect,'all_rows',lambda table:[row])
    monkeypatch.setattr(collect,'scoped_character_order',lambda rows:rows)
    monkeypatch.setattr(collect,'WorkVerifier',lambda client:SimpleNamespace(match=lambda *args:{'status':'matched'}))
    post_calls=[];batch_sizes=[]
    def posts(*args):
        post_calls.append(args)
        return [{'id':n,'rating':'g','tag_string_character':'a','tag_string_copyright':'work',
                 'large_file_url':'https://cdn.donmai.us/test.jpg','file_ext':'jpg'} for n in range(3,11)]
    monkeypatch.setattr(collect,'SourceClient',lambda:SimpleNamespace(posts=posts))
    def downloads(client,items,workers):
        batch_sizes.append(len(items));assert workers==4
        for item in items:item[-1].write_bytes(b'image');yield item,None
    monkeypatch.setattr(collect,'download_batch',downloads)
    prior=[{'source_site':'danbooru','post_id':n,'character_id':'a','work_verification':{'status':'matched'}} for n in [1,2]]
    manifest=tmp_path/'manifest.jsonl';manifest.write_text(''.join(json.dumps(r)+'\n' for r in prior))
    (tmp_path/'collection_policy.json').write_text(json.dumps({'completion_mode':'raw_limit','raw_limit':3}))
    args=SimpleNamespace(work='',retry_unmapped=False,max_characters=None,character_offset=0,
                         per_character=100,max_images=999,max_pages=1,download_workers=4)
    collect.collect(args)
    assert batch_sizes==[1] and len(post_calls)==1
    assert len(collect.read_manifest(manifest))==3
    args.max_images=999;collect.collect(args)
    assert batch_sizes==[1] and len(post_calls)==1
    status=json.loads((tmp_path/'collection_status.json').read_text())
    assert status['images']==status['target_images']==3 and status['added_this_run']==0


@pytest.mark.parametrize('policy',[
    {'completion_mode':'usable_target','usable_target':0,'raw_initial':10,'raw_cap':20,'max_phases':2},
    {'completion_mode':'usable_target','usable_target':10,'raw_initial':30,'raw_cap':20,'max_phases':2},
    {'completion_mode':'usable_target','usable_target':10,'raw_initial':10,'raw_cap':20,'max_phases':True},
    {'completion_mode':'usable_target','usable_target':10,'raw_initial':10,'raw_cap':20,'max_phases':2,'role_target':0},
])
def test_invalid_usable_target_policy_fails_closed(policy):
    with pytest.raises(ValueError):raw_image_limit(policy)


def test_usable_target_policy_overrides_raw_limit_and_enforces_raw_cap():
    old=dict(config(),raw_initial=20,raw_cap=20,max_phases=1,usable_target=10,role_target=1000,completion_mode='raw_limit')
    policy={'completion_mode':'usable_target','usable_target':200,'raw_initial':200,'raw_cap':300,'max_phases':4,'role_target':1}
    assert raw_image_limit(policy)==300
    new=enforce_goal_policy(old,policy)
    assert new['completion_mode']=='usable_target'
    assert new['usable_target']==200 and new['raw_initial']==200 and new['raw_cap']==300
    assert new['max_phases']==4 and new['role_target']==1
    assert old['completion_mode']=='raw_limit'


def test_cli_persisted_usable_target_policy_runs_bounded_topup_with_policy_role_target(tmp_path,monkeypatch):
    monkeypatch.setattr(cli,'DATA',tmp_path);monkeypatch.setattr(jobs,'DATA',tmp_path)
    policy={'completion_mode':'usable_target','usable_target':2000,'raw_initial':2000,'raw_cap':3500,'max_phases':4,'role_target':1}
    (tmp_path/'collection_policy.json').write_text(json.dumps(policy))
    calls=[]
    def launch(command,cwd):
        budget=int(command[command.index('--target-images')+1]);calls.append(budget)
        (tmp_path/'manifest.jsonl').write_text('{}\n'*budget)
        (tmp_path/'dataset_stats.json').write_text(json.dumps({'input_images':budget,'accepted_images':int(budget*.8)}))
        folder=tmp_path/'gallery/v1';folder.mkdir(parents=True,exist_ok=True)
        (folder/'meta.json').write_text(json.dumps({'characters':5}))
        (folder.parent/'current.json').write_text(json.dumps({'version':'v1'}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(cli.subprocess,'run',launch)
    args=SimpleNamespace(raw_initial=2000,raw_cap=2000,max_phases=1,usable_target=100,role_target=1000,
                         completion_mode='raw_limit',character_batch=2,checkpoint_images=10,epochs=1)
    assert cli.main(args)==0 and calls==[2000,3000]
    state=json.loads((tmp_path/'dataset_goal_status.json').read_text())
    assert state['state']=='volume_complete' and state['goals']['usable_images']==2400
    assert state['settings']['role_target']==1 and state['settings']['raw_cap']==3500

