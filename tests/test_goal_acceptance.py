"""Coordinator acceptance of the GLM-5.4 scheduling contract; no processes."""
import pytest

from backend.goal_controller import run_goal


CONFIG={'raw_initial':2000,'raw_cap':5000,'max_phases':3,'usable_target':2000,'role_target':1000}


def goals(raw,usable=1600,estimate=2500,roles=True):
    return {'raw_images':raw,'usable_images':usable,'estimated_total_raw_images':estimate,
            'usable_target_met':usable>=2000,'indexed_count_target_met':roles,
            'volume_targets_met':usable>=2000 and roles}


def execute(config=None,previous=None,snapshot=None,code=0,paused=None):
    calls=[];states=[]
    config=dict(CONFIG,**(config or {}))
    def launch(budget):calls.append(budget);return code
    rc=run_goal(config,snapshot or (lambda budget:goals(budget,2400 if budget>=3000 else 1600)),
                launch,states.append,paused or (lambda:False),previous)
    return rc,calls,states


def test_topup_uses_minimum_step_and_commits_next_phase_before_restarting():
    rc,calls,states=execute()
    assert rc==0 and calls==[2000,3000]
    pending=next(state for state in states if state['state']=='pending')
    assert pending['phase_index']==1 and pending['raw_budget']==3000
    assert states[-1]['state']=='volume_complete' and states[-1]['counts_only']


def test_insufficient_source_stops_without_increasing_budget():
    rc,calls,states=execute(snapshot=lambda budget:goals(1000))
    assert rc==2 and calls==[2000]
    assert states[-1]['reason']=='available_images_below_budget'


def test_resume_reuses_budget_and_larger_phase_limit():
    settings={key:value for key,value in CONFIG.items() if key!='max_phases'}
    previous={'settings':settings,'raw_budget':3000,'phase_index':1}
    rc,calls,states=execute({'max_phases':1},previous)
    assert rc==2 and not calls and states[-1]['reason']=='phase_limit'
    rc,calls,states=execute({'max_phases':3},previous)
    assert rc==0 and calls==[3000]
    changed=dict(previous,settings=dict(settings,usable_target=9999))
    assert execute(previous=changed)[1]==[2000,3000]


def test_failure_and_user_pause_have_no_implicit_retry():
    rc,calls,states=execute(code=7)
    assert rc==7 and calls==[2000] and states[-1]['child_exit_code']==7
    checks=iter([False,True])
    rc,calls,states=execute(paused=lambda:next(checks))
    assert rc==130 and calls==[2000] and states[-1]['state']=='paused'
    assert execute(code=130)[0]==130


@pytest.mark.parametrize('config,snapshot,reason',[
    ({'raw_cap':2000},lambda budget:goals(budget),'raw_cap_reached'),
    ({},lambda budget:goals(budget,2000,2500,False),'indexed_count_shortage'),
    ({},lambda budget:goals(budget,0,None),'no_usable_estimate'),
    ({'max_phases':1},lambda budget:goals(budget),'phase_limit'),
])
def test_volume_shortages_stop_with_explicit_reason(config,snapshot,reason):
    rc,calls,states=execute(config,snapshot=snapshot)
    assert rc==2 and calls==[2000] and states[-1]['reason']==reason


@pytest.mark.parametrize('config',[{'raw_initial':True},{'max_phases':0},{'raw_cap':1000}])
def test_invalid_config_is_rejected_before_launch(config):
    with pytest.raises(ValueError):execute(config)


def test_invalid_matching_checkpoint_is_not_silently_reset():
    settings={key:value for key,value in CONFIG.items() if key!='max_phases'}
    with pytest.raises(ValueError):execute(previous={'settings':settings,'raw_budget':True,'phase_index':1})
