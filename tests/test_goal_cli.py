import json
from types import SimpleNamespace

import pytest

from backend import jobs
from scripts import run_dataset_goal as cli


def setup_cli(tmp_path,monkeypatch):
    monkeypatch.setattr(cli,'DATA',tmp_path);monkeypatch.setattr(jobs,'DATA',tmp_path)
    args=SimpleNamespace(raw_initial=2000,raw_cap=5000,max_phases=3,usable_target=2000,
                         role_target=1000,character_batch=2,checkpoint_images=10,epochs=1)
    return args


def test_real_files_and_supervisor_arguments_follow_two_phases(tmp_path,monkeypatch):
    args=setup_cli(tmp_path,monkeypatch);calls=[]
    def launch(command,cwd):
        budget=int(command[command.index('--target-images')+1]);calls.append(budget)
        (tmp_path/'manifest.jsonl').write_text('{}\n'*budget)
        (tmp_path/'dataset_stats.json').write_text(json.dumps({'input_images':budget,'accepted_images':int(budget*.8)}))
        gallery=tmp_path/'gallery/v1';gallery.mkdir(parents=True,exist_ok=True)
        (gallery.parent/'current.json').write_text(json.dumps({'version':'v1'}))
        (gallery/'meta.json').write_text(json.dumps({'characters':1000}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(cli.subprocess,'run',launch)
    assert cli.main(args)==0 and calls==[2000,3000]
    state=json.loads((tmp_path/'dataset_goal_status.json').read_text())
    assert state['state']=='volume_complete' and state['goals']['usable_images']==2400
    assert state['phase_index']==1


@pytest.mark.parametrize('exit_code,expected_state',[(7,'failed'),(130,'paused')])
def test_child_error_is_preserved_without_overwriting_job_status(tmp_path,monkeypatch,exit_code,expected_state):
    args=setup_cli(tmp_path,monkeypatch)
    job={'state':'failed','error':'actual source error'}
    (tmp_path/'job_status.json').write_text(json.dumps(job))
    monkeypatch.setattr(cli.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(returncode=exit_code))
    assert cli.main(args)==exit_code
    assert json.loads((tmp_path/'job_status.json').read_text())==job
    assert json.loads((tmp_path/'dataset_goal_status.json').read_text())['state']==expected_state
