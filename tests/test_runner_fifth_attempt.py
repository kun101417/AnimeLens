"""Regression suggested by WorkBuddy GLM-5.4, verified without live jobs."""
from contextlib import nullcontext
import json
from types import SimpleNamespace

from scripts import run_pipeline as runner


def test_fifth_failure_marks_failed_and_preserves_child_error(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'DATA', tmp_path)
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'check_pause', lambda: None)
    monkeypatch.setattr(runner, 'writer_lock', lambda name: nullcontext())
    monkeypatch.setattr(runner.time, 'sleep', lambda seconds: None)
    calls = []

    def fail_child(command, cwd):
        calls.append(command)
        # Each child writes its real failure before returning to the supervisor.
        runner.write_json(tmp_path/'job_status.json',
                          {'state': 'failed', 'stage': 'collect.py', 'error': 'source unavailable'})
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(runner.subprocess, 'run', fail_child)
    assert runner.main(['--target-images', '200000']) == 7
    assert len(calls) == 5
    status = json.loads((tmp_path/'runner_status.json').read_text(encoding='utf-8'))
    assert status == {'state': 'failed', 'attempt': 5, 'child_exit_code': 7}
    job = json.loads((tmp_path/'job_status.json').read_text(encoding='utf-8'))
    assert job == {'state': 'failed', 'stage': 'collect.py', 'error': 'source unavailable'}
