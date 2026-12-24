"""Supervise this finite build, resuming after transient process failures."""
import json
import subprocess
import sys
import time
import os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA,ROOT
from backend.jobs import writer_lock,check_pause
from backend.artifacts import write_json

def pause_runner():
    path=DATA/'job_status.json'
    job=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    job.update(state='paused',stage='已暂停',updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write_json(path,job)
    write_json(DATA/'runner_status.json',{'state':'paused'})

def main(arguments):
    with writer_lock('runner'):
        for attempt in range(1,6):
            try:check_pause()
            except InterruptedError:pause_runner();return 130
            print(json.dumps({'supervisor_attempt':attempt,'maximum_attempts':5}),flush=True)
            write_json(DATA/'runner_status.json',{'state':'running','attempt':attempt})
            result=subprocess.run([sys.executable,'-u',str(ROOT/'scripts/pipeline.py'),*arguments],cwd=ROOT)
            if result.returncode in {0,2}:
                write_json(DATA/'runner_status.json',{'state':'stopped','child_exit_code':result.returncode})
                return result.returncode
            if (DATA/'STOP_REQUESTED').exists():pause_runner();return 130
            if attempt==5:
                write_json(DATA/'runner_status.json',{'state':'failed','attempt':attempt,
                           'child_exit_code':result.returncode})
                return result.returncode
            delay=min(300,30*attempt)
            write_json(DATA/'runner_status.json',{'state':'retry_wait','attempt':attempt,'retry_seconds':delay})
            path=DATA/'job_status.json'
            job=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            job.update(pid=os.getpid(),state='running',stage=f'等待自动恢复（{attempt}/5）',retry_seconds=delay,
                       updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            write_json(path,job)
            for _ in range(delay):
                if (DATA/'STOP_REQUESTED').exists():pause_runner();return 130
                time.sleep(1)
        return 1

if __name__=='__main__':raise SystemExit(main(sys.argv[1:]))
