"""Wire the GLM goal controller to the existing supervised build and local state."""
import argparse
import json
import io
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA,ROOT
from backend.artifacts import write_json
from backend.dataset_goals import dataset_goal_status
from backend.goal_controller import run_goal
from backend.collection_policy import enforce_goal_policy
from backend.jobs import writer_lock


def read_json(path,default):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def snapshot(budget,usable_target,role_target):
    manifest=DATA/'manifest.jsonl'
    with manifest.open(encoding='utf-8') if manifest.exists() else io.StringIO('') as stream:
        raw=sum(bool(line.strip()) for line in stream)
    stats=read_json(DATA/'dataset_stats.json',{})
    pointer=read_json(DATA/'gallery/current.json',{})
    meta=read_json(DATA/'gallery'/pointer['version']/'meta.json',{}) if pointer.get('version') else {}
    return dataset_goal_status(raw,stats,meta.get('characters',0),budget,usable_target,role_target)


def main(args):
    path=DATA/'dataset_goal_status.json'
    with writer_lock('dataset_goal'):
        previous=read_json(path,{})
        config={name:getattr(args,name) for name in ['raw_initial','raw_cap','max_phases','usable_target','role_target']}
        config['completion_mode']=getattr(args,'completion_mode','usable_target')
        config=enforce_goal_policy(config,read_json(DATA/'collection_policy.json',None))
        def save(record):
            record=dict(record,pid=os.getpid(),phase_limit=config['max_phases'],
                        updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            write_json(path,record);print(json.dumps(record,ensure_ascii=False),flush=True)
        def launch(budget):
            command=[sys.executable,'-u',str(ROOT/'scripts/run_pipeline.py'),'--target-images',str(budget),
                     '--character-batch',str(args.character_batch),'--checkpoint-images',str(args.checkpoint_images),
                     '--epochs',str(args.epochs)]
            return subprocess.run(command,cwd=ROOT).returncode
        try:
            return run_goal(config,lambda budget:snapshot(budget,config['usable_target'],config['role_target']),
                            launch,save,lambda:(DATA/'STOP_REQUESTED').exists(),previous)
        except (Exception,KeyboardInterrupt) as error:
            if isinstance(error,KeyboardInterrupt):(DATA/'STOP_REQUESTED').write_text('pause',encoding='utf-8')
            paused=(DATA/'STOP_REQUESTED').exists()
            save(dict(read_json(path,{}),state='pause_requested' if paused else 'failed',
                      error=type(error).__name__+': '+str(error),counts_only=True))
            return 130 if paused else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name,default in [('raw_initial',200000),('raw_cap',300000),('max_phases',4),('usable_target',200000),
                         ('role_target',1),('character_batch',50),('checkpoint_images',1000),('epochs',100)]:
        parser.add_argument('--'+name.replace('_','-'),type=int,default=default)
    parser.add_argument('--completion-mode',choices=['raw_limit','usable_target'],default='usable_target')
    args=parser.parse_args()
    if min(args.character_batch,args.checkpoint_images,args.epochs)<=0:parser.error('Build counts must be positive')
    raise SystemExit(main(args))
