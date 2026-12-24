"""Export isolated GPU train/validation and office review packets; no account state."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT,DATA,CCIP_MODEL
from backend.artifacts import write_json,snapshot_folder
from backend.db import all_rows,get_character


def sha(path):return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()


def export_trainval(source,destination):
    rows=json.loads((source/'records.json').read_text(encoding='utf-8'))
    selected=[i for i,row in enumerate(rows) if row['split'] in {'train','val'}]
    compact=[{key:rows[i][key] for key in ['character_id','split','group_id']} for i in selected]
    train={row['group_id'] for row in compact if row['split']=='train'}
    validation={row['group_id'] for row in compact if row['split']=='val'}
    if not train or not validation or train & validation:raise ValueError('Invalid train/validation groups')
    original=np.load(source/'vectors.npy',mmap_mode='r',allow_pickle=False)
    if original.shape!=(len(rows),768):raise ValueError('Feature rows mismatch')
    destination.mkdir(parents=True,exist_ok=False)
    exported=np.lib.format.open_memmap(destination/'vectors.npy',mode='w+',dtype='float32',shape=(len(selected),768))
    for start in range(0,len(selected),512):exported[start:start+512]=original[selected[start:start+512]]
    exported.flush();del exported
    write_json(destination/'records.json',compact)
    source_meta=json.loads((source/'meta.json').read_text(encoding='utf-8'))
    meta={'model':CCIP_MODEL,'rows':len(compact),'dimension':768,
          'manifest_sha256':sha(destination/'records.json'),
          'source_feature_manifest_sha256':source_meta['manifest_sha256'],'test_rows_exported':0}
    write_json(destination/'meta.json',meta)
    return meta


def copy_file(relative,folder):
    target=folder/relative;target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ROOT/relative,target)


def command(path,lines):
    path.write_bytes(('@echo off\r\nchcp 65001 >nul\r\ncd /d "%~dp0"\r\n'+lines+'\r\npause\r\n').encode('utf-8'))


def environment_command(requirements,torch=False):
    lines='if not exist ".venv\\Scripts\\python.exe" py -3.13 -m venv .venv\r\n'
    lines+='if not exist ".venv\\Scripts\\python.exe" (echo 请先安装 64 位 Python 3.13 & pause & exit /b 1)\r\n'
    lines+=f'".venv\\Scripts\\python.exe" -m pip install -r "{requirements}"\r\nif errorlevel 1 exit /b 1'
    if torch:lines+='\r\n".venv\\Scripts\\python.exe" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128'
    return lines


def archive_packet(folder,target):
    temporary=target.with_suffix('.tmp.zip')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        for path in sorted(folder.rglob('*')):
            if path.is_file():archive.write(path,folder.name+'/'+path.relative_to(folder).as_posix())
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip():raise ValueError('Packet CRC verification failed')
    temporary.replace(target)
    return {'path':str(target),'bytes':target.stat().st_size,'sha256':sha(target)}


def main():
    stamp=time.strftime('%Y%m%d-%H%M%S')
    output=ROOT/'dist'/('协作包-'+stamp);output.mkdir(parents=True,exist_ok=False)
    gpu=output/'AnimeLens-GPU';gpu.mkdir()
    version=json.loads((DATA/'gallery/current.json').read_text(encoding='utf-8'))['version']
    gallery=json.loads((DATA/'gallery'/version/'meta.json').read_text(encoding='utf-8'))
    features=snapshot_folder('features',gallery['feature_version'])
    feature_folder=gpu/'data/features/versions/team-input'
    feature_meta=export_trainval(features,feature_folder)
    write_json(gpu/'data/features/current.json',{'version':'versions/team-input'})
    needed=['backend/config.py','backend/classifier.py','backend/artifacts.py','backend/jobs.py',
            'scripts/train_gpu.py','scripts/team_gpu_experiment.py']
    for relative in needed:copy_file(relative,gpu)
    (gpu/'requirements-team-gpu.txt').write_text('numpy==2.5.5\n',encoding='utf-8')
    shutil.copyfile(ROOT/'docs/协作任务_5060.md',gpu/'任务说明.md')
    (gpu/'AGENTS.md').write_text('先读任务说明.md和task.json。仅在独立包内执行训练对比；输入特征、划分、backend与scripts只读。只向handoff写入交付。不访问或修改主工程。测试集不在包内，不另行获取测试集选参数。\n',encoding='utf-8')
    task={'task_id':'gpu-'+stamp,'role':'gpu_validation_experiment','source_gallery_version':version,
          'source_feature_manifest_sha256':feature_meta['source_feature_manifest_sha256'],
          'rows':feature_meta['rows'],'test_rows_exported':0,
          'input_sha256':{p.relative_to(gpu).as_posix():sha(p) for p in feature_folder.iterdir() if p.is_file()}}
    write_json(gpu/'task.json',task)
    command(gpu/'准备环境.cmd',environment_command('requirements-team-gpu.txt',torch=True))
    command(gpu/'开始训练.cmd','".venv\\Scripts\\python.exe" -u scripts\\team_gpu_experiment.py --epochs 60')
    office=output/'AnimeLens-Office';office.mkdir()
    for directory in ['backend','scripts','tests','frontend']:
        for path in (ROOT/directory).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix not in {'.pyc','.mjs'}:
                copy_file(path.relative_to(ROOT).as_posix(),office)
    for relative in ['requirements.txt','requirements-dev.txt','pytest.ini']:copy_file(relative,office)
    shutil.copyfile(ROOT/'docs/协作任务_办公本.md',office/'任务说明.md')
    (office/'AGENTS.md').write_text('先读任务说明.md。backend、scripts、frontend与既有tests只读；可新增tests/team_office_*.py，修改handoff/角色核对.csv的结果列，向handoff写报告和日志。不启动采集、训练或网站，不修改主数据库。\n',encoding='utf-8')
    handoff=office/'handoff';handoff.mkdir()
    selected=[row for row in all_rows('characters') if row.get('danbooru_tag') and row.get('mapping_work_status')!='matched'][:100]
    fields=['character_id','name_cn','name_jp','works','candidate_tag','bangumi_url','candidate_wiki_url',
            'result','corrected_tag','evidence_url','notes']
    with (handoff/'角色核对.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in selected:
            detail=get_character(row['id']);tag=row['danbooru_tag']
            writer.writerow({'character_id':row['id'],'name_cn':row.get('name_cn',''),'name_jp':row['name'],
                'works':' / '.join(work['title'] for work in detail['works']),'candidate_tag':tag,
                'bangumi_url':f'https://bgm.tv/character/{row["bangumi_id"]}',
                'candidate_wiki_url':'https://danbooru.donmai.us/wiki_pages/'+__import__('urllib.parse',fromlist=['quote']).quote(tag,safe='')})
    write_json(office/'task.json',{'task_id':'office-'+stamp,'role':'identity_review_and_backend_tests',
                                  'review_rows':len(selected),'source_gallery_version':version})
    command(office/'准备环境.cmd',environment_command('requirements-dev.txt'))
    command(office/'运行测试.cmd','".venv\\Scripts\\python.exe" -m pytest -q > "handoff\\测试日志.txt" 2>&1\r\nset "TEAM_TEST_EXIT=%errorlevel%"\r\ntype "handoff\\测试日志.txt"\r\necho Test exit code: %TEAM_TEST_EXIT%')
    command(office/'打包回传.cmd','".venv\\Scripts\\python.exe" scripts\\team_office_handoff.py')
    results=[archive_packet(gpu,output/'AnimeLens-5060训练包.zip'),
             archive_packet(office,output/'AnimeLens-办公本核对包.zip')]
    shutil.copyfile(ROOT/'docs/三人协作开始说明.md',output/'先读-三人协作说明.md')
    write_json(output/'包校验.json',{'source_gallery_version':version,'packages':results})
    print(json.dumps({'folder':str(output),'packages':results,'gpu_rows':feature_meta['rows'],
                      'test_rows_exported':0,'review_rows':len(selected)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
