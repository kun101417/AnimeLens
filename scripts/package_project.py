"""Package source, a consistent catalog snapshot and the current runnable baseline."""
from pathlib import Path
import json
import sqlite3
import sys
import tempfile
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT,DATA,DB
from backend.artifacts import snapshot_folder,snapshot_version
from backend.jobs import locked_stage

@locked_stage
def main():
    out=ROOT/'dist';out.mkdir(exist_ok=True)
    target=out/'AnimeLens-项目工程.zip'
    # Capture the append-only manifest without repairing a writer's partial tail.
    manifest=[]
    lines=(DATA/'manifest.jsonl').read_text(encoding='utf-8').splitlines()
    for i,line in enumerate(lines):
        if not line.strip():continue
        try:manifest.append(json.loads(line))
        except json.JSONDecodeError:
            if i!=len(lines)-1:raise
    current=DATA/'gallery/current.json'
    gallery_pointer=json.loads(current.read_text(encoding='utf-8')) if current.exists() else None
    gallery_folder=current.parent/gallery_pointer['version'] if gallery_pointer else None
    gallery_meta=json.loads((gallery_folder/'meta.json').read_text(encoding='utf-8')) if gallery_folder else {}
    features=snapshot_folder('features',gallery_meta.get('feature_version','legacy'))
    classifier=snapshot_folder('classifier',gallery_meta.get('classifier_version','legacy'))
    files=[]
    for directory in ['backend','frontend','scripts','tests','docs']:
        files.extend(p for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    files.extend(p for p in ROOT.iterdir() if p.is_file() and (p.suffix in {'.md','.txt','.cmd','.yaml'} or p.name in {'Dockerfile','.dockerignore','.gitignore','pytest.ini'}))
    data_files=['scope.json','source_page.html','work_overrides.json','catalog_report.json','work_review.json',
                'splits.jsonl','split_registry.json','dataset_stats.json','quarantine.json','runtime.json','training_config.json']
    data_files+=['franchise_names.json','name_index_status.json','pipeline_cursor.json','topup_cursor.json','collection_policy.json']
    files.extend(DATA/name for name in data_files if (DATA/name).exists())
    if (DATA/'danbooru_names.sqlite3').exists():files.append(DATA/'danbooru_names.sqlite3')
    for directory in ['models','examples','reports','unknown_probe','multi_probe','unknown_validation']:
        files.extend(p for p in (DATA/directory).rglob('*') if p.is_file())
    files.extend(p for p in classifier.rglob('*') if p.is_file())
    for name in ['meta.json','records.json','vectors.npy','rejected.json']:
        path=features/name
        if path.exists():files.append(path)
    if gallery_folder:files.extend(p for p in gallery_folder.rglob('*') if p.is_file())
    files.extend(DATA/r['path'] for r in manifest)
    with tempfile.TemporaryDirectory(prefix='animelens-package-') as temp:
        backup=Path(temp)/'animelens.sqlite3'
        source=sqlite3.connect(DB);dest=sqlite3.connect(backup);source.backup(dest);dest.close();source.close()
        with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for p in sorted(set(files)):
                if p.is_file():z.write(p,'AnimeLens/'+p.relative_to(ROOT).as_posix())
            z.write(backup,'AnimeLens/data/animelens.sqlite3')
            z.writestr('AnimeLens/data/manifest.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in manifest))
            z.writestr('AnimeLens/data/features/current.json',json.dumps({'version':snapshot_version('features',features)}))
            z.writestr('AnimeLens/data/classifier/current.json',json.dumps({'version':snapshot_version('classifier',classifier)}))
            if gallery_pointer:z.writestr('AnimeLens/data/gallery/current.json',json.dumps(gallery_pointer))
            job_path=DATA/'job_status.json'
            budget=json.loads(job_path.read_text(encoding='utf-8')).get('target_images',200000) if job_path.exists() else 200000
            snapshot_status={'state':'finished_pass' if len(manifest)>=budget else 'paused',
                'stage':'工程数据快照','images':len(manifest),'target_images':budget,
                'target_reached':len(manifest)>=budget,'note':'工程包不会自动启动采集；图片数量与角色识别覆盖需分别核对。'}
            z.writestr('AnimeLens/data/job_status.json',json.dumps(snapshot_status,ensure_ascii=False))
            z.writestr('AnimeLens/data/collection_status.json',json.dumps({
                'images':len(manifest),'characters_with_images':len({r['character_id'] for r in manifest}),
                'target_images':budget,'state':snapshot_status['state']},ensure_ascii=False))
            z.writestr('AnimeLens/工程快照说明.txt',f'本包包含可运行工程、角色资料库、模型权重和当前图片。原始图 {len(manifest)} 张，已发布图库 {gallery_meta.get("characters",0)} 位角色。\n原始采集数量、有效样本数与可识别角色数分别统计；不代表所有建档角色均可靠识别。后续建设日志与大型依赖下载未打包。\n')
        with zipfile.ZipFile(target) as z:
            if z.testzip() is not None:raise ValueError('Package integrity check failed')
            count=len(z.infolist())
    print(json.dumps({'path':str(target),'files':count,'bytes':target.stat().st_size},ensure_ascii=False))

if __name__=='__main__':main()
