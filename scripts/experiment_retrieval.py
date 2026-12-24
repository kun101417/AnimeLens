"""Compare bounded retrieval budgets on validation only, without publishing policy."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.artifacts import snapshot_folder,write_json
from backend.jobs import check_pause,writer_lock
from backend.vision import Gallery,rank_features


def validation_indices(rows,limit,seed):
    selected=[i for i,row in enumerate(rows) if row['split']=='val']
    groups={row['group_id'] for row in rows if row['split']=='train'}
    if any(rows[i]['group_id'] in groups for i in selected):raise ValueError('Training/validation group leakage')
    if limit and len(selected)>limit:
        selected=sorted(np.random.default_rng(seed).choice(selected,size=limit,replace=False).tolist())
    if not selected:raise ValueError('No validation queries')
    return selected


def main(limit,shortlists,seed):
    with writer_lock('retrieval_experiment'):
        gallery=Gallery();gallery.load()
        features=snapshot_folder('features',gallery.meta.get('feature_version','legacy'))
        rows=json.loads((features/'records.json').read_text(encoding='utf-8'))
        vectors=np.load(features/'vectors.npy',mmap_mode='r',allow_pickle=False)
        selected=validation_indices(rows,limit,seed)
        results=[]
        for budget in shortlists:
            correct=top5=0;times=[]
            for i in selected:
                check_pause();started=time.perf_counter()
                candidates=rank_features(vectors[i],gallery.raw,gallery.norm,gallery.labels,5,budget)
                times.append((time.perf_counter()-started)*1000)
                truth=str(rows[i]['character_id'])
                correct+=bool(candidates) and candidates[0]['character_id']==truth
                top5+=any(item['character_id']==truth for item in candidates)
            result={'shortlist':budget,'queries':len(selected),'top1':correct/len(selected),
                    'top5':top5/len(selected),'mean_rank_ms':float(np.mean(times)),
                    'p95_rank_ms':float(np.percentile(times,95))}
            results.append(result);print(json.dumps(result),flush=True)
        report={'gallery_version':gallery.meta['version'],'feature_manifest_sha256':gallery.meta['feature_manifest_sha256'],
                'selection_split':'val','test_used_for_selection':False,'publishes_policy':False,'seed':seed,
                'full_validation':len(selected)==sum(row['split']=='val' for row in rows),
                'selected_indices_sha256':hashlib.sha256(json.dumps(selected).encode()).hexdigest(),
                'results':results,'winner':max(results,key=lambda row:(row['top1'],row['top5'],-row['shortlist'])),
                'caveat':'Ranking-only validation experiment. No threshold selection or claim about held-out performance; timings exclude decode/detection/features.'}
        folder=DATA/'experiments';folder.mkdir(exist_ok=True)
        path=folder/(time.strftime('retrieval-%Y%m%d-%H%M%S')+'.json')
        write_json(path,report);print(str(path),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int,default=512)
    parser.add_argument('--shortlists',type=int,nargs='+',default=[64,96,128]);parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.limit<0 or any(not 5<=n<=128 for n in args.shortlists):parser.error('Nonnegative limit and shortlist budgets in 5..128 required')
    main(args.limit,args.shortlists,args.seed)
