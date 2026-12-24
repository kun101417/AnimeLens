"""Read-only VAL comparison; does not publish indexes, thresholds or models."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.artifacts import snapshot_folder,write_json
from backend.config import DATA
from backend.vector_index import VectorIndex
from backend.vision import Gallery,rank_features


def original_shortlist(q,x,labels,budget=64):
    order=np.argsort(x@(q/max(float(np.linalg.norm(q)),1e-9)))[::-1]
    seen=set();selected=[]
    for i in order:
        if labels[i] not in seen:
            seen.add(labels[i]);selected.append(int(i))
            if len(selected)==min(32,len(x)):break
    chosen=set(selected)
    for i in order:
        if len(selected)>=min(budget,len(x)):break
        if int(i) not in chosen:selected.append(int(i))
    return np.array(selected,dtype=np.int64)


def main(args):
    g=Gallery(require_calibrated=True,index_backend='numpy');g.load()
    folder=snapshot_folder('features',g.meta['feature_version'])
    records=json.loads((folder/'records.json').read_text(encoding='utf-8'))
    vectors=np.load(folder/'vectors.npy',mmap_mode='r',allow_pickle=False)
    val=[i for i,r in enumerate(records) if r['split']=='val']
    selected=[val[int(j)] for j in np.linspace(0,len(val)-1,min(args.queries,len(val)),dtype=int)]
    if not selected:raise ValueError('No validation queries')
    train_groups={r['group_id'] for r in records if r['split']=='train'}
    if any(records[i]['group_id'] in train_groups for i in selected):raise ValueError('Split leakage')
    indexes={};build={}
    for backend in ['faiss_flat']+(['faiss_hnsw'] if args.hnsw else []):
        start=time.perf_counter();indexes[backend]=VectorIndex(g.norm,backend)
        build[backend]=time.perf_counter()-start
    times={name:[] for name in ['original',*indexes]}
    recalls={name:[] for name in indexes};top1={name:0 for name in indexes}
    top5={name:0 for name in indexes};accepted={name:0 for name in indexes}
    full_times={name:[] for name in times};set_equal={name:0 for name in indexes}
    threshold=g.meta['distance_threshold'];margin=g.meta.get('ambiguity_margin',.01)
    def decision(ranks):
        return bool(ranks and ranks[0]['distance']<=threshold and
            (len(ranks)<2 or ranks[1]['distance']-ranks[0]['distance']>=margin))
    for i in selected[:3]:
        for index in indexes.values():index.shortlist(vectors[i],g.labels,64,32)
        rank_features(vectors[i],g.raw,g.norm,g.labels)
    for n,i in enumerate(selected):
        q=vectors[i];rows={};ranks={}
        # Rotate order to reduce systematic warm-cache timing advantage.
        names=list(times);names=names[n%len(names):]+names[:n%len(names)]
        for name in names:
            start=time.perf_counter()
            rows[name]=(original_shortlist(q,g.norm,g.labels) if name=='original' else
                        indexes[name].shortlist(q,g.labels,64,32))
            times[name].append((time.perf_counter()-start)*1000)
            start=time.perf_counter()
            ranks[name]=rank_features(q,g.raw,g.norm,g.labels,vector_index=indexes.get(name))
            full_times[name].append((time.perf_counter()-start)*1000)
        base=ranks['original'];base_rows=set(rows['original'])
        for name in indexes:
            recalls[name].append(len(base_rows&set(rows[name]))/len(base_rows))
            set_equal[name]+=base_rows==set(rows[name])
            top1[name]+=base[0]['character_id']==ranks[name][0]['character_id']
            top5[name]+=[c['character_id'] for c in base]==[c['character_id'] for c in ranks[name]]
            accepted[name]+=decision(base)==decision(ranks[name])
        if (n+1)%32==0:print(f'validation queries {n+1}/{len(selected)}',flush=True)
    def latency(values):
        return {'median_ms':float(np.median(values)),'p95_ms':float(np.percentile(values,95))}
    report={'gallery_version':g.meta['version'],'feature_manifest_sha256':g.meta['feature_manifest_sha256'],
        'gallery_images':len(g.labels),'dimension':g.norm.shape[1],'queries':len(selected),'split':'val',
        'selection':'evenly_spaced_in_immutable_validation_rows','test_used':False,
        'query_rows_sha256':hashlib.sha256(np.asarray(selected,dtype=np.int64).tobytes()).hexdigest(),
        'distance_threshold':threshold,'build_seconds':build,
        'shortlist_latency':{name:latency(t) for name,t in times.items()},
        'shortlist_plus_metric_latency':{name:latency(t) for name,t in full_times.items()},
        'comparison':{name:{'mean_candidate_recall':float(np.mean(recalls[name])),
            'same_candidate_set_queries':set_equal[name],'same_top1_queries':top1[name],
            'same_top5_queries':top5[name],'same_acceptance_queries':accepted[name]} for name in indexes},
        'caveat':'Timing excludes decoding, detector, CCIP extraction and network. HNSW is offline only. '
                 'Agreement with original ranking is not recognition accuracy. No quality or threshold selection on TEST.'}
    write_json(DATA/'reports/vector_index_benchmark.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--queries',type=int,default=256);p.add_argument('--hnsw',action='store_true')
    main(p.parse_args())
