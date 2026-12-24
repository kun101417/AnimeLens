"""Publish a versioned gallery using TRAIN split only; atomically switch readers."""
from pathlib import Path
import json
import os
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA,CCIP_MODEL
from backend.artifacts import snapshot_folder,snapshot_version,prune_generated_arrays
from backend.jobs import check_pause,locked_stage

@locked_stage
def main():
    check_pause()
    features=snapshot_folder('features')
    records=json.loads((features/'records.json').read_text(encoding='utf-8'))
    info=json.loads((features/'meta.json').read_text(encoding='utf-8'))
    if info['model']!=CCIP_MODEL:raise ValueError('Incompatible feature model')
    if info['rows']!=len(records):raise ValueError('Incomplete features')
    indices=[i for i,r in enumerate(records) if r['split']=='train']
    if not indices:raise ValueError('Training gallery is empty')
    vectors=np.load(features/'vectors.npy',mmap_mode='r',allow_pickle=False)
    version=time.strftime('%Y%m%d-%H%M%S')+f'-{os.getpid()}'
    gallery=DATA/'gallery';folder=gallery/version;folder.mkdir(parents=True)
    raw=np.lib.format.open_memmap(folder/'raw.npy',mode='w+',dtype='float32',shape=(len(indices),768))
    norm=np.lib.format.open_memmap(folder/'norm.npy',mode='w+',dtype='float32',shape=(len(indices),768))
    for start in range(0,len(indices),512):
        check_pause()
        chunk=np.asarray(vectors[indices[start:start+512]])
        raw[start:start+len(chunk)]=chunk
        norm[start:start+len(chunk)]=chunk/np.maximum(np.linalg.norm(chunk,axis=1,keepdims=True),1e-9)
    raw.flush();norm.flush()
    labels=np.asarray([str(records[i]['character_id']) for i in indices])
    np.save(folder/'labels.npy',labels,allow_pickle=False)
    np.save(folder/'feature_indices.npy',np.asarray(indices),allow_pickle=False)
    references=[{key:records[i].get(key) for key in ['path','post_url','character_id','sha256']} for i in indices]
    (folder/'references.json').write_text(json.dumps(references,ensure_ascii=False),encoding='utf-8')
    meta={'model':CCIP_MODEL,'characters':len(set(labels)),'images':len(indices),'split':'train',
          'distance_threshold':.17847511429108218,'threshold_origin':'upstream_unvalidated',
          'feature_manifest_sha256':info['manifest_sha256'],'version':version,
          'feature_version':snapshot_version('features',features)}
    meta['source_images']=info.get('source_images',len(records))
    if 'sample_quality' in info:meta['sample_quality']=info['sample_quality']
    classifier=snapshot_folder('classifier')
    classifier_info=classifier/'meta.json'
    if classifier_info.exists() and (classifier/'head.npz').exists():
        trained=json.loads(classifier_info.read_text(encoding='utf-8'))
        if trained['feature_manifest_sha256']==info['manifest_sha256']:
            meta['classifier_version']=snapshot_version('classifier',classifier)
    (folder/'meta.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    check_pause()
    temp=gallery/'current.tmp'
    temp.write_text(json.dumps({'version':version}),encoding='utf-8')
    os.replace(temp,gallery/'current.json')
    print(json.dumps(meta,ensure_ascii=False))
    print(json.dumps({'cache_retention':prune_generated_arrays(keep=5)}))

if __name__=='__main__':main()
