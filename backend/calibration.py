"""Cap a distance threshold using a separate unknown-identity validation set."""
import hashlib
import json
import math
import numpy as np


def false_accept_cap(distances,eligible,max_fpr=.05):
    values=np.asarray(distances,dtype=np.float64)
    gates=np.asarray(eligible,dtype=bool)
    if not len(values) or values.shape!=gates.shape or values.ndim!=1:
        raise ValueError('Need equally sized nonempty distance and eligibility arrays')
    if not 0<=max_fpr<1 or not np.isfinite(values).all():raise ValueError('Invalid calibration values')
    allowed=math.floor(max_fpr*len(values))
    selected=np.sort(values[gates])
    return float(np.nextafter(selected[allowed],-np.inf)) if len(selected)>allowed else float('inf')


def cap_with_unknown_validation(gallery,known_threshold):
    from .config import DATA,CCIP_MODEL,MODELS
    from .db import all_rows
    from .artifacts import snapshot_folder
    from .vision import rank_features
    from .classifier import predict
    folder=DATA/'unknown_validation'
    if not (folder/'ready.json').exists():return known_threshold,None
    ready=json.loads((folder/'ready.json').read_text(encoding='utf-8'))
    manifest=folder/'manifest.json';feature_path=folder/'features.npz'
    digest=hashlib.file_digest(manifest.open('rb'),'sha256').hexdigest()
    if digest!=ready['manifest_sha256'] or ready['feature_model']!=CCIP_MODEL:
        raise ValueError('Unknown validation metadata mismatch')
    if hashlib.file_digest(feature_path.open('rb'),'sha256').hexdigest()!=ready['features_sha256']:
        raise ValueError('Unknown validation features changed')
    for name,expected in ready['model_sha256'].items():
        if hashlib.file_digest((MODELS/(name+'.onnx')).open('rb'),'sha256').hexdigest()!=expected:
            raise ValueError('Unknown validation feature model changed; regenerate features')
    rows=json.loads(manifest.read_text(encoding='utf-8'))
    tags={r.get('danbooru_tag') for r in all_rows('characters')}
    selected=[i for i,r in enumerate(rows) if r['character_tag'] not in tags]
    if len(selected)<20:raise ValueError('Need >=20 still-unknown validation images')
    test_path=DATA/'unknown_probe/manifest.json'
    test=json.loads(test_path.read_text(encoding='utf-8')) if test_path.exists() else []
    if ({r['character_tag'] for r in rows}&{r['character_tag'] for r in test}
            or {r['post_id'] for r in rows}&{r['post_id'] for r in test}):
        raise ValueError('Unknown validation overlaps held-out unknown probe')
    training=[json.loads(line) for line in (DATA/'manifest.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    if {r['post_id'] for r in rows}&{r.get('post_id') for r in training}:
        raise ValueError('Unknown validation overlaps training manifest')
    with np.load(feature_path,allow_pickle=False) as cache:features=cache['features']
    if features.shape!=(len(rows),768) or not np.isfinite(features).all():raise ValueError('Invalid unknown validation features')
    classifier=snapshot_folder('classifier',gallery.meta.get('classifier_version','legacy'))
    with np.load(classifier/'head.npz',allow_pickle=False) as weights:head=dict(weights)
    info=json.loads((classifier/'meta.json').read_text(encoding='utf-8'))
    if info['feature_manifest_sha256']!=gallery.meta['feature_manifest_sha256']:raise ValueError('Classifier/gallery mismatch')
    probabilities=predict(features[selected],head)
    distances=[];gates=[];class_distances=[];class_gates=[]
    for i,p in zip(selected,probabilities):
        from .jobs import check_pause
        check_pause()
        ranks=rank_features(features[i],gallery.raw,gallery.norm,gallery.labels,2,vector_index=gallery.vector_index)
        distance=ranks[0]['distance']
        gap=ranks[1]['distance']-distance if len(ranks)>1 else float('inf')
        distances.append(distance);gates.append(gap>=gallery.meta.get('ambiguity_margin',.01))
        best=int(p.argmax());cid=str(head['labels'][best]);indices=gallery.by_character[cid]
        nearest=rank_features(features[i],gallery.raw[indices],gallery.norm[indices],gallery.labels[indices],1,32,True)
        class_distances.append(nearest[0]['distance']);class_gates.append(p[best]>=info['unknown_threshold'])
    threshold=min(known_threshold,false_accept_cap(distances,gates),false_accept_cap(class_distances,class_gates))
    rates=[sum(d<=threshold and gate for d,gate in zip(ds,gs))/len(selected)
           for ds,gs in [(distances,gates),(class_distances,class_gates)]]
    return threshold,{'manifest_sha256':digest,'images':len(selected),
        'identities':len({rows[i]['character_tag'] for i in selected}),'target_validation_fpr':.05,
        'gallery_validation_fpr':rates[0],'classifier_validation_fpr':rates[1],
        'known_only_threshold':known_threshold,'selected_threshold':threshold,
        'uses_heldout_test':False,'note':'Empirical validation constraint only; no guarantee on unseen identities.'}
