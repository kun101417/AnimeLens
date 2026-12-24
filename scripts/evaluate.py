"""Separate val calibration and held-out test evaluation; no train/query overlap."""
import argparse
import json
import hashlib
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.vision import Gallery,rank_features
from backend.classifier import predict
from backend.artifacts import snapshot_folder,write_json
from backend.jobs import locked_stage
from backend.calibration import cap_with_unknown_validation

def classification_metrics(truth,predictions):
    if not truth:raise ValueError('No evaluable queries')
    top1=sum(t==p[0] for t,p in zip(truth,predictions))/len(truth)
    top5=sum(t in p[:5] for t,p in zip(truth,predictions))/len(truth)
    per_class={}
    for label in sorted(set(truth)):
        tp=sum(t==label and p[0]==label for t,p in zip(truth,predictions))
        fp=sum(t!=label and p[0]==label for t,p in zip(truth,predictions))
        fn=sum(t==label and p[0]!=label for t,p in zip(truth,predictions))
        per_class[label]={'support':sum(t==label for t in truth),'f1':2*tp/max(2*tp+fp+fn,1)}
    return {'queries':len(truth),'classes':len(per_class),'top1':top1,'top5':top5,
            'macro_f1':float(np.mean([r['f1'] for r in per_class.values()])), 'per_class':per_class}


def support_metrics(truth,predictions,accepted,reference_counts):
    """Stratify existing queries by TRAIN support, without changing selection."""
    if not len(truth)==len(predictions)==len(accepted):raise ValueError('Query arrays have different lengths')
    cohorts={}
    for label,prediction,ok in zip(truth,predictions,accepted):
        count=reference_counts.get(str(label),0)
        name='no_train' if count==0 else '1-2' if count<3 else '3-7' if count<8 else '8-15' if count<16 else '16+'
        cohort=cohorts.setdefault(name,{'truth':[],'predictions':[],'accepted':[]})
        cohort['truth'].append(str(label));cohort['predictions'].append(prediction);cohort['accepted'].append(ok)
    result={}
    for name in ['no_train','1-2','3-7','8-15','16+']:
        if name not in cohorts:continue
        values=cohorts[name];labels=values['truth'];ranks=values['predictions'];flags=values['accepted']
        n=len(labels);confirmed=sum(bool(flag) for flag in flags)
        correct=sum(bool(flag) and bool(rank) and label==rank[0] for label,rank,flag in zip(labels,ranks,flags))
        result[name]={'queries':n,'query_classes':len(set(labels)),
            'top1':sum(bool(rank) and label==rank[0] for label,rank in zip(labels,ranks))/n,
            'top5':sum(label in rank[:5] for label,rank in zip(labels,ranks))/n,
            'accepted_queries':confirmed,'accept_rate':confirmed/n,
            'accepted_top1_accuracy':correct/confirmed if confirmed else None}
    return result

@locked_stage
def main(args):
    gallery=Gallery();gallery.load()
    features=snapshot_folder('features',gallery.meta.get('feature_version','legacy'))
    rows=json.loads((features/'records.json').read_text(encoding='utf-8'))
    vectors=np.load(features/'vectors.npy',mmap_mode='r',allow_pickle=False)
    truth=[];pred=[];known_dist=[];unknown_dist=[];times=[];evidence=[]
    selected=[i for i,r in enumerate(rows) if r['split']==args.split]
    per_character=getattr(args,'stratified_per_character',None)
    if per_character is not None:
        if per_character<1 or args.limit:
            raise ValueError('Use a positive per-character sample without --limit')
        by_class={}
        for i in selected:by_class.setdefault(str(rows[i]['character_id']),[]).append(i)
        selected=[]
        for cid in sorted(by_class):
            ordered=sorted(by_class[cid],key=lambda i:hashlib.sha256(
                (str(rows[i]['group_id'])+'|quality-eval-v1').encode()).digest())
            selected.extend(ordered[:per_character])
    if args.limit:selected=selected[:args.limit]
    train_groups={r['group_id'] for r in rows if r['split']=='train'}
    if any(rows[i]['group_id'] in train_groups for i in selected):raise ValueError('Split leakage detected')
    head=None
    classifier_info={}
    if args.method=='classifier':
        classifier_folder=snapshot_folder('classifier',gallery.meta.get('classifier_version','legacy'))
        head=dict(np.load(classifier_folder/'head.npz',allow_pickle=False))
        classifier_info=json.loads((classifier_folder/'meta.json').read_text(encoding='utf-8'))
    gallery_labels=set(str(x) for x in gallery.labels)
    missing=[]
    for i in selected:
        row=rows[i];cid=row['character_id'];start=time.perf_counter()
        if head is not None:
            p=predict(vectors[i:i+1],head)[0]
            ranking=[str(head['labels'][j]) for j in np.argsort(p)[::-1][:5]]
            indices=gallery.by_character.get(ranking[0],np.empty(0,dtype=np.int64))
            nearest=rank_features(vectors[i],gallery.raw[indices],gallery.norm[indices],gallery.labels[indices],1,32,True)
            evidence.append((nearest[0]['distance'] if nearest else float('inf'),None,float(p.max())))
        else:
            candidates=rank_features(vectors[i],gallery.raw,gallery.norm,gallery.labels,vector_index=gallery.vector_index)
            ranking=[c['character_id'] for c in candidates]
            d=candidates[0]['distance']
            (known_dist if cid in gallery_labels else unknown_dist).append(d)
            gap=candidates[1]['distance']-d if len(candidates)>1 else float('inf')
            evidence.append((d,gap,None))
        times.append(time.perf_counter()-start)
        truth.append(cid);pred.append(ranking)
        if cid not in gallery_labels:missing.append(cid)
    report=classification_metrics(truth,pred)
    report.update(split=args.split,method=args.method,mean_query_ms=float(np.mean(times)*1000),
        p95_query_ms=float(np.percentile(times,95)*1000),gallery_characters=len(gallery_labels),
        gallery_images=len(gallery.labels),unrepresented_query_characters=sorted(set(missing)),
        feature_manifest_sha256=gallery.meta['feature_manifest_sha256'],gallery_version=gallery.meta['version'],
        caveat='Small collected subset only; not evidence of coverage or accuracy across all 800 works. Timing excludes image decoding, detection, and feature extraction.')
    # A known-only validation set cannot measure open-set false accepts.
    if per_character is not None:report['evaluation_sampling']={'strategy':'deterministic_stratified_by_character','max_per_character':per_character,'full_split_queries':sum(r['split']==args.split for r in rows)}
    report['open_set_evaluation']='see_separate_versioned_unknown_probe_report; known-only queries do not estimate false accepts'
    threshold=gallery.meta['distance_threshold']
    if args.calibrate:
        if args.split!='val' or args.method!='gallery':raise ValueError('Calibrate only gallery validation queries')
        if not known_dist:raise ValueError('No known validation queries')
        threshold=float(np.quantile(known_dist,.95))
        threshold,unknown_validation=cap_with_unknown_validation(gallery,threshold)
        current=json.loads((DATA/'gallery/current.json').read_text(encoding='utf-8'))
        meta_path=DATA/'gallery'/current['version']/'meta.json'
        meta=json.loads(meta_path.read_text(encoding='utf-8'))
        meta.update(distance_threshold=threshold,threshold_origin='validation_known_95pct_no_unknown_fpr')
        if unknown_validation:
            meta.update(threshold_origin='validation_known_95pct_and_unknown_fpr_cap',
                        unknown_validation_sha256=unknown_validation['manifest_sha256'],
                        unknown_calibration=unknown_validation)
            report['unknown_calibration']=unknown_validation
        else:
            meta.pop('unknown_validation_sha256',None)
            meta.pop('unknown_calibration',None)
        write_json(meta_path,meta)
        # Reload the API's gallery when the threshold metadata changes.
        (DATA/'gallery/current.json').touch()
        report['calibrated_threshold']=threshold
    report['distance_threshold']=threshold
    accepted=[d<=threshold and (gap>=gallery.meta.get('ambiguity_margin',.01) if gap is not None
                else score>=classifier_info['unknown_threshold']) for d,gap,score in evidence]
    accepted_count=sum(accepted)
    report['acceptance']={'accepted_queries':accepted_count,'rejected_queries':len(accepted)-accepted_count,
        'accept_rate':accepted_count/len(accepted),
        'accepted_top1_accuracy':sum(a and t==p[0] for a,t,p in zip(accepted,truth,pred))/accepted_count if accepted_count else None,
        'note':'Known-query acceptance only. Rejecting queries changes coverage; this is not open-set accuracy.'}
    report['train_reference_support']=support_metrics(truth,pred,accepted,Counter(str(label) for label in gallery.labels))
    reports=DATA/'reports';reports.mkdir(exist_ok=True)
    write_json(reports/f'{args.method}_{args.split}.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='per_class'},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['val','test'],default='test')
    p.add_argument('--method',choices=['gallery','classifier'],default='gallery');p.add_argument('--limit',type=int)
    p.add_argument('--stratified-per-character',type=int,default=None)
    p.add_argument('--calibrate',action='store_true');main(p.parse_args())
