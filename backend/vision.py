"""Local ONNX inference: anime person detection, CCIP features, learned CCIP metric."""
from functools import lru_cache
import json
import threading
import os
import re
from pathlib import Path
import numpy as np
from PIL import Image
from .config import MODELS, DATA, CCIP_MODEL
from .artifacts import snapshot_folder

def runtime_settings():
    path=DATA/'runtime.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}

class NotReadyError(RuntimeError):
    pass

@lru_cache(maxsize=3)
def session(name):
    import onnxruntime as ort
    path = MODELS / f'{name}.onnx'
    if not path.exists():
        raise NotReadyError('模型未安装，请运行 scripts/setup_models.py')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    requested=os.environ.get('ANIMELENS_PROVIDER','auto').lower()
    available=ort.get_available_providers()
    providers=['CPUExecutionProvider']
    # The tiny metric graph is faster on CPU and avoids excessive GPU synchronization.
    if requested!='cpu' and name!='metric':
        if 'CUDAExecutionProvider' in available:
            providers=['CUDAExecutionProvider','CPUExecutionProvider']
        elif 'DmlExecutionProvider' in available:
            options.enable_mem_pattern=False
            options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
            providers=[('DmlExecutionProvider',{'device_id':int(os.environ.get('ANIMELENS_DML_DEVICE',runtime_settings().get('dml_device',0)))}),'CPUExecutionProvider']
    return ort.InferenceSession(str(path), sess_options=options, providers=providers)

def provider_status():
    import onnxruntime as ort
    return {'available':ort.get_available_providers(),
            'requested':os.environ.get('ANIMELENS_PROVIDER','auto'),
            'dml_device':os.environ.get('ANIMELENS_DML_DEVICE',runtime_settings().get('dml_device',0))}

def extract(images):
    mean = np.array([.48145466,.4578275,.40821073],dtype=np.float32)[:,None,None]
    std = np.array([.26862954,.26130258,.27577711],dtype=np.float32)[:,None,None]
    batch = np.stack([(np.asarray(im.convert('RGB').resize((384,384),Image.Resampling.BILINEAR),dtype=np.float32)
                       .transpose(2,0,1)/255.-mean)/std for im in images])
    return session('ccip').run(None, {'input':batch})[0]

def nms(boxes, scores, threshold=.5):
    order = np.argsort(scores)[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        lo = np.maximum(boxes[i,:2],boxes[rest,:2])
        hi = np.minimum(boxes[i,2:],boxes[rest,2:])
        intersect = np.maximum(hi-lo,0).prod(axis=1)
        area_i = np.maximum(boxes[i,2:]-boxes[i,:2],0).prod()
        areas = np.maximum(boxes[rest,2:]-boxes[rest,:2],0).prod(axis=1)
        overlap = intersect / np.maximum(area_i+areas-intersect,1e-9)
        order = rest[overlap <= threshold]
    return keep

def detect(image, threshold=.35, secondary_threshold=None):
    w,h = image.size
    scale = min(960/w,960/h,1)
    nw,nh = max(32,int(np.ceil(w*scale/32)*32)),max(32,int(np.ceil(h*scale/32)*32))
    tensor = np.asarray(image.resize((nw,nh)),dtype=np.float32).transpose(2,0,1)[None]/255.
    out = session('detector').run(None,{'images':tensor})[0][0]
    if out.shape[0] == 5:
        out = out.T
    if out.shape[1] != 5:
        raise ValueError(f'Unexpected detector output: {out.shape}')
    floor = min(threshold, secondary_threshold) if secondary_threshold is not None else threshold
    out = out[out[:,4] >= floor]
    if not len(out):
        return []
    boxes = np.concatenate([out[:,:2]-out[:,2:4]/2,out[:,:2]+out[:,2:4]/2],axis=1)
    boxes *= np.array([w/nw,h/nh,w/nw,h/nh])
    boxes[:,[0,2]] = np.clip(boxes[:,[0,2]],0,w)
    boxes[:,[1,3]] = np.clip(boxes[:,[1,3]],0,h)
    kept = nms(boxes,out[:,4])[:20]
    primary = [i for i in kept if out[i,4] >= threshold and boxes[i,2]-boxes[i,0]>=8 and boxes[i,3]-boxes[i,1]>=8]
    results = [{'box':[int(round(v)) for v in boxes[i]], 'detection_score':float(out[i,4])} for i in primary]
    if secondary_threshold is not None and primary:
        img_area = max(w * h, 1)
        for i in kept:
            if out[i,4] >= threshold or out[i,4] < secondary_threshold:
                continue
            bw, bh = boxes[i,2]-boxes[i,0], boxes[i,3]-boxes[i,1]
            if bw < 48 or bh < 48 or (bw * bh) / img_area < 0.02:
                continue
            # Ensure low overlap with all primary boxes so we only recover distinct secondary persons
            b_i = boxes[i]
            area_i = max(bw * bh, 1.0)
            max_iou = 0.0
            for pi in primary:
                b_p = boxes[pi]
                ix = max(0.0, min(b_i[2], b_p[2]) - max(b_i[0], b_p[0]))
                iy = max(0.0, min(b_i[3], b_p[3]) - max(b_i[1], b_p[1]))
                inter = ix * iy
                area_p = max((b_p[2]-b_p[0])*(b_p[3]-b_p[1]), 1.0)
                iou = inter / max(area_i + area_p - inter, 1e-9)
                if iou > max_iou:
                    max_iou = iou
            if max_iou < 0.25:
                results.append({'box':[int(round(v)) for v in boxes[i]], 'detection_score':float(out[i,4])})
    return results

def single_crop(image):
    regions = detect(image)
    if len(regions) == 1:
        return image.crop(regions[0]['box'])
    if len(regions) > 1:
        raise ValueError('单人训练图片检测到多人，需人工标注人物区域')
    return image

def _aggregate_class_distance(values, temperature=0.02, top_n=5):
    """Smooth multi-reference soft-min over top_n closest distances (equals min when n=1)."""
    top = sorted(float(v) for v in values)[:top_n]
    m = top[0]
    if len(top) == 1:
        return max(0.0, m)
    arr = np.asarray(top, dtype=np.float64)
    return max(0.0, float(m - temperature * np.log(np.exp(-(arr - m) / temperature).sum())))


def _aggregate_ranked_candidates(idx, distances, labels, top_k):
    grouped = {}
    for i, d in zip(idx, distances):
        cid = str(labels[int(i)])
        entry = grouped.get(cid)
        df = float(d)
        ii = int(i)
        if entry is None:
            grouped[cid] = {'distances': [df], 'min_distance': df, 'reference_row': ii}
        else:
            entry['distances'].append(df)
            if df < entry['min_distance']:
                entry['min_distance'] = df
                entry['reference_row'] = ii
    ranked = [
        {
            'character_id': cid,
            'distance': _aggregate_class_distance(entry['distances']),
            'reference_row': entry['reference_row'],
        }
        for cid, entry in grouped.items()
    ]
    return sorted(ranked, key=lambda x: x['distance'])[:top_k]


def rank_features(query, raw, normalized, labels, top_k=5, shortlist=128, single_class=False, vector_index=None):
    # Two-stage retrieval avoids an O(N²) metric matrix for a 200,000-image gallery.
    qnorm = query / max(float(np.linalg.norm(query)),1e-9)
    if vector_index is not None and not single_class:
        if top_k <= 0 or not len(labels):return []
        budget = min(128, max(top_k, shortlist), len(labels))
        class_budget = min(budget, max(top_k, budget // 2))
        idx = vector_index.shortlist(query, labels, budget, class_budget)
        feats = np.concatenate([query[None],np.asarray(raw[idx])],axis=0).astype(np.float32)
        distances = session('metric').run(None,{'input':feats})[0][0,1:]
        return _aggregate_ranked_candidates(idx, distances, labels, top_k)
    scores = normalized @ qnorm
    if not len(scores) or top_k <= 0:
        return []
    # Reserve one reference per candidate character before adding extra references.
    # A popular character must not consume the whole shortlist. At most 128 refs
    # enter the quadratic learned metric, independent of gallery size.
    budget = min(128, max(top_k, shortlist), len(scores))
    if single_class:
        # Classifier refinement already supplies one class; use bounded top refs.
        idx = np.argpartition(scores,-budget)[-budget:]
        feats = np.concatenate([query[None],np.asarray(raw[idx])],axis=0).astype(np.float32)
        distances = session('metric').run(None,{'input':feats})[0][0,1:]
        best_row = int(np.argmin(distances))
        i = int(idx[best_row])
        return [{'character_id':str(labels[i]),'distance':_aggregate_class_distance(distances),'reference_row':i}]
    order = np.argsort(scores)[::-1]
    selected = []
    seen = set()
    class_budget = min(budget, max(top_k, budget // 2))
    for i in order:
        cid = str(labels[int(i)])
        if cid not in seen:
            seen.add(cid)
            selected.append(int(i))
            if len(selected) >= class_budget:
                break
    reserved = set(selected)
    for i in order:
        if len(selected) >= budget:
            break
        if int(i) not in reserved:
            selected.append(int(i))
    idx = np.asarray(selected, dtype=np.int64)
    feats = np.concatenate([query[None],np.asarray(raw[idx])],axis=0).astype(np.float32)
    distances = session('metric').run(None,{'input':feats})[0][0,1:]
    return _aggregate_ranked_candidates(idx, distances, labels, top_k)


def load_references(folder,meta):
    path=folder/'references.json'
    if path.exists():return json.loads(path.read_text(encoding='utf-8'))
    # Compatibility with already-published galleries; indices bind their rows
    # to an immutable feature snapshot, never to the current mutable manifest.
    features=snapshot_folder('features',meta.get('feature_version','legacy'))
    records_path=features/'records.json'
    index_path=folder/'feature_indices.npy'
    if not records_path.exists() or not index_path.exists():return []
    records=json.loads(records_path.read_text(encoding='utf-8'))
    indices=np.load(index_path,allow_pickle=False)
    return [{k:records[int(i)].get(k) for k in ['path','post_url','character_id','sha256']} for i in indices if records[int(i)]['split']=='train']

class Gallery:
    def __init__(self,require_calibrated=False,index_backend='auto'):
        if index_backend not in ('auto','numpy','faiss_flat'):
            raise ValueError('Serving supports exact indexes only; benchmark HNSW offline')
        self.lock = threading.Lock()
        self.version = None
        self.raw = self.norm = self.labels = None
        self.meta = {}
        self.by_character = {}
        self.char_works = {}
        self.references = []
        self.vector_index = None
        self.index_backend = index_backend
        self.require_calibrated = require_calibrated

    def load(self):
        current = DATA / 'gallery' / 'current.json'
        if not current.exists():
            raise NotReadyError('角色图片索引尚未建立。请先完成采集、数据划分与 build_index。文字检索已可使用。')
        version = current.stat().st_mtime_ns
        if version != self.version:
            config = json.loads(current.read_text(encoding='utf-8'))
            folder = current.parent / config['version']
            meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
            if self.require_calibrated and not str(meta.get('threshold_origin','')).startswith('validation_'):
                # Offline evaluators must load new candidates to calibrate them.
                # Serving keeps its previous calibrated arrays until calibration
                # updates metadata and touches the current pointer.
                if self.raw is not None:return
                for previous in sorted(current.parent.iterdir(),reverse=True):
                    if not previous.is_dir() or not re.fullmatch(r'\d{8}-\d{6}-\d+',previous.name):continue
                    try:prior=json.loads((previous/'meta.json').read_text(encoding='utf-8'))
                    except (OSError,ValueError):continue
                    if (prior.get('model')==CCIP_MODEL and str(prior.get('threshold_origin','')).startswith('validation_')
                            and all((previous/name).is_file() for name in ['raw.npy','norm.npy','labels.npy'])):
                        folder,meta=previous,prior;break
                else:raise NotReadyError('新图库正在校准，暂时没有可用的已校准版本。')
            if meta['model'] != CCIP_MODEL:
                raise NotReadyError('索引与当前模型版本不兼容')
            if not (folder/'raw.npy').exists() or not (folder/'norm.npy').exists():
                raise NotReadyError('该旧版本的向量缓存已清理，请重新建库或选择最近保留的版本')
            raw = np.load(folder/'raw.npy',mmap_mode='r',allow_pickle=False)
            norm = np.load(folder/'norm.npy',mmap_mode='r',allow_pickle=False)
            labels = np.load(folder/'labels.npy',allow_pickle=False)
            if len(raw) != len(norm) or len(labels) != len(raw) or not len(raw):
                raise NotReadyError('索引不完整，请重新建库')
            grouped = {}
            for i,cid in enumerate(labels):
                grouped.setdefault(str(cid),[]).append(i)
            by_character = {cid:np.asarray(indices,dtype=np.int64) for cid,indices in grouped.items()}
            references=load_references(folder,meta)
            from .vector_index import VectorIndex
            vector_index=VectorIndex(norm,self.index_backend)
            self.raw,self.norm,self.labels,self.meta,self.version,self.by_character = raw,norm,labels,meta,version,by_character
            self.references=references
            self.vector_index=vector_index
            try:
                from . import db as _db
                cw = {}
                with _db.connect() as _c:
                    for _cid, _wid in _c.execute('SELECT character_id, work_id FROM relations'):
                        cw.setdefault(str(_cid), set()).add(str(_wid))
                self.char_works = cw
            except Exception:
                self.char_works = {}

    def recognize(self, image, multi=True, top_k=5, method='gallery'):
        with self.lock:
            self.load()
            if multi:
                regions = detect(image, secondary_threshold=0.24)
            else:
                regions = [{'box':[0,0,*image.size], 'detection_score':None}]
            if not regions:
                return {'persons':[], 'message':'没有检测到人物，请使用清晰图片或切换为单人整图识别。'}
            from .multi_person import (
                apply_cooccurrence_rerank,
                build_isolated_crops,
                is_multi_person,
                resolve_duplicate_identities,
                select_best_crop_candidates,
            )
            multi_scene = is_multi_person(regions)
            crop_groups = build_isolated_crops(image, regions) if multi_scene else [[image.crop(r['box'])] for r in regions]
            flat_crops = [c for group in crop_groups for c in group]
            flat_features = extract(flat_crops)
            feature_groups = []
            offset = 0
            for group in crop_groups:
                feature_groups.append(flat_features[offset:offset + len(group)])
                offset += len(group)
            threshold = self.meta.get('distance_threshold',.17847511429108218)
            head=None
            info=None
            if method=='classifier':
                from .classifier import predict
                folder=snapshot_folder('classifier',self.meta.get('classifier_version','legacy'))
                path=folder/'head.npz'
                info_path=folder/'meta.json'
                if not path.exists() or not info_path.exists():
                    raise NotReadyError('分类器尚未训练，请先运行 train_classifier.py')
                info=json.loads(info_path.read_text(encoding='utf-8'))
                if info['feature_manifest_sha256']!=self.meta['feature_manifest_sha256']:
                    raise NotReadyError('分类器与当前图库的数据版本不同，请重新训练分类器')
                head=dict(np.load(path,allow_pickle=False))
                flat_probs=predict(flat_features,head)
                prob_groups=[]
                offset=0
                for group in crop_groups:
                    prob_groups.append(flat_probs[offset:offset + len(group)])
                    offset += len(group)
            persons = []
            for n,(region, feats) in enumerate(zip(regions, feature_groups)):
                unknown=False
                reason=None
                if head is None:
                    per_crop_cands = []
                    for feat in feats:
                        args=(feat,self.raw,self.norm,self.labels,max(2,top_k))
                        per_crop_cands.append(rank_features(*args,vector_index=self.vector_index)
                                              if self.vector_index is not None else rank_features(*args))
                    candidates = (select_best_crop_candidates(per_crop_cands, top_k=max(2, top_k))
                                  if multi_scene else per_crop_cands[0])
                    eff_margin = 0.003 if (candidates and candidates[0]['distance'] <= 0.010) else self.meta.get('ambiguity_margin',.01)
                    if len(candidates)>1 and candidates[1]['distance']-candidates[0]['distance']<eff_margin:
                        unknown=True;reason='similar_candidates'
                else:
                    probs_n = prob_groups[n]
                    best_by_cid = {}
                    for feat, prob in zip(feats, probs_n):
                        order=np.argsort(prob)[::-1][:top_k]
                        for k in order:
                            cid=str(head['labels'][k])
                            idx=self.by_character.get(cid,np.empty(0,dtype=np.int64))
                            if not len(idx):continue
                            ranks=rank_features(feat,self.raw[idx],self.norm[idx],self.labels[idx],1,32,True)
                            if ranks:
                                cand=ranks[0]
                                cand['classifier_score']=float(prob[k])
                                cand['reference_row']=int(idx[cand['reference_row']])
                                prev=best_by_cid.get(cid)
                                if prev is None or cand['classifier_score']>prev['classifier_score']:
                                    best_by_cid[cid]=cand
                    candidates=sorted(best_by_cid.values(),key=lambda c:(-c['classifier_score'],c['distance']))[:top_k]
                    unknown=not candidates or candidates[0]['classifier_score']<info['unknown_threshold']
                    if unknown:reason='low_classifier_score'
                if not candidates or candidates[0]['distance']>threshold:
                    unknown=True;reason='distance_exceeded'
                candidates=candidates[:top_k]
                # This threshold starts from the upstream model; it is not a calibrated probability.
                for candidate in candidates:
                    row=candidate['reference_row']
                    candidate['reference_count'] = len(self.by_character.get(str(candidate['character_id']), []))
                    if row<len(self.references):
                        candidate['reference_image']=f'/api/references/{self.meta["version"]}/{row}'
                        candidate['reference_post_url']=self.references[row].get('post_url')
                persons.append(dict(region,candidates=candidates,unknown=bool(unknown),unknown_reason=reason))
            if multi_scene:
                persons = apply_cooccurrence_rerank(
                    persons,
                    char_works=self.char_works,
                    threshold=threshold,
                    ambiguity_margin=self.meta.get('ambiguity_margin', .01),
                    classifier_threshold=(info['unknown_threshold'] if head is not None else None),
                )
                persons = resolve_duplicate_identities(
                    persons,
                    threshold=threshold,
                    classifier_threshold=(info['unknown_threshold'] if head is not None else None),
                )
            return {'persons':persons,'model':CCIP_MODEL,'threshold':threshold,
                    'threshold_origin':self.meta.get('threshold_origin','upstream_unvalidated'),
                    'method':method,'gallery_characters':self.meta['characters'],'gallery_images':len(self.labels),
                    'gallery_version':self.meta.get('version'),
                    'retrieval_index':self.vector_index.backend if self.vector_index is not None else 'numpy'}

gallery = Gallery(require_calibrated=True)
