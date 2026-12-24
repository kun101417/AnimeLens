"""CUDA/CPU PyTorch neural-head training. Export weights for the same NumPy inference API."""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA,CCIP_MODEL
from backend.classifier import normalize_features,predict
from backend.artifacts import snapshot_folder,publish_classifier
from backend.jobs import check_pause,locked_stage


def feature_statistics(vectors,indices,chunk_size=8192):
    """Bounded-memory train-only statistics over normalized frozen features."""
    total=np.zeros(vectors.shape[1],dtype=np.float64)
    squares=np.zeros_like(total)
    count=0
    for start in range(0,len(indices),chunk_size):
        check_pause()
        chunk=normalize_features(np.asarray(vectors[indices[start:start+chunk_size]],dtype=np.float32))
        total+=chunk.sum(axis=0,dtype=np.float64)
        squares+=np.square(chunk,dtype=np.float64).sum(axis=0)
        count+=len(chunk)
    if not count:raise ValueError('No training features')
    mean=total/count
    std=np.sqrt(np.maximum(squares/count-mean**2,0))
    return mean.astype(np.float32),np.maximum(std,.01).astype(np.float32)


class FeatureRows:
    """DataLoader-compatible rows; keep the source mmap instead of full copies."""
    def __init__(self,vectors,indices,targets,mean,std):
        self.vectors,self.indices,self.targets=vectors,indices,targets
        self.mean,self.std=mean,std

    def __len__(self):return len(self.indices)

    def __getitem__(self,index):
        x=np.asarray(self.vectors[self.indices[index]],dtype=np.float32)
        x=x/max(float(np.linalg.norm(x)),1e-9)
        return (x-self.mean)/self.std,int(self.targets[index])

@locked_stage
def main(args):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Training device:',torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU',flush=True)
    folder=snapshot_folder('features')
    rows=json.loads((folder/'records.json').read_text(encoding='utf-8'))
    feature_meta=json.loads((folder/'meta.json').read_text(encoding='utf-8'))
    if feature_meta.get('model')!=CCIP_MODEL:raise ValueError('Incompatible frozen feature backbone')
    if bool(getattr(args,'warm_start',None)) != bool(getattr(args,'warm_start_features',None)):
        raise ValueError('--warm-start and --warm-start-features must be supplied together')
    vectors=np.load(folder/'vectors.npy',mmap_mode='r',allow_pickle=False)
    tr=[i for i,r in enumerate(rows) if r['split']=='train']
    labels=sorted({rows[i]['character_id'] for i in tr});mapping={v:i for i,v in enumerate(labels)}
    va=[i for i,r in enumerate(rows) if r['split']=='val' and r['character_id'] in mapping]
    if len(labels)<2 or not va:raise ValueError('Need >=2 classes and an independent validation set')
    mean,std=feature_statistics(vectors,tr)
    train_y=np.asarray([mapping[rows[i]['character_id']] for i in tr],dtype=np.int64)
    val_y=np.asarray([mapping[rows[i]['character_id']] for i in va],dtype=np.int64)
    generator=torch.Generator().manual_seed(args.seed)
    train=DataLoader(FeatureRows(vectors,tr,train_y,mean,std),
                     batch_size=args.batch_size,shuffle=True,generator=generator,pin_memory=device.type=='cuda')
    validation=DataLoader(FeatureRows(vectors,va,val_y,mean,std),batch_size=args.batch_size)
    dropout=float(getattr(args,'dropout',0.25))
    weight_power=float(getattr(args,'weight_power',0.20))
    label_smoothing=float(getattr(args,'label_smoothing',0.05))
    use_cosine=bool(getattr(args,'cosine_lr',False))
    model=nn.Sequential(nn.Linear(768,args.hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(args.hidden,len(labels))).to(device)
    transfer=None
    if getattr(args,'warm_start',None):
        from backend.transfer_learning import transfer_head,validate_transfer_source
        source=Path(args.warm_start).resolve();source_features=Path(args.warm_start_features).resolve()
        source_meta=json.loads((source/'meta.json').read_text(encoding='utf-8'))
        source_feature_meta=json.loads((source_features/'meta.json').read_text(encoding='utf-8'))
        source_rows=json.loads((source_features/'records.json').read_text(encoding='utf-8'))
        transfer=validate_transfer_source(source_meta,source_feature_meta,source_rows,rows,CCIP_MODEL)
        with np.load(source/'head.npz',allow_pickle=False) as archive:previous=dict(archive)
        source_labels={str(r['character_id']) for r in source_rows if r['split']=='train'}
        if set(map(str,previous['labels']))!=source_labels:raise ValueError('Source head labels disagree with training lineage')
        state=model.state_dict()
        initialized={'w1':state['0.weight'].detach().cpu().numpy().T,
                     'b1':state['0.bias'].detach().cpu().numpy(),
                     'w2':state['3.weight'].detach().cpu().numpy().T,
                     'b2':state['3.bias'].detach().cpu().numpy()}
        adapted,summary=transfer_head(previous,labels,mean,std,initialized)
        model.load_state_dict({'0.weight':torch.from_numpy(adapted['w1'].T.copy()),
                               '0.bias':torch.from_numpy(adapted['b1']),
                               '3.weight':torch.from_numpy(adapted['w2'].T.copy()),
                               '3.bias':torch.from_numpy(adapted['b2'])})
        transfer.update({key:len(value) if isinstance(value,list) else value for key,value in summary.items()})
        with (source/'head.npz').open('rb') as stream:
            transfer['source_weights_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
        transfer['source_folder']=str(source)
    counts=np.bincount(train_y,minlength=len(labels)).astype(np.float64)
    if weight_power>0:
        w=1.0/np.power(np.maximum(counts,1.0),weight_power)
        w=(w/w.mean()).astype(np.float32)
        class_weight=torch.tensor(w,dtype=torch.float32,device=device)
    else:
        class_weight=None
    loss_fn=nn.CrossEntropyLoss(weight=class_weight,label_smoothing=label_smoothing)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=max(1,args.epochs)) if use_cosine else None
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    best_loss=float('inf');best_accuracy=None;best=None;stale=0;history=[]
    if transfer is not None:
        # Keep the transferred checkpoint if further training does not improve VAL loss.
        model.eval();initial_loss=0.;initial_correct=0;initial_count=0
        with torch.no_grad():
            for x,y in validation:
                check_pause();x=x.to(device);y=y.to(device);logits=model(x)
                initial_loss+=nn.functional.cross_entropy(logits,y,reduction='sum').item()
                initial_correct+=(logits.argmax(1)==y).sum().item();initial_count+=len(y)
        best_loss=initial_loss/initial_count
        best_accuracy=initial_correct/initial_count
        best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        transfer.update(initial_val_loss=best_loss,initial_val_accuracy=initial_correct/initial_count)
    for epoch in range(args.epochs):
        check_pause()
        model.train();total=0.;size=0
        for x,y in train:
            check_pause()
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                loss=loss_fn(model(x),y)
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(),5.)
            scaler.step(optimizer);scaler.update();total+=loss.item()*len(y);size+=len(y)
        if scheduler is not None:scheduler.step()
        model.eval();val_loss=0.;correct=0;size_val=0
        with torch.no_grad():
            for x,y in validation:
                x=x.to(device);y=y.to(device);logits=model(x)
                val_loss+=nn.functional.cross_entropy(logits,y,reduction='sum').item()
                correct+=(logits.argmax(1)==y).sum().item();size_val+=len(y)
        val_loss/=size_val
        history.append({'epoch':epoch+1,'train_loss':total/size,'val_loss':val_loss,'val_accuracy':correct/size_val})
        if val_loss<best_loss-1e-5:
            best_loss=val_loss;best_accuracy=correct/size_val
            best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
        else:stale+=1
        if epoch%10==0:print(json.dumps(history[-1]),flush=True)
        if stale>=20:break
    model.load_state_dict(best);model.eval()
    weights={'w1':best['0.weight'].numpy().T,'b1':best['0.bias'].numpy(),
             'w2':best['3.weight'].numpy().T,'b2':best['3.bias'].numpy(),'mean':mean,'std':std}
    val_sample=(normalize_features(np.asarray(vectors[va[:8]]))-mean)/std
    with torch.no_grad():expected=torch.softmax(model(torch.from_numpy(val_sample).to(device)),1).cpu().numpy()
    actual=predict(np.asarray(vectors[va[:8]]),weights)
    np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
    info={'feature_model':CCIP_MODEL,'feature_manifest_sha256':feature_meta['manifest_sha256'],
          'architecture':f'Frozen CCIP 768 -> Dense {args.hidden} ReLU -> Dense {len(labels)} Softmax',
          'train_images':len(tr),'val_images':len(va),'classes':len(labels),'epochs':len(history),
          'seed':args.seed,'hidden':args.hidden,'learning_rate':args.learning_rate,'batch_size':args.batch_size,
          'weight_power':weight_power,'dropout':dropout,'label_smoothing':label_smoothing,'cosine_lr':use_cosine,
          'trainer':'PyTorch '+torch.__version__,'device':str(device),
          'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,'test_used_for_training':False,
          'feature_loading':'streaming_mmap','statistics_chunk_size':8192,
          'training_strategy':'frozen_backbone_warm_start' if transfer else 'frozen_backbone_new_head',
          'transfer_learning':transfer,'best_val_loss':best_loss,'best_val_accuracy':best_accuracy,
          'unknown_threshold':.65,'threshold_origin':'uncalibrated_classifier_score',
          'note':'Frozen deep feature extractor; only the classification head is trained.'}
    publish_classifier(dict(weights,labels=np.asarray(labels)),info,history)
    print(json.dumps(info,ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=200);p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--batch-size',type=int,default=256);p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--weight-power',type=float,default=0.20)
    p.add_argument('--dropout',type=float,default=0.25)
    p.add_argument('--label-smoothing',type=float,default=0.05)
    p.add_argument('--cosine-lr',action='store_true')
    p.add_argument('--warm-start',type=Path,help='Previous classifier snapshot folder (explicit opt-in)')
    p.add_argument('--warm-start-features',type=Path,help='Matching immutable previous feature snapshot for leakage checks')
    main(p.parse_args())
