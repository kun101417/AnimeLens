"""Train a neural classification head; validation selects checkpoints, test is untouched."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA,CCIP_MODEL
from backend.classifier import fit
from backend.artifacts import snapshot_folder,publish_classifier
from backend.jobs import locked_stage

@locked_stage
def main(args):
    folder=snapshot_folder('features')
    rows=json.loads((folder/'records.json').read_text(encoding='utf-8'))
    meta=json.loads((folder/'meta.json').read_text(encoding='utf-8'))
    vectors=np.load(folder/'vectors.npy',mmap_mode='r',allow_pickle=False)
    train=[i for i,r in enumerate(rows) if r['split']=='train']
    labels=sorted({rows[i]['character_id'] for i in train})
    mapping={s:i for i,s in enumerate(labels)}
    val=[i for i,r in enumerate(rows) if r['split']=='val' and r['character_id'] in mapping]
    if len(labels)<2 or not val:raise ValueError('Training needs >=2 classes and a separate validation split')
    y=np.asarray([mapping[rows[i]['character_id']] for i in train])
    vy=np.asarray([mapping[rows[i]['character_id']] for i in val])
    # Feature cache is < 1 GiB at 200k x 768; images and the deep backbone stay frozen.
    weights,history=fit(np.asarray(vectors[train]),y,np.asarray(vectors[val]),vy,len(labels),
                        epochs=args.epochs,hidden=args.hidden,lr=args.learning_rate,seed=args.seed)
    info={'feature_model':CCIP_MODEL,'feature_manifest_sha256':meta['manifest_sha256'],
          'architecture':f'Frozen CCIP 768 -> Dense {args.hidden} ReLU -> Dense {len(labels)} Softmax',
          'train_images':len(train),'val_images':len(val),'classes':len(labels),'epochs':len(history),
          'seed':args.seed,'hidden':args.hidden,'learning_rate':args.learning_rate,
          'trainer':'NumPy Adam / CPU','test_used_for_training':False,
          'unknown_threshold':.65,'threshold_origin':'uncalibrated_classifier_score',
          'note':'Only the neural head is trained; this is not end-to-end backbone fine tuning.'}
    publish_classifier(dict(weights,labels=np.asarray(labels)),info,history)
    print(json.dumps(info,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=200);p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--learning-rate',type=float,default=.001);p.add_argument('--seed',type=int,default=42)
    main(p.parse_args())
