"""Trainable two-layer neural classifier over frozen 768-D CCIP deep features."""
import numpy as np

def softmax(logits):
    logits=logits-logits.max(axis=1,keepdims=True)
    e=np.exp(logits)
    return e/np.maximum(e.sum(axis=1,keepdims=True),1e-12)

def normalize_features(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)

def predict(x,weights):
    x=(normalize_features(np.asarray(x,dtype=np.float32))-weights['mean'])/weights['std']
    hidden=np.maximum(x@weights['w1']+weights['b1'],0)
    return softmax(hidden@weights['w2']+weights['b2'])

def fit(x,y,val_x,val_y,classes,epochs=200,hidden=128,lr=.001,seed=42):
    rng=np.random.default_rng(seed)
    x=normalize_features(x)
    mean=x.mean(axis=0);std=np.maximum(x.std(axis=0),.01)
    x=(x-mean)/std
    vx=(normalize_features(val_x)-mean)/std
    dim=x.shape[1]
    params={'w1':(rng.normal(size=(dim,hidden))*np.sqrt(2/dim)).astype('float32'),
            'b1':np.zeros(hidden,dtype='float32'),
            'w2':(rng.normal(size=(hidden,classes))*.01).astype('float32'),
            'b2':np.zeros(classes,dtype='float32')}
    counts=np.bincount(y,minlength=classes)
    class_weights=len(y)/(classes*np.maximum(counts,1))
    m={k:np.zeros_like(v) for k,v in params.items()};v={k:np.zeros_like(a) for k,a in params.items()}
    history=[];best_loss=float('inf');best=None;stale=0;step=0
    for epoch in range(epochs):
        from .jobs import check_pause
        check_pause()
        order=rng.permutation(len(y));losses=[]
        for start in range(0,len(y),64):
            idx=order[start:start+64];a=x[idx];target=y[idx]
            pre=a@params['w1']+params['b1'];h=np.maximum(pre,0)
            prob=softmax(h@params['w2']+params['b2'])
            weight=class_weights[target]
            losses.append(float((-np.log(np.maximum(prob[np.arange(len(idx)),target],1e-9))*weight).mean()))
            delta=prob.copy();delta[np.arange(len(idx)),target]-=1
            delta*=weight[:,None]/len(idx)
            dh=(delta@params['w2'].T)*(pre>0)
            grads={'w2':h.T@delta+1e-4*params['w2'],'b2':delta.sum(axis=0),
                   'w1':a.T@dh+1e-4*params['w1'],'b1':dh.sum(axis=0)}
            step+=1
            for k in params:
                m[k]=.9*m[k]+.1*grads[k];v[k]=.999*v[k]+.001*grads[k]**2
                params[k]-=lr*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        vp=softmax(np.maximum(vx@params['w1']+params['b1'],0)@params['w2']+params['b2'])
        valid_loss=float(-np.log(np.maximum(vp[np.arange(len(val_y)),val_y],1e-9)).mean())
        history.append({'epoch':epoch+1,'train_loss':float(np.mean(losses)),'val_loss':valid_loss,
                        'val_accuracy':float((vp.argmax(axis=1)==val_y).mean())})
        if valid_loss<best_loss-1e-5:
            best_loss=valid_loss;best={k:a.copy() for k,a in params.items()};stale=0
        else:stale+=1
        if stale>=20:break
    return dict(best,mean=mean,std=std),history
