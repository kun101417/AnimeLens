import builtins
import numpy as np
import pytest
from backend.vector_index import VectorIndex
from backend import vision


def corpus(n=500,d=16):
    rng=np.random.default_rng(24)
    x=rng.normal(size=(n,d)).astype('float32')
    return x/np.linalg.norm(x,axis=1,keepdims=True),rng.normal(size=d).astype('float32')


@pytest.mark.parametrize('backend',['numpy','faiss_flat'])
def test_exact_neighbors_match_exhaustive_search(backend):
    if backend.startswith('faiss'):pytest.importorskip('faiss')
    x,q=corpus()
    index=VectorIndex(x,backend)
    expected=np.argsort(x@q)[::-1][:23]
    np.testing.assert_array_equal(index.search(q,23),expected)
    assert len(index.search(q,999))==len(x)
    assert len(index.search(q,0))==0
    with pytest.raises(ValueError):index.search(np.full(16,np.nan),3)
    with pytest.raises(ValueError):index.search(np.ones(17),3)


@pytest.mark.parametrize('backend',['numpy','faiss_flat'])
def test_popular_class_cannot_consume_reserved_candidates(backend):
    if backend.startswith('faiss'):pytest.importorskip('faiss')
    x,q=corpus(900)
    order=np.argsort(x@q)[::-1]
    labels=np.array(['popular']*len(x),dtype='U20')
    for n,row in enumerate(order[700:]):labels[row]=str(n)
    idx=VectorIndex(x,backend).shortlist(q,labels,64,32)
    assert len(idx)==64 and len(set(idx))==64
    assert len(set(labels[idx]))==32
    expected=[int(order[0]),*map(int,order[700:731]),*map(int,order[1:33])]
    np.testing.assert_array_equal(idx,expected)


def test_optional_faiss_missing_and_small_corpus(monkeypatch):
    original=builtins.__import__
    def blocked(name,*args,**kwargs):
        if name=='faiss':raise ImportError('not installed')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',blocked)
    x,q=corpus(2)
    index=VectorIndex(x)
    assert index.backend=='numpy'
    assert set(index.shortlist(q,np.array(['a','b']),64,32))=={0,1}
    with pytest.raises(RuntimeError):VectorIndex(x,'faiss_flat')


@pytest.mark.parametrize('x',[np.ones(3),np.ones((3,0)),np.full((3,4),np.inf)])
def test_invalid_corpus_rejected(x):
    with pytest.raises(ValueError):VectorIndex(x,'numpy')


def test_index_reranking_preserves_metric_and_reference_rows(monkeypatch):
    x,q=corpus(200)
    labels=np.array([str(i//3) for i in range(len(x))])
    class Metric:
        def run(self,outputs,inputs):
            values=inputs['input']
            return [np.linalg.norm(values[:,None]-values[None,:],axis=-1)]
    monkeypatch.setattr(vision,'session',lambda name:Metric())
    original=vision.rank_features(q,x,x,labels)
    indexed=vision.rank_features(q,x,x,labels,vector_index=VectorIndex(x,'numpy'))
    assert original==indexed
    with pytest.raises(ValueError):vision.Gallery(index_backend='faiss_hnsw')


def test_shortlist_labels_and_budgets_checked():
    x,q=corpus(4)
    index=VectorIndex(x,'numpy')
    with pytest.raises(ValueError):index.shortlist(q,np.array(['a']),4,2)
    with pytest.raises(ValueError):index.shortlist(q,np.array(['a']*4),129,2)


def test_gallery_switch_rebuilds_index_with_same_version_rows(tmp_path,monkeypatch):
    import json
    import os
    from backend.config import CCIP_MODEL
    monkeypatch.setattr(vision,'DATA',tmp_path)
    g=vision.Gallery(index_backend='numpy')
    root=tmp_path/'gallery';root.mkdir()
    for n in [1,2]:
        folder=root/f'v{n}';folder.mkdir()
        x=np.eye(n+1,4,dtype=np.float32)
        for name in ['raw','norm']:np.save(folder/f'{name}.npy',x)
        np.save(folder/'labels.npy',np.array([f'v{n}-{i}' for i in range(n+1)]))
        (folder/'references.json').write_text('[]')
        (folder/'meta.json').write_text(json.dumps({'version':f'v{n}','model':CCIP_MODEL,'characters':n+1}))
        (root/'current.json').write_text(json.dumps({'version':f'v{n}'}))
        os.utime(root/'current.json',ns=(1000000000*n,1000000000*n))
        g.load()
        assert g.meta['version']==f'v{n}' and g.vector_index.count==n+1
        assert g.labels[g.vector_index.search(x[-1],1)[0]]==f'v{n}-{n}'
