import copy
import numpy as np
import pytest
from backend.transfer_learning import transfer_head,validate_transfer_source


def heads():
    rng=np.random.default_rng(9)
    old={k:rng.normal(size=shape).astype('float32') for k,shape in
         {'w1':(7,5),'b1':(5,),'w2':(5,3),'b2':(3,),'mean':(7,)}.items()}
    old['std']=rng.uniform(.1,2,7).astype('float32');old['labels']=np.array(['a','b','c'])
    init={k:rng.normal(size=shape).astype('float32') for k,shape in
          {'w1':(7,5),'b1':(5,),'w2':(5,3),'b2':(3,)}.items()}
    return rng,old,init


def test_transfer_preserves_shared_logits_with_new_normalization_and_class_order():
    rng,old,init=heads();original=copy.deepcopy(old);init_copy=copy.deepcopy(init)
    mean=rng.normal(size=7).astype('float32');std=rng.uniform(.1,2,7).astype('float32')
    new,summary=transfer_head(old,['c','a','new'],mean,std,init)
    z=rng.normal(size=(20,7)).astype('float32')
    before=np.maximum((z-old['mean'])/old['std']@old['w1']+old['b1'],0)
    after=np.maximum((z-mean)/std@new['w1']+new['b1'],0)
    np.testing.assert_allclose(before,after,rtol=1e-5,atol=2e-5)
    old_logits=before@old['w2']+old['b2'];new_logits=after@new['w2']+new['b2']
    np.testing.assert_allclose(old_logits[:,[2,0]],new_logits[:,:2],rtol=1e-5,atol=3e-5)
    np.testing.assert_array_equal(new['w2'][:,2],init['w2'][:,2])
    assert summary['copied_classes']==['c','a'] and summary['dropped_classes']==['b']
    for key in original:np.testing.assert_array_equal(old[key],original[key])
    for key in init:np.testing.assert_array_equal(init[key],init_copy[key])


@pytest.mark.parametrize('change',['nan','zero_std','bad_shape','duplicate','no_shared','hidden_mismatch'])
def test_transfer_rejects_incompatible_weights(change):
    rng,old,init=heads();labels=['a','b','c']
    if change=='nan':old['w1'][0,0]=np.nan
    if change=='zero_std':old['std'][0]=0
    if change=='bad_shape':old['w1']=old['w1'].T
    if change=='duplicate':old['labels']=np.array(['a','a','c'])
    if change=='no_shared':labels=['x','y','z']
    if change=='hidden_mismatch':init['w1']=np.ones((7,4))
    with pytest.raises(ValueError):transfer_head(old,labels,np.zeros(7),np.ones(7),init)


def lineage():
    previous=[{'split':'train','group_id':'g1','sha256':'s1','character_id':'a'},
              {'split':'val','group_id':'g2','sha256':'s2','character_id':'a'}]
    current=copy.deepcopy(previous)+[{'split':'test','group_id':'g3','sha256':'s3','character_id':'b'},
                                   {'split':'train','group_id':'g4','sha256':'s4','character_id':'b'}]
    meta={'feature_model':'model','feature_manifest_sha256':'sha','test_used_for_training':False,
          'train_images':1,'classes':1}
    feature={'model':'model','manifest_sha256':'sha','rows':2}
    return meta,feature,previous,current


def test_lineage_checks_both_group_and_hash_overlap():
    meta,feature,previous,current=lineage()
    assert validate_transfer_source(meta,feature,previous,current,'model')['no_holdout_overlap']
    current[0]['split']='val'
    with pytest.raises(ValueError,match='leakage'):
        validate_transfer_source(meta,feature,previous,current,'model')
    current[0]['split']='train';current[1]['sha256']='s1'
    with pytest.raises(ValueError,match='leakage'):
        validate_transfer_source(meta,feature,previous,current,'model')


@pytest.mark.parametrize('change',['model','manifest','test','count','classes','missing_group'])
def test_lineage_rejects_unverifiable_sources(change):
    meta,feature,previous,current=lineage()
    if change=='model':meta['feature_model']='wrong'
    if change=='manifest':feature['manifest_sha256']='different'
    if change=='test':meta['test_used_for_training']=True
    if change=='count':meta['train_images']=True
    if change=='classes':meta['classes']=2
    if change=='missing_group':current[0].pop('group_id')
    with pytest.raises(ValueError):validate_transfer_source(meta,feature,previous,current,'model')
