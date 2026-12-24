import numpy as np
from PIL import Image

from backend import vision


def test_full_reference_count_is_bound_to_each_recognition_version(monkeypatch):
    g=vision.Gallery();g.meta={'version':'v1','characters':2,'distance_threshold':1,'ambiguity_margin':.01}
    g.raw=g.norm=np.zeros((5,768),dtype=np.float32)
    g.labels=np.array(['a','a','a','b','b'])
    g.by_character={'a':np.array([0,1,2]),'b':np.array([3,4])}
    monkeypatch.setattr(g,'load',lambda:None)
    monkeypatch.setattr(vision,'extract',lambda images:np.zeros((len(images),768),dtype=np.float32))
    monkeypatch.setattr(vision,'rank_features',lambda *args:[
        {'character_id':'a','distance':.1,'reference_row':0},
        {'character_id':'b','distance':.4,'reference_row':3}])
    first=g.recognize(Image.new('RGB',(8,8)),multi=False,top_k=1)
    assert first['gallery_version']=='v1' and len(first['persons'][0]['candidates'])==1
    assert first['persons'][0]['candidates'][0]['reference_count']==3
    g.meta['version']='v2';g.by_character['a']=np.array([0])
    second=g.recognize(Image.new('RGB',(8,8)),multi=False,top_k=1)
    assert second['gallery_version']=='v2'
    assert second['persons'][0]['candidates'][0]['reference_count']==1
    assert first['persons'][0]['candidates'][0]['reference_count']==3
