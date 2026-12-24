import pytest

from scripts.evaluate import support_metrics
from scripts.experiment_retrieval import validation_indices


def test_support_cohorts_account_for_missing_reference_and_rejection():
    truth=['missing','rare','rare','strong']
    predictions=[['wrong'],['rare'],['wrong','rare'],['strong']]
    cohorts=support_metrics(truth,predictions,[False,True,False,False],{'rare':2,'strong':20})
    assert sum(row['queries'] for row in cohorts.values())==len(truth)
    assert cohorts['no_train']['top1']==0
    rare=cohorts['1-2']
    assert rare['queries']==2 and rare['query_classes']==1
    assert rare['top1']==.5 and rare['top5']==1
    assert rare['accept_rate']==.5 and rare['accepted_top1_accuracy']==1
    assert cohorts['16+']['top1']==1 and cohorts['16+']['accepted_top1_accuracy'] is None


def test_support_cohorts_reject_mismatched_arrays():
    with pytest.raises(ValueError):support_metrics(['a'],[],[True],{})


def test_retrieval_experiment_never_samples_test_rows_and_is_reproducible():
    rows=[{'split':'train','group_id':'train'},*({'split':'val','group_id':f'v{i}'} for i in range(8)),
          {'split':'test','group_id':'test'}]
    selected=validation_indices(rows,4,42)
    assert selected==validation_indices(rows,4,42)
    assert len(selected)==4 and all(rows[i]['split']=='val' for i in selected)
    assert len(validation_indices(rows,0,42))==8
    rows[1]['group_id']='train'
    with pytest.raises(ValueError,match='leakage'):validation_indices(rows,4,42)
