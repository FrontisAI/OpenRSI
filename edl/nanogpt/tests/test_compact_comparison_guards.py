import copy
import statistics

import pytest

from nanorsi.decision_display import compact_comparisons, comparison_rows
from nanorsi.research_index import build_comparisons
from tests.test_research_memory import node, state


@pytest.mark.parametrize('n',range(1,9))
def test_pairing_and_optional_sample_std(tmp_path,n):
    a,b=node(tmp_path,0,3250,n=n),node(tmp_path,1,3240,n=n)
    for i,t in enumerate(b['evaluations'][0]['trials']):t['loss']+=i*0.00001
    b['evaluations'][0]['loss_mean']=statistics.mean(t['loss'] for t in b['evaluations'][0]['trials'])
    raw=build_comparisons(tmp_path,state([a,b]));saved=copy.deepcopy(raw)
    result=list(comparison_rows(compact_comparisons(raw,{0:a,1:b})))
    assert len(result)==1 and raw==saved
    assert ('paired_delta_std' in result[0]) == (n>1)
    if n>1:
        assert result[0]['paired_delta_std']==round(statistics.stdev(i*0.00001 for i in range(n)),8)
    assert result[0]['delta']['loss_mean']==round(b['evaluations'][0]['loss_mean']-a['evaluations'][0]['loss_mean'],8)
    assert set(result[0]['evidence_refs'])=={'before','after','code_diff'}


@pytest.mark.parametrize('bad',[
    {'revision':9}, {'code_sha256':'stale'}, {'train_steps':9999}, {'protocol_valid':False},
    {'completed':False}, {'seeds':[9]}, {'trials':[]}, {'loss_mean':float('nan')},
    {'loss_mean':3.8}, {'trials':[{'seed':1,'loss':3.277}]}])
def test_malformed_pair_excluded_even_if_internal_status_claims_complete(tmp_path,bad):
    a,b=node(tmp_path,0),node(tmp_path,1)
    raw=build_comparisons(tmp_path,state([a,b]))
    b['evaluations'][0].update(bad)
    assert list(comparison_rows(compact_comparisons(raw,{0:a,1:b})))==[]
