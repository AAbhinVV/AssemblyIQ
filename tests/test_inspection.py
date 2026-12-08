import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from demo import fixture
from inspection import inspect, parse_mapping

def test_removed_component_and_present_components():
    c,r,m,j,truth = fixture()
    report, _, _ = inspect(c,r,m,j,identity=True)
    states = {p['part']:p['status'] for p in report['parts']}
    assert states['Heat sink'] == 'Missing candidate'
    assert all(states[n] == 'Present' for n in truth if n != 'Heat sink')

def test_no_internal_edges_requires_review():
    c,r,m,j,_ = fixture()
    c[:] = 120
    report, _, _ = inspect(c,r,m,j,identity=True)
    assert all(p['status'] == 'Needs review' for p in report['parts'])

def test_manual_registration():
    c,r,m,j,_ = fixture()
    pts = [[0,0,0,0],[719,0,719,0],[719,479,719,479],[0,479,0,479]]
    report, warped, _ = inspect(c,r,m,j,manual=pts)
    assert np.array_equal(warped,r)
    assert report['parts'][1]['status'] == 'Missing candidate'

def test_invalid_mask_and_mapping():
    c,r,m,j,_ = fixture()
    with pytest.raises(ValueError): inspect(c,r,m[:10],j,identity=True)
    with pytest.raises(ValueError): parse_mapping({'bad':[-1,3,4]})
    report,_,_ = inspect(c,r,m,{'unknown':255},identity=True)
    assert report['parts'][0]['status'] == 'Unobservable'

def test_out_of_view_is_review():
    c,r,m,j,_ = fixture()
    pts = [[200,0,0,0],[919,0,719,0],[919,479,719,479],[200,479,0,479]]
    report,_,_ = inspect(c,r,m,j,manual=pts)
    assert report['parts'][0]['status'] == 'Needs review'

def test_complete_reference_and_metrics():
    from metrics import evaluate
    c,r,m,j,_ = fixture()
    report,_,_=inspect(c,c,m,j,identity=True,reference=c)
    assert all(p['status']=='Present' for p in report['parts'])
    metric=evaluate({'parts':[{'part':'a','status':'Missing candidate'},{'part':'b','status':'Needs review'}]}, {'a':'Missing','b':'Missing'})
    assert metric['missing_recall']==.5
    assert metric['review_rate']==.5
