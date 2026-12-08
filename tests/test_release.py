import io,json,zipfile
import cv2
import numpy as np
from demo import fixture
from inspection import inspect,overlay,bundle,part_masks
from storage import save,load
from metrics import evaluate

def test_registration_recovers_translation_and_perspective():
    c,r,m,j,_=fixture()
    src=np.float32([[0,0],[719,0],[719,479],[0,479]])
    dst=np.float32([[18,12],[700,25],[710,460],[25,470]])
    transform=cv2.getPerspectiveTransform(src,dst)
    photo=cv2.warpPerspective(r,transform,(720,480))
    points=np.hstack([src,dst])
    report,warped,_=inspect(c,photo,m,j,manual=points)
    inverse=np.asarray(report['alignment']['photo_to_cad'])
    landmark=np.float32([[[120,100],[420,300]]])
    projected=cv2.perspectiveTransform(cv2.perspectiveTransform(landmark,transform),inverse)
    assert np.max(np.linalg.norm(projected-landmark,axis=2))<.01
    assert next(p for p in report['parts'] if p['part']=='Heat sink')['status']=='Missing candidate'

def test_stencil_noise_does_not_create_a_visible_part():
    m=np.zeros((1700,1700,3),np.uint8)
    m[::50,::50]=[30,0,0]
    m[400:600,400:600]=[60,0,0]
    masks=part_masks(m,{'noise':np.array([30,0,0]),'part':np.array([60,0,0])})
    assert masks['noise'].sum()==0
    assert masks['part'].sum()>30000

def test_low_contrast_missing_is_not_reported_present():
    c,r,m,j,_=fixture();r=np.clip(r.astype(float)*.35+110,0,255).astype(np.uint8)
    report,_,_=inspect(c,r,m,j,identity=True)
    assert next(p for p in report['parts'] if p['part']=='Heat sink')['status']!='Present'

def test_review_persistence_and_export_separation(tmp_path):
    db=tmp_path/'review.sqlite3';review=[dict(part='Controller',reviewed_decision='Missing',note='human test')]
    save('review','id',review,path=db)
    assert load('review','id',path=db)==review
    c,r,m,j,_=fixture();report,warped,masks=inspect(c,r,m,j,identity=True)
    report['human_review']=review
    payload=bundle(report,overlay(c,masks,report['parts']),overlay(warped,masks,report['parts']))
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        exported=json.loads(z.read('inspection.json'))
        assert exported['parts'][0]['status']=='Present'
        assert exported['human_review'][0]['reviewed_decision']=='Missing'
        assert json.loads(z.read('human_review.json'))==review

def test_ambiguous_and_hidden_are_excluded_but_counted():
    report={'parts':[{'part':'a','status':'Unobservable'},{'part':'b','status':'Present'},{'part':'c','status':'Needs review'}]}
    result=evaluate(report,{'a':'Unobservable','b':'Ambiguous','c':'Missing'})
    assert result['labeled_observable_parts']==1
    assert result['unobservable_labels']==1 and result['ambiguous_labels']==1
    assert result['missing_fn_including_review']==1

def test_independent_alignment_error_gates_decisions():
    c,r,m,j,_=fixture()
    report,_,_=inspect(c,r,m,j,identity=True,validation_points=[[120,100,140,100],[450,300,470,300]])
    assert report['alignment']['landmark_error_pixels']==20
    assert all(p['status']=='Needs review' for p in report['parts'])
