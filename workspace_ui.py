import hashlib,io,json,time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from inspection import inspect,read_image,overlay,bundle
from demo import fixture
from shape_detector import VERSION
import storage

def digest(*values):
    h=hashlib.sha256()
    for value in values:
        if isinstance(value,np.ndarray):h.update(str(value.shape).encode());h.update(value.tobytes())
        else:h.update(json.dumps(value,sort_keys=True).encode())
    return h.hexdigest()

@st.cache_data(max_entries=8,show_spinner=False)
def decode(data):return read_image(io.BytesIO(data))

def load_image(path):return decode(Path(path).read_bytes())

@st.cache_data(max_entries=2,show_spinner=False)
def export_zip(report,co,ro):return bundle(report,co,ro)

def coordinate_editor(cad,photo,pair_id):
    from streamlit_image_coordinates import streamlit_image_coordinates
    st.caption('Click the same landmark in each image, then add the pair. Four well-spaced pairs fit registration; add separate validation landmarks below to measure error.')
    pairs=st.session_state.setdefault('pairs_'+pair_id,storage.load('registration',pair_id) or [])
    cols=st.columns(2);values=[]
    for col,img,name in zip(cols,[cad,photo],['CAD','Photograph']):
        with col:
            st.write(name)
            width=min(550,img.shape[1]);height=round(img.shape[0]*width/img.shape[1])
            scaled=cv2.resize(img,(width,height))
            for i,p in enumerate(pairs):
                point=p[:2] if name=='CAD' else p[2:]
                x,y=round(point[0]*width/img.shape[1]),round(point[1]*height/img.shape[0])
                cv2.circle(scaled,(x,y),5,(225,60,40),-1);cv2.putText(scaled,str(i+1),(x+8,y),cv2.FONT_HERSHEY_SIMPLEX,.6,(225,60,40),2)
            value=streamlit_image_coordinates(scaled,width=width,key='coord_'+name+pair_id)
            values.append([value['x']*img.shape[1]/width,value['y']*img.shape[0]/height] if value and 'x' in value else None)
    a,b,c=st.columns(3)
    if a.button('Add matching pair',disabled=not all(v is not None for v in values),key='add_pair'):
        if len(pairs)>=4:st.warning('Four fitting pairs already selected. Clear them to start again; use validation fields for additional landmarks.')
        else:pairs.append(values[0]+values[1]);st.rerun()
    if b.button('Clear matching pairs'):
        st.session_state['pairs_'+pair_id]=[];storage.save('registration',pair_id,[]);st.rerun()
    if c.button('Save registration points',disabled=len(pairs)!=4):
        storage.save('registration',pair_id,pairs);st.success('Saved four fitting pairs locally.')
    if pairs:st.dataframe(pd.DataFrame(pairs,columns=['CAD x','CAD y','Photo x','Photo y']),hide_index=True)
    return pairs

def render():
    st.set_page_config(page_title='AssemblyIQ · Inspection workspace',page_icon='🔎',layout='wide')
    st.markdown('''<style>.stApp{background:#f4f5f1;color:#182b2b}h1,h2,h3{letter-spacing:-.035em}[data-testid="stSidebar"]{background:#e7ece7}[data-testid="stMetric"]{border-top:2px solid #17836b;padding:12px 0}.block-container{max-width:1500px;padding-top:2rem}.eyebrow{font:12px monospace;letter-spacing:.16em;color:#477267}</style>''',unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">ASSEMBLYIQ / INSPECTION WORKSPACE</div>',unsafe_allow_html=True)
    st.title('Every component accounted for.')
    st.caption('CAD-guided inspection · Shape evidence · Traceable human review')
    cad=real=mask=mapping=reference=None;source='';input_name='';error=None
    with st.sidebar:
        st.header('Inspection setup')
        source=st.radio('Source',['Synthetic demonstration','Local dataset','Upload assembly'])
        try:
            if source=='Synthetic demonstration':cad,real,mask,mapping,_=fixture();input_name='synthetic-demo'
            elif source=='Local dataset':
                folder=Path(st.text_input('Dataset folder','data'))
                candidates=sorted(folder.rglob('FG_00.png'))+sorted(folder.rglob('*_CAD.png')) if folder.is_dir() else []
                if candidates:
                    chosen=Path(st.selectbox('Assembly',[str(p) for p in candidates]))
                    if chosen.name=='FG_00.png':
                        photos=sorted(chosen.parent.glob('BG_*.png'))
                        if not photos:raise ValueError('No photographs found beside CAD file.')
                        photo=Path(st.selectbox('Photograph',[str(p) for p in photos]));mask_path=chosen.parent/'Mask_00_00.bmp';map_path=chosen.parent/'0000.json'
                    else:
                        prefix=chosen.stem[:-4];photos=sorted(chosen.parent.glob(prefix+'_Real.*'))
                        if not photos:raise ValueError('No matching _Real image.')
                        photo=photos[0];mask_path=chosen.parent/(prefix+'_Mask.png');map_path=chosen.parent/(prefix+'_PartNamesToPixelMap.json')
                    cad,real,mask=load_image(chosen),load_image(photo),load_image(mask_path);mapping=json.loads(map_path.read_text());input_name=str(photo)
                else:st.info('No supported CAD files found in this folder.')
            else:
                c=st.file_uploader('CAD render',type=['png','jpg','jpeg'],key='cad')
                r=st.file_uploader('Physical photograph',type=['png','jpg','jpeg'],key='photo')
                m=st.file_uploader('Part mask',type=['png','bmp'],key='mask')
                j=st.file_uploader('Part mapping',type=['json'],key='mapping')
                if all(x is not None for x in [c,r,m,j]):
                    cad,real,mask=decode(c.getvalue()),decode(r.getvalue()),decode(m.getvalue());mapping=json.loads(j.getvalue());input_name=r.name
        except (ValueError,OSError) as exc:error=str(exc)
        registration=st.selectbox('Registration',['Already aligned','Automatic features','Interactive matching points','Four matching points'],index=0 if source=='Synthetic demonstration' else 1)
        raw_points=st.text_area('Four rows: CAD x,y, photo x,y','') if registration=='Four matching points' else ''
        ref=st.file_uploader('Optional complete-photo reference',type=['png','jpg','jpeg'],key='reference')
        confirmed=st.checkbox('I verified that the reference assembly is complete') if ref else False
        if ref and confirmed:
            try:reference=decode(ref.getvalue())
            except (ValueError,OSError) as exc:error=str(exc)
        with st.expander('Evidence thresholds'):
            low=st.slider('Missing candidate below',0.,.4,.20,.01)
            high=st.slider('Present above',.41,1.,.45,.01)
            tolerance=st.slider('Edge tolerance · original CAD pixels',1,15,4)
        run=st.button('Run inspection',type='primary',width='stretch')
        st.caption('Green: present · Red: missing candidate · Amber: review · Grey: unobservable. Scores are evidence, not probabilities.')
    if error:st.error(error);st.stop()
    if any(v is None for v in [cad,real,mask,mapping]):st.info('Select an assembly or upload all four files to begin.');st.stop()
    pair_id=digest(cad,reference if reference is not None else real)
    tabs=st.tabs(['Inspection','Alignment','Annotations & metrics','Architecture','Review history'])
    pairs=st.session_state.get('pairs_'+pair_id,storage.load('registration',pair_id) or [])
    with tabs[1]:
        st.subheader('Inspect alignment before accepting decisions')
        if registration=='Interactive matching points':pairs=coordinate_editor(cad,reference if reference is not None else real,pair_id)
        else:
            a,b=st.columns(2);a.image(cad,caption='CAD',width='stretch');b.image(real,caption='Original photograph',width='stretch')
            st.caption('Choose Interactive matching points in the sidebar to select and save four correspondences.')
        validation=st.text_area('Independent validation landmarks · CAD x,y, photo x,y per row',key='validation_'+pair_id,help='Use different landmarks from the four fitting points. This measures registration error; these points do not fit the transform.')
    manual=None
    try:
        if registration=='Four matching points' and raw_points.strip():manual=np.loadtxt(io.StringIO(raw_points),delimiter=',').tolist()
        if registration=='Interactive matching points' and len(pairs)==4:manual=pairs
    except ValueError:st.error('Point rows must contain four comma-separated numbers.');st.stop()
    validation_list=None
    try:
        if validation.strip():validation_list=np.loadtxt(io.StringIO(validation),delimiter=',',ndmin=2).tolist()
    except ValueError:st.error('Validation rows must contain four comma-separated numbers.');st.stop()
    config=dict(registration=registration,manual=manual,missing=low,present=high,tolerance=tolerance,version=VERSION,validation_points=validation_list)
    inspection_id=digest(cad,real,mask,mapping,reference if reference is not None else 'no-reference',config)
    if run:
        if registration in ['Interactive matching points','Four matching points'] and manual is None:
            st.error('Provide four matching points in the Alignment tab before running.')
        else:
            try:
                with st.spinner('Registering and evaluating component shapes…'):
                    report,warped,masks=inspect(cad,real,mask,mapping,manual=manual,identity=registration=='Already aligned',missing=low,present=high,tolerance=tolerance,reference=reference,validation_points=validation_list)
                    if report.get('processing_version')!=VERSION:
                        raise RuntimeError('The running server has an older inspection module loaded. Restart Streamlit and run again.')
                    report.update(inspection_id=inspection_id,source=source,input=input_name,configuration=config,score_note='Heuristic shape evidence; not a probability',complete_reference_confirmed=reference is not None)
                    co,ro=overlay(cad,masks,report['parts']),overlay(warped,masks,report['parts'])
                    st.session_state['result_v2']=dict(id=inspection_id,report=report,warped=warped,masks=masks,co=co,ro=ro)
                    storage.save('inspection',inspection_id,report)
            except Exception as exc:st.session_state.pop('result_v2',None);st.error('Inspection could not complete: '+str(exc))
    result=st.session_state.get('result_v2')
    active=result is not None and result['id']==inspection_id
    with tabs[0]:
        if not active:
            if result:st.warning('Inputs or settings changed. Run inspection again to update the results.')
            st.image(real,caption='Ready to inspect',width='stretch')
        else:
            report=json.loads(json.dumps(result['report']));rows=report['parts'];visible=[r for r in rows if r['status']!='Unobservable']
            cols=st.columns(5)
            counts=[len(rows)]+[sum(r['status']==status for r in rows) for status in ['Present','Missing candidate','Needs review','Unobservable']]
            for col,title,value in zip(cols,['Expected parts','Present','Missing candidates','Needs review','Unobservable'],counts):col.metric(title,value)
            a,b=st.columns(2);a.image(result['co'],caption='CAD component regions',width='stretch');b.image(result['ro'],caption='Photograph in CAD coordinates',width='stretch')
            st.caption(f"{report['alignment']['method']} · {report['alignment']['quality']} · {report['runtime_seconds']} seconds · {VERSION}")
            show_blend=st.checkbox('Show registration blend')
            if show_blend:
                blend=st.slider('CAD opacity',0.,1.,.45,.05)
                st.image(cv2.addWeighted(cad,blend,result['warped'],1-blend,0),caption='Misaligned contours appear doubled',width='stretch')
            if validation.strip():
                try:
                    points=np.loadtxt(io.StringIO(validation),delimiter=',',ndmin=2)
                    if points.shape[1]!=4:raise ValueError('Each row needs four coordinates')
                    pred=cv2.perspectiveTransform(np.ascontiguousarray(points[:,2:].astype(np.float32)).reshape(-1,1,2),np.asarray(report['alignment']['photo_to_cad']))[:,0,:]
                    errors=np.linalg.norm(pred-points[:,:2],axis=1)
                    report['alignment']['validation_landmarks']=points.tolist();report['alignment']['landmark_errors_pixels']=errors.tolist();report['alignment']['landmark_error_pixels']=float(np.median(errors))
                    st.info(f'Independent landmark error: median {np.median(errors):.2f} px; worst {max(errors):.2f} px. Interpret relative to component size.')
                except (ValueError,cv2.error) as exc:st.error(str(exc))
            st.subheader('Component evidence')
            selected=st.selectbox('Inspect component',[r['part'] for r in rows])
            row=next(r for r in rows if r['part']==selected);region=result['masks'][selected]
            ys,xs=np.where(region)
            if len(xs):
                pad=max(20,int(max(xs.max()-xs.min(),ys.max()-ys.min())*.2));x0=max(0,int(xs.min())-pad);x1=min(cad.shape[1],int(xs.max())+pad);y0=max(0,int(ys.min())-pad);y1=min(cad.shape[0],int(ys.max())+pad)
                a,b=st.columns(2);a.image(result['co'][y0:y1,x0:x1],caption='CAD crop',width='stretch');b.image(result['ro'][y0:y1,x0:x1],caption='Photo crop',width='stretch')
            st.write(row['reason']);st.json({k:row[k] for k in ['evidence_score','shape_support','edge_support','contrast','local_offset','coverage']},expanded=True)
            st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
            st.subheader('Human review')
            saved=storage.load('review',inspection_id)
            default=saved or [{'part':r['part'],'reviewed_decision':'Unreviewed','note':''} for r in rows]
            review=st.data_editor(pd.DataFrame(default),disabled=['part'],hide_index=True,column_config={'reviewed_decision':st.column_config.SelectboxColumn(options=['Unreviewed','Present','Missing','Unobservable','Ambiguous'])},key='review_'+inspection_id)
            if st.button('Save human review'):
                storage.save('review',inspection_id,review.to_dict('records'));st.success('Saved locally. Automated predictions remain separate.')
            export_report=dict(report);export_report['human_review']=review.to_dict('records')
            st.download_button('Download inspection evidence ZIP',export_zip(export_report,result['co'],result['ro']),'assemblyiq-inspection.zip','application/zip',type='primary')
    with tabs[2]:
        st.subheader('Labels and measured evaluation')
        st.caption('Provisional labels were recorded from prediction-free component sheets. The same author developed the detector; these are not independently certified ground truth.')
        label_path=Path(__file__).parent/'annotations'/'labels.csv'
        if label_path.exists():
            labels=pd.read_csv(label_path);st.dataframe(labels[labels['input']==input_name],hide_index=True,width='stretch')
            st.download_button('Download provisional labels CSV',label_path.read_bytes(),'labels.csv','text/csv')
        comparison=Path(__file__).parent/'release-results'/'comparison.json'
        if comparison.exists():
            results=json.loads(comparison.read_text())
            table=[dict(input=r['input'],phase=r['phase'],**r['v2'],engine_seconds=r['engine_seconds']) for r in results]
            st.dataframe(pd.DataFrame(table),hide_index=True,width='stretch')
        st.markdown('Missing precision measures false alerts; missing recall measures missed omissions; review cases on missing truth count as misses. Hidden and ambiguous labels are counted separately. These related images cannot establish factory generalization.')
    with tabs[3]:
        st.markdown('### Proposed location and dimension verification\nCalibrated camera → lens correction → fixture/marker pose → CAD coordinate transform → component segmentation and landmarks → position/angle comparison → metric dimensions with uncertainty → engineering tolerance rules → review and audit report.\n\nKnown scale and a calibrated plane permit 2D measurements. Use depth, stereo or multiple calibrated views for 3D dimensions. This application reports presence evidence; physical metrology remains an architecture proposal. See ARCHITECTURE.md.')
    with tabs[4]:
        st.caption('Local inspection and review records persist across restarts. Hosted storage may be ephemeral.')
        st.dataframe(pd.DataFrame(storage.history()),hide_index=True,width='stretch')
