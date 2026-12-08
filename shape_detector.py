"""Shape evidence in a normalized CAD frame; all thresholds are engineering defaults."""
import cv2
import numpy as np

VERSION='2.0-shape'

def edge_field(image):
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    gray=cv2.GaussianBlur(gray,(3,3),0)
    equal=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(gray)
    edge=cv2.Canny(equal,25,80)
    gx=cv2.Sobel(equal,cv2.CV_32F,1,0);gy=cv2.Sobel(equal,cv2.CV_32F,0,1)
    angles=np.mod(np.arctan2(gy,gx),np.pi)
    return edge,angles,gray

def prepare(cad,photo,reference=None):
    scale=min(1.,1600/cad.shape[1]);size=(round(cad.shape[1]*scale),round(cad.shape[0]*scale))
    ce,ca,cg=edge_field(cv2.resize(reference if reference is not None else cad,size))
    pe,pa,pg=edge_field(cv2.resize(photo,size))
    distances=[]
    # Orientation channels tolerate adjacent direction bins without accepting arbitrary edges.
    for i in range(6):
        center=i*np.pi/6
        delta=np.abs(pa-center);delta=np.minimum(delta,np.pi-delta)
        compatible=(pe>0)&(delta<=np.pi/6)
        distances.append(cv2.distanceTransform((~compatible).astype(np.uint8),cv2.DIST_L2,3))
    distance=cv2.distanceTransform((pe==0).astype(np.uint8),cv2.DIST_L2,3)
    return dict(scale=scale,size=size,ce=ce,ca=ca,cg=cg,pe=pe,pa=pa,pg=pg,distances=distances,distance=distance)

def evidence(region,fields,tolerance=4,photo_reference=False):
    scale=fields['scale'];small=cv2.resize(region,fields['size'],interpolation=cv2.INTER_NEAREST)
    y,x=np.where(small>0)
    if len(x)<16:
        return dict(visible=False,shape_support=0.,edge_support=0.,contrast=0.,contrast_ratio=0.,local_offset=[0,0],alignment_support=0.,feature_count=0,cad_feature_count=0)
    x0,x1=int(x.min()),int(x.max()+1);y0,y1=int(y.min()),int(y.max()+1)
    border=small-cv2.erode(small,np.ones((3,3),np.uint8))
    if photo_reference:
        expected=(fields['ce']>0)&(cv2.dilate(small,np.ones((3,3),np.uint8))>0)
        angle=fields['ca']
    else:
        # Boundary normals from the labeled component shape avoid CAD texture mismatch.
        expected=border>0
        signed=cv2.GaussianBlur(small.astype(np.float32),(5,5),1)
        angle=np.mod(np.arctan2(cv2.Sobel(signed,cv2.CV_32F,0,1),cv2.Sobel(signed,cv2.CV_32F,1,0)),np.pi)
    ey,ex=np.where(expected)
    if len(ex)>2000:
        sample=np.linspace(0,len(ex)-1,2000,dtype=int);ey,ex=ey[sample],ex[sample]
    bins=np.mod(np.rint(angle[ey,ex]*6/np.pi).astype(int),6)
    radius=min(12,max(1,round(.02*(x1-x0))))
    tol=max(1.5,tolerance*scale)
    best=(-1.,0.,0.,0,0)
    h,w=small.shape
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            yy=np.clip(ey+dy,0,h-1);xx=np.clip(ex+dx,0,w-1)
            oriented=np.zeros(len(ex),bool)
            for b in range(6):
                sel=bins==b
                oriented[sel]=fields['distances'][b][yy[sel],xx[sel]]<=tol
            shape=float(oriented.mean()) if len(ex) else 0.
            edge=float((fields['distance'][yy,xx]<=tol).mean()) if len(ex) else 0.
            score=.7*shape+.3*edge
            if score>best[0]:best=(score,shape,edge,dx,dy)
    score,shape,edge,dx,dy=best
    inner=cv2.erode(small,np.ones((5,5),np.uint8))>0
    ring=(cv2.dilate(small,np.ones((9,9),np.uint8))>0)&(small==0)
    # Absolute contrast is evidence only; its sign depends on material and illumination.
    contrast=abs(float(np.median(fields['pg'][inner]))-float(np.median(fields['pg'][ring]))) if inner.any() and ring.any() else 0.
    cad_contrast=abs(float(np.median(fields['cg'][inner]))-float(np.median(fields['cg'][ring]))) if inner.any() and ring.any() else 0.
    return dict(visible=True,shape_support=round(shape,4),edge_support=round(edge,4),contrast=round(contrast,2),contrast_ratio=round(min(1.,contrast/max(8.,cad_contrast)),4),local_offset=[dx/scale,dy/scale],alignment_support=round(score,4),feature_count=len(ex),cad_feature_count=int(((fields['ce']>0)&(cv2.dilate(small,np.ones((3,3),np.uint8))>0)).sum()))
