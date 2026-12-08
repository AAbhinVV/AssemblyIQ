"""Conservative, training-free CAD/photo comparison. Coordinates are in CAD pixels."""
import io
import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read_image(source):
    return np.array(Image.open(source).convert('RGB'))


def parse_mapping(raw):
    if isinstance(raw, dict) and len(raw) == 1 and isinstance(next(iter(raw.values())), list) and all(isinstance(e, dict) for e in next(iter(raw.values()))):
        entries = next(iter(raw.values()))
        if any('Name' not in e or 'StencilValue' not in e for e in entries):
            raise ValueError('Stencil records must contain Name and StencilValue.')
        raw = {str(e['Name']) + f" [stencil {e['StencilValue']}]": [e['StencilValue'], 0, 0] for e in entries}
    if not isinstance(raw, dict) or not raw:
        raise ValueError('Mapping must be a nonempty JSON object: part name → pixel value or RGB array.')
    result = {}
    for name, value in raw.items():
        if isinstance(value, dict):
            value = value.get('pixel_value', value.get('pixelValue', value.get('color')))
        values = np.asarray(value)
        if values.size not in (1, 3) or not np.issubdtype(values.dtype, np.number):
            raise ValueError(f'Unsupported mapping for {name}: use an integer or [R,G,B].')
        if np.any(values < 0) or np.any(values > 255) or np.any(values != values.astype(int)):
            raise ValueError(f'Pixel value outside 0–255 for {name}.')
        result[str(name)] = values.astype(np.uint8).reshape(-1)
    return result


def part_masks(mask, mapping):
    masks = {}
    packed=mask[:,:,0].astype(np.uint32)*65536+mask[:,:,1].astype(np.uint32)*256+mask[:,:,2].astype(np.uint32)
    for name, value in mapping.items():
        target = np.repeat(value, 3) if len(value) == 1 else value
        code=int(target[0])*65536+int(target[1])*256+int(target[2])
        region = (packed == code).astype(np.uint8)
        if max(region.shape) > 1600:
            # Rendered stencil anti-aliasing creates isolated pixels equal to unrelated IDs.
            scale=1600/max(region.shape);size=(round(region.shape[1]*scale),round(region.shape[0]*scale))
            reduced=cv2.resize(region,size,interpolation=cv2.INTER_NEAREST)
            reduced = cv2.morphologyEx(reduced, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(reduced)
            if count > 1:
                areas=stats[1:,cv2.CC_STAT_AREA]
                minimum=max(16,int(areas.max()*.02))
                keep=np.flatnonzero(areas>=minimum)+1
                lookup=np.zeros(count,np.uint8);lookup[keep]=1
                reduced=lookup[labels]
            region &= cv2.resize(reduced,(region.shape[1],region.shape[0]),interpolation=cv2.INTER_NEAREST)
        masks[name] = region
    return masks


def edges(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 120)


def edge_registration(cad, real):
    """Local registration for approximately matched viewpoints; never global pose recovery."""
    if cad.shape != real.shape:
        raise ValueError('Local edge registration requires matched image dimensions.')
    scale = min(1., 1000 / cad.shape[1])
    def field(rgb):
        small = cv2.resize(rgb, None, fx=scale, fy=scale)
        e = edges(small)
        return cv2.GaussianBlur(e.astype(np.float32)/255, (9,9), 2)
    a,b=field(cad),field(real)
    silhouette = (cv2.resize(cad, (a.shape[1],a.shape[0])).max(axis=2)>15).astype(np.uint8)
    silhouette = cv2.erode(silhouette,np.ones((15,15),np.uint8))
    a *= silhouette
    b *= silhouette
    try:
        correlation, warp=cv2.findTransformECC(a,b,np.eye(2,3,dtype=np.float32),cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,100,1e-5),None,5)
    except cv2.error as exc:
        raise ValueError('Edge registration did not converge; use four-point registration.') from exc
    if correlation < .35 or not np.isfinite(warp).all() or np.linalg.norm(warp[:,:2]-np.eye(2)) > .25:
        raise ValueError('Edge registration has insufficient agreement; use four-point registration.')
    warp[:,2] /= scale
    return np.linalg.inv(np.vstack([warp,[0,0,1]])), f'Local edge ECC correlation {correlation:.3f}; verify overlay and depth parallax'


def align(cad, real, manual=None, identity=False):
    h, w = cad.shape[:2]
    if manual is not None:
        pts = np.asarray(manual, np.float32)
        if pts.shape != (4, 4) or not np.isfinite(pts).all():
            raise ValueError('Provide four rows: CAD x, CAD y, photo x, photo y.')
        src, dst = np.ascontiguousarray(pts[:, 2:]), np.ascontiguousarray(pts[:, :2])
        if abs(cv2.contourArea(cv2.convexHull(src))) < 100 or abs(cv2.contourArea(cv2.convexHull(dst))) < 100:
            raise ValueError('Choose four well-spaced, non-collinear points.')
        matrix = cv2.getPerspectiveTransform(src, dst)
        method, quality = 'Manual four-point registration', 'User supplied; verify overlay'
    elif identity:
        if cad.shape != real.shape:
            raise ValueError('Already aligned requires equal image sizes.')
        matrix = np.eye(3)
        method, quality = 'Already aligned', 'User asserted; verify overlay'
    else:
        detector = cv2.SIFT_create(nfeatures=5000)
        s1=min(1.,1600/cad.shape[1]);s2=min(1.,1600/real.shape[1])
        small1=cv2.resize(cad,None,fx=s1,fy=s1);small2=cv2.resize(real,None,fx=s2,fy=s2)
        k1, d1 = detector.detectAndCompute(cv2.cvtColor(small1, cv2.COLOR_RGB2GRAY), None)
        k2, d2 = detector.detectAndCompute(cv2.cvtColor(small2, cv2.COLOR_RGB2GRAY), None)
        if d1 is None or d2 is None or len(d1) < 8 or len(d2) < 8:
            raise ValueError('Too few features for automatic alignment. Use four-point registration.')
        matches = cv2.BFMatcher().knnMatch(d2, d1, k=2)
        good = [a for pair in matches if len(pair) == 2 for a, b in [pair] if a.distance < .72 * b.distance]
        if len(good) < 8:
            raise ValueError('Too few CAD/photo matches. Use four-point registration.')
        src = np.float32([k2[m.queryIdx].pt for m in good])/s2
        dst = np.float32([k1[m.trainIdx].pt for m in good])/s1
        matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 4)
        count = int(inliers.sum()) if inliers is not None else 0
        if matrix is None or count < 8 or count / len(good) < .4:
            matrix, quality = edge_registration(cad, real)
            warped = cv2.warpPerspective(real, matrix, (w,h))
            valid = cv2.warpPerspective(np.ones(real.shape[:2],np.uint8),matrix,(w,h),flags=cv2.INTER_NEAREST)
            return warped,valid,matrix,'Local affine edge registration',quality
        selected = dst[inliers.ravel().astype(bool)]
        if cv2.contourArea(cv2.convexHull(selected)) / (w*h) < .03:
            raise ValueError('Matches cover too little of the assembly. Use four-point registration.')
        method, quality = 'SIFT + RANSAC homography', f'{count}/{len(good)} inlier matches; verify overlay'
    warped = cv2.warpPerspective(real, matrix, (w, h))
    valid = cv2.warpPerspective(np.ones(real.shape[:2], np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST)
    return warped, valid, matrix, method, quality


def inspect(cad, real, mask, mapping, manual=None, identity=False, missing=.20, present=.45, tolerance=4, reference=None, validation_points=None):
    started = time.perf_counter()
    if cad.ndim!=3 or real.ndim!=3 or mask.ndim!=3 or min(cad.shape[:2])<16 or min(real.shape[:2])<16:
        raise ValueError('Images must be RGB with dimensions of at least 16 pixels.')
    if mask.shape != cad.shape:
        raise ValueError('CAD and mask dimensions must match exactly.')
    if not 0 <= missing < present <= 1 or tolerance<1 or tolerance>30:
        raise ValueError('Thresholds must satisfy 0 ≤ missing < present ≤ 1.')
    masks = part_masks(mask, parse_mapping(mapping))
    warped = valid = matrix = method = quality = None
    if reference is None:
        warped, valid, matrix, method, quality = align(cad, real, manual, identity)
    evidence_reference = cad
    if reference is not None:
        ref_warped, ref_valid, ref_matrix, ref_method, ref_quality = align(cad, reference, manual, identity)
        _, _, query_to_reference, _, query_quality = align(reference, real, identity=np.array_equal(reference, real))
        matrix = ref_matrix @ query_to_reference
        warped = cv2.warpPerspective(real,matrix,(cad.shape[1],cad.shape[0]))
        valid = cv2.warpPerspective(np.ones(real.shape[:2],np.uint8),matrix,(cad.shape[1],cad.shape[0]),flags=cv2.INTER_NEAREST) * ref_valid
        evidence_reference = ref_warped
        method = 'Confirmed complete photo reference + ' + ref_method
        quality = ref_quality + '; query: ' + query_quality
    from shape_detector import prepare,evidence,VERSION
    fields=prepare(cad,warped,reference=evidence_reference if reference is not None else None)
    validation_errors=None
    if validation_points is not None:
        points=np.asarray(validation_points,np.float32)
        if points.ndim!=2 or points.shape[1]!=4 or len(points)<2 or not np.isfinite(points).all():
            raise ValueError('Use at least two independent validation rows: CAD x,y, photo x,y.')
        if manual is not None and reference is None and any(np.all(np.isclose(p,np.asarray(manual)),axis=1).any() for p in points):
            raise ValueError('Validation landmarks must differ from fitting correspondences.')
        projected=cv2.perspectiveTransform(np.ascontiguousarray(points[:,2:]).reshape(-1,1,2),matrix)[:,0,:]
        validation_errors=np.linalg.norm(projected-points[:,:2],axis=1)
    rows = []
    for name, region in masks.items():
        area = int(region.sum())
        if area == 0:
            rows.append(dict(part=name, status='Unobservable', evidence_score=0.0, coverage=0.0, expected_edge_pixels=0, reason='No coherent visible region after stencil noise filtering',visibility='Unobservable',shape_support=0.,edge_support=0.,contrast=0.,contrast_ratio=0.,local_offset=[0,0],alignment_support=0.,feature_count=0,visible=False))
            continue
        coverage = float(valid[region > 0].mean())
        ev=evidence(region,fields,tolerance,photo_reference=reference is not None)
        n=ev['feature_count'];score=ev['alignment_support']
        status = 'Needs review'
        reason = 'Ambiguous edge evidence'
        if coverage < .95:
            reason = 'Part region outside photograph'
        elif not ev['visible']:
            status,reason='Unobservable','Insufficient coherent visible surface'
        elif n < 15 or ev['cad_feature_count']<15:
            reason='Insufficient reference features to decide presence'
        elif score >= present:
            status, reason = 'Present', 'Component shape and photographed boundaries agree'
        elif score <= missing and ev['contrast']<=12:
            status, reason = 'Missing candidate', 'Weak expected shape and low local component contrast'
        if validation_errors is not None and status!='Unobservable':
            ys,xs=np.where(region)
            limit=.05*min(xs.max()-xs.min()+1,ys.max()-ys.min()+1)
            if float(validation_errors.max())>limit:
                status,reason='Needs review','Independent alignment error exceeds 5% of this component size'
        rows.append(dict(part=name, status=status, evidence_score=round(score, 4), coverage=round(coverage, 4), expected_edge_pixels=n, reason=reason,visibility='Unobservable' if status=='Unobservable' else 'Visible',**ev))
    return dict(processing_version=VERSION,parts=rows, alignment=dict(method=method, quality=quality, photo_to_cad=matrix.tolist(),landmark_error_pixels=float(np.median(validation_errors)) if validation_errors is not None else None,landmark_errors_pixels=validation_errors.tolist() if validation_errors is not None else None,validation_landmarks=points.tolist() if validation_errors is not None else None), runtime_seconds=round(time.perf_counter()-started, 3), thresholds=dict(missing=missing, present=present, tolerance=tolerance,processing_max_width=1600)), warped, masks


COLORS = {'Present': (18, 175, 115), 'Missing candidate': (231, 68, 65), 'Needs review': (235, 166, 42),'Unobservable':(145,150,150)}


def overlay(image, masks, rows):
    out = image.copy()
    for row in rows:
        region = masks[row['part']]
        color = COLORS[row['status']]
        sel = region > 0
        out[sel] = (.77 * out[sel] + .23 * np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, 2)
    return out


def png(image):
    b = io.BytesIO()
    Image.fromarray(image).save(b, format='PNG')
    return b.getvalue()


def bundle(report, cad_overlay, real_overlay):
    import csv
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('inspection.json', json.dumps(report, indent=2))
        csv_buffer = io.StringIO()
        writer = csv.DictWriter(csv_buffer, fieldnames=list(dict.fromkeys(k for row in report['parts'] for k in row)))
        writer.writeheader(); writer.writerows(report['parts'])
        z.writestr('parts.csv', csv_buffer.getvalue())
        if 'human_review' in report:
            z.writestr('human_review.json',json.dumps(report['human_review'],indent=2))
        z.writestr('cad_overlay.png', png(cad_overlay))
        z.writestr('photo_in_cad_coordinates.png', png(real_overlay))
    return buffer.getvalue()
