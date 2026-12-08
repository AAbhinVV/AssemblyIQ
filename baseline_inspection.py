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
    for name, value in mapping.items():
        target = np.repeat(value, 3) if len(value) == 1 else value
        region = np.all(mask == target, axis=2).astype(np.uint8)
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
        k1, d1 = detector.detectAndCompute(cv2.cvtColor(cad, cv2.COLOR_RGB2GRAY), None)
        k2, d2 = detector.detectAndCompute(cv2.cvtColor(real, cv2.COLOR_RGB2GRAY), None)
        if d1 is None or d2 is None or len(d1) < 8 or len(d2) < 8:
            raise ValueError('Too few features for automatic alignment. Use four-point registration.')
        matches = cv2.BFMatcher().knnMatch(d2, d1, k=2)
        good = [a for pair in matches if len(pair) == 2 for a, b in [pair] if a.distance < .72 * b.distance]
        if len(good) < 8:
            raise ValueError('Too few CAD/photo matches. Use four-point registration.')
        src = np.float32([k2[m.queryIdx].pt for m in good])
        dst = np.float32([k1[m.trainIdx].pt for m in good])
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


def inspect(cad, real, mask, mapping, manual=None, identity=False, missing=.22, present=.62, tolerance=4, reference=None):
    started = time.perf_counter()
    if mask.shape != cad.shape:
        raise ValueError('CAD and mask dimensions must match exactly.')
    if not 0 <= missing < present <= 1:
        raise ValueError('Thresholds must satisfy 0 ≤ missing < present ≤ 1.')
    masks = part_masks(mask, parse_mapping(mapping))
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
    ce, re = edges(evidence_reference), edges(warped)
    distance = cv2.distanceTransform((re == 0).astype(np.uint8), cv2.DIST_L2, 3)
    rows = []
    for name, region in masks.items():
        area = int(region.sum())
        if area == 0:
            rows.append(dict(part=name, status='Needs review', evidence_score=0.0, coverage=0.0, expected_edge_pixels=0, reason='Not visible in reference mask; presence cannot be inferred'))
            continue
        coverage = float(valid[region > 0].mean())
        # Include rendered boundaries; textureless parts otherwise have no usable evidence.
        inner = cv2.dilate(region, np.ones((3, 3), np.uint8)) > 0
        expected = (ce > 0) & inner
        n = int(expected.sum())
        score = float((distance[expected] <= tolerance).mean()) if n else 0.0
        status = 'Needs review'
        reason = 'Ambiguous edge evidence'
        if coverage < .95:
            reason = 'Part region outside photograph'
        elif n < 15:
            reason = 'Insufficient internal CAD features'
        elif score >= present:
            status, reason = 'Present', 'Strong internal edge correspondence'
        elif score <= missing:
            status, reason = 'Missing candidate', 'Low correspondence; confirm lighting and occlusion'
        rows.append(dict(part=name, status=status, evidence_score=round(score, 4), coverage=round(coverage, 4), expected_edge_pixels=n, reason=reason))
    return dict(parts=rows, alignment=dict(method=method, quality=quality, photo_to_cad=matrix.tolist()), runtime_seconds=round(time.perf_counter()-started, 3), thresholds=dict(missing=missing, present=present, tolerance=tolerance)), warped, masks


COLORS = {'Present': (18, 175, 115), 'Missing candidate': (231, 68, 65), 'Needs review': (235, 166, 42)}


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
        writer = csv.DictWriter(csv_buffer, fieldnames=report['parts'][0].keys())
        writer.writeheader(); writer.writerows(report['parts'])
        z.writestr('parts.csv', csv_buffer.getvalue())
        z.writestr('cad_overlay.png', png(cad_overlay))
        z.writestr('photo_in_cad_coordinates.png', png(real_overlay))
    return buffer.getvalue()
