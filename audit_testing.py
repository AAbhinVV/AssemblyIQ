"""Reproducible functional audit; prediction counts are not accuracy measurements."""
import hashlib
import io
import json
import time
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from inspection import inspect,read_image,overlay,bundle

out=Path('testing-results');out.mkdir(exist_ok=True)
records=[]
for folder in [Path('data'),Path('data/TestCase2')]:
    c=read_image(folder/'FG_00.png');m=read_image(folder/'Mask_00_00.bmp')
    mapping=json.loads((folder/'0000.json').read_text())
    for photo in sorted(folder.glob('BG_*.png')):
        r=read_image(photo)
        modes=['cad-only','photo-reference-assumption'] if folder==Path('data') else ['cad-only']
        for mode in modes:
            start=time.perf_counter()
            key=folder.name+'-'+photo.stem+'-'+mode
            record=dict(input=str(photo),mode=mode,input_sha256=hashlib.sha256(photo.read_bytes()).hexdigest())
            try:
                report,warped,masks=inspect(c,r,m,mapping,reference=read_image(folder/'BG_00.png') if mode!='cad-only' else None)
                rows=report['parts'];counts=dict(Counter(x['status'] for x in rows))
                assert len(rows)==len({x['part'] for x in rows})==32
                assert sum(counts.values())==32
                assert all(0<=x['evidence_score']<=1 for x in rows)
                co,ro=overlay(c,masks,rows),overlay(warped,masks,rows)
                payload=bundle(report,co,ro)
                with zipfile.ZipFile(io.BytesIO(payload)) as z:
                    assert z.testzip() is None
                    assert json.loads(z.read('inspection.json'))['parts']==rows
                    assert len(z.read('parts.csv').decode().splitlines())==33
                    for image in ['cad_overlay.png','photo_in_cad_coordinates.png']:
                        assert Image.open(io.BytesIO(z.read(image))).size==(c.shape[1],c.shape[0])
                (out/(key+'.json')).write_text(json.dumps(report,indent=2))
                record.update(success=True,parts=32,counts=counts,review_rate=counts.get('Needs review',0)/32,decision_coverage=1-counts.get('Needs review',0)/32,engine_seconds=report['runtime_seconds'],export_integrity='passed',alignment=report['alignment']['quality'])
            except Exception as exc:
                record.update(success=False,error=str(exc))
            record['total_seconds']=round(time.perf_counter()-start,3)
            records.append(record)
            print(json.dumps(record),flush=True)
            (out/'audit.json').write_text(json.dumps(records,indent=2))
summary={}
for mode in ['cad-only','photo-reference-assumption']:
    group=[r for r in records if r['mode']==mode]
    good=[r for r in group if r['success']]
    summary[mode]=dict(runs=len(group),successful=len(good),export_checks_passed=len(good),median_engine_seconds=float(np.median([r['engine_seconds'] for r in good])) if good else None,total_predictions=sum(r['parts'] for r in good),total_counts=dict(sum((Counter(r['counts']) for r in good),Counter())))
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
