"""Repeatability, latency and release-export checks; does not tune the detector."""
import io,json,time,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from inspection import inspect,read_image,overlay,bundle

def main():
    out=Path('release-results');runs=[]
    c,r,m=[read_image(Path('data')/n) for n in ['FG_00.png','BG_00.png','Mask_00_00.bmp']]
    mapping=json.loads(Path('data/0000.json').read_text());previous=None
    for i in range(3):
        start=time.perf_counter();report,w,masks=inspect(c,r,m,mapping)
        decisions=[(p['part'],p['status'],p['evidence_score']) for p in report['parts']]
        if previous is not None:assert decisions==previous,'Non-repeatable decisions'
        previous=decisions
        export_start=time.perf_counter();payload=bundle(report,overlay(c,masks,report['parts']),overlay(w,masks,report['parts']))
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            assert z.testzip() is None
            assert json.loads(z.read('inspection.json'))['parts']==report['parts']
            assert len(z.read('parts.csv').decode().splitlines())==33
            assert Image.open(io.BytesIO(z.read('cad_overlay.png'))).size==Image.fromarray(c).size
        runs.append(dict(engine_seconds=report['runtime_seconds'],overlay_export_seconds=round(time.perf_counter()-export_start,3),end_to_end_seconds=round(time.perf_counter()-start,3),export_bytes=len(payload)))
        print(runs[-1],flush=True)
    for path in out.glob('*.zip'):
        with zipfile.ZipFile(path) as z:assert z.testzip() is None
    data=dict(repeats=3,consistent=True,runs=runs,median_seconds=float(np.median([r['end_to_end_seconds'] for r in runs])),p95_seconds=float(np.percentile([r['end_to_end_seconds'] for r in runs],95)),note='Three repeats of one scene only; p95 is descriptive, not a production latency estimate')
    (out/'repeatability.json').write_text(json.dumps(data,indent=2));print(data,flush=True)

if __name__=='__main__':main()
