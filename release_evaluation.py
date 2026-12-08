"""Evaluate against provisional visual labels; old reports remain frozen baselines."""
import csv,hashlib,json,time,sys
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw
from inspection import inspect,read_image,overlay,bundle
from metrics import evaluate

def main():
    development='--development' in sys.argv
    out=Path('release-results');out.mkdir(exist_ok=True)
    with open('annotations/labels.csv',newline='',encoding='utf-8') as f:labels=list(csv.DictReader(f))
    reports=[]
    for folder in [Path('data'),Path('data/TestCase2')]:
        if development and folder.name=='TestCase2':continue
        c=read_image(folder/'FG_00.png');m=read_image(folder/'Mask_00_00.bmp');mapping=json.loads((folder/'0000.json').read_text())
        for photo in sorted(folder.glob('BG_*.png')):
            truth={r['part']:r['label'] for r in labels if r['input']==str(photo)}
            phase=next(r['split'] for r in labels if r['input']==str(photo))
            if development and phase!='development':continue
            key=folder.name+'-'+photo.stem
            start=time.perf_counter();r=read_image(photo)
            report,warped,masks=inspect(c,r,m,mapping)
            report['input']=str(photo);report['input_sha256']=hashlib.sha256(photo.read_bytes()).hexdigest()
            report['label_provenance']='Agent provisional visual labels; no independent holdout'
            report['metrics']=evaluate(report,truth)
            co,ro=overlay(c,masks,report['parts']),overlay(warped,masks,report['parts'])
            (out/(key+'.zip')).write_bytes(bundle(report,co,ro))
            (out/(key+'.json')).write_text(json.dumps(report,indent=2))
            board=Image.new('RGB',(1600,690),'#f4f5f1');d=ImageDraw.Draw(board)
            for i,img in enumerate([co,ro]):
                im=Image.fromarray(img);im.thumbnail((790,600));board.paste(im,(i*800,45))
            d.text((15,10),'AssemblyIQ v2 | '+str(photo)+' | CAD / registered photograph',fill='black')
            d.text((15,655),str(dict(Counter(p['status'] for p in report['parts'])))+' | provisional labels; see JSON for metrics',fill='black')
            board.save(out/(key+'.png'))
            baseline_path=Path('testing-results')/(key+'-cad-only.json')
            baseline=evaluate(json.loads(baseline_path.read_text()),truth) if baseline_path.exists() else None
            item=dict(input=str(photo),phase=phase,counts=dict(Counter(p['status'] for p in report['parts'])),v2=report['metrics'],baseline=baseline,engine_seconds=report['runtime_seconds'],end_to_end_seconds=round(time.perf_counter()-start,3))
            reports.append(item);print(json.dumps(item),flush=True)
            (out/('development.json' if development else 'comparison.json')).write_text(json.dumps(reports,indent=2))
    if not development:
        totals={}
        for version in ['baseline','v2']:
            tp=sum(r[version]['missing_tp'] for r in reports);fp=sum(r[version]['missing_fp'] for r in reports);fn=sum(r[version]['missing_fn_including_review'] for r in reports)
            totals[version]=dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,median_engine_seconds=float(np.median([r['engine_seconds'] for r in reports])) if version=='v2' else None)
        (out/'aggregate.json').write_text(json.dumps(totals,indent=2));print(totals,flush=True)

if __name__=='__main__':main()
