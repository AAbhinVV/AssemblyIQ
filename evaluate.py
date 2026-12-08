"""Run every downloaded assignment photo; failures remain explicit in summary."""
import json
from pathlib import Path
from collections import Counter
from inspection import read_image, inspect, overlay, bundle

def main():
    out=Path('evidence'); out.mkdir(exist_ok=True)
    summary=[]
    for folder in [Path('data'), Path('data/TestCase2')]:
        for photo in sorted(folder.glob('BG_*.png')):
            name=folder.name+'-'+photo.stem
            c,r,m=[read_image(p) for p in [folder/'FG_00.png',photo,folder/'Mask_00_00.bmp']]
            mapping=json.loads((folder/'0000.json').read_text())
            try:
                report,warped,masks=inspect(c,r,m,mapping)
                report['registration_assumption']='Automatic registration; visual confirmation required'
            except ValueError as exc:
                # Dataset renders closely share the photo framing, but this is not an automatic success.
                report,warped,masks=inspect(c,r,m,mapping,identity=True)
                report['automatic_alignment_failure']=str(exc)
                report['registration_assumption']='Identity transform for diagnostic output only; all decisions require registration review'
                for row in report['parts']:
                    row['provisional_status']=row['status']
                    row['status']='Needs review'
                    row['reason']='Automatic registration failed; verify manual correspondences before deciding'
            report['input']=str(photo)
            co,ro=overlay(c,masks,report['parts']),overlay(warped,masks,report['parts'])
            (out/(name+'.zip')).write_bytes(bundle(report,co,ro))
            (out/(name+'.json')).write_text(json.dumps(report,indent=2))
            from PIL import Image,ImageDraw
            a=Image.fromarray(co); b=Image.fromarray(ro)
            a.thumbnail((800,600)); b.thumbnail((800,600))
            board=Image.new('RGB',(1600,660),'#f4f5f1'); board.paste(a,(0,45)); board.paste(b,(800,45))
            d=ImageDraw.Draw(board); d.text((15,12),'AssemblyIQ | '+name+' | Reference CAD / registered photograph',fill='black')
            d.text((15,630),report['registration_assumption'],fill='black')
            board.save(out/(name+'.png'))
            summary.append(dict(input=str(photo),alignment=report['alignment']['method'],automatic_failed='automatic_alignment_failure' in report,counts=dict(Counter(p['status'] for p in report['parts'])),runtime_seconds=report['runtime_seconds']))
            print(summary[-1],flush=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__': main()
