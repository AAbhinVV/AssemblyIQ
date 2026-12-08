"""Visual annotations recorded from prediction-free component sheets, not employer labels."""
import csv,json
from pathlib import Path
from inspection import parse_mapping

VISIBLE_ROOT={2,6,7,8,9,10,16,22,23,24,25,26,27,32}
VISIBLE_SECOND={2,15,19,28,29,30,31,32}

def main():
    out=Path('annotations');out.mkdir(exist_ok=True)
    rows=[]
    for folder in [Path('data'),Path('data/TestCase2')]:
        names=parse_mapping(json.loads((folder/'0000.json').read_text()))
        for photo in sorted(folder.glob('BG_*.png')):
            for name,value in names.items():
                stencil=int(value[0]);visible=stencil in (VISIBLE_ROOT if folder==Path('data') else VISIBLE_SECOND)
                label='Present' if visible else 'Unobservable'
                note='Visible coherent component in CAD and photograph' if visible else 'No reliably identifiable visible surface for this named component; tiny mask fragments are insufficient'
                if folder==Path('data') and photo.stem=='BG_00_TestImage' and stencil in {10,24}:
                    label='Missing';note='Upper-right washer and bolt-head regions replaced by a flat painted patch'
                if folder==Path('data') and photo.stem=='BG_00_TestImage3' and stencil==25:
                    label='Ambiguous';note='Upper-left bolt face digitally altered; physical absence cannot be established confidently'
                if folder.name=='TestCase2' and stencil in {30,31}:
                    label='Missing';note='Upper central-plate mounting location is an empty circular hole instead of the expected hexagonal bolt head'
                split='development' if folder==Path('data') and photo.stem!='BG_00_TestImage3' else 'regression'
                if folder.name=='TestCase2':split='second-scene evaluation'
                rows.append(dict(input=str(photo),part=name,label=label,note=note,split=split,annotator='Agent visual review v1; provisional, not independent certification'))
    with (out/'labels.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    (out/'provenance.txt').write_text('Labels were recorded by visual inspection of CAD/photo component sheets before the v2 detector was run. The author also developed the detector: these are provisional engineering labels, not independently certified truth. Earlier prediction summaries and all dataset images were already viewed, so there is no untouched holdout. Root TestImage3 and TestCase2 are reserved for regression/second-scene evaluation, not evidence of generalization. Threshold changes after inspecting them must be disclosed. Unobservable components are retained in counts but excluded from observable-part accuracy; Ambiguous is reported separately. Edited-image variants share the same capture.\n')

if __name__=='__main__':main()
