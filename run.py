"""Batch CLI: python run.py --cad ... --real ... --mask ... --mapping ... --out ..."""
import argparse
import json
from pathlib import Path
from inspection import inspect, read_image, overlay, bundle
from demo import fixture

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['cad', 'real', 'mask', 'mapping']:
        p.add_argument('--'+name)
    p.add_argument('--demo', action='store_true')
    p.add_argument('--reference', help='User-confirmed complete photograph of the same assembly/view')
    p.add_argument('--aligned', action='store_true')
    p.add_argument('--points', help='JSON array of four [cad_x,cad_y,photo_x,photo_y] rows')
    p.add_argument('--out', default='inspection-output.zip')
    args = p.parse_args()
    if args.demo:
        cad, real, mask, mapping, _ = fixture()
    else:
        if not all([args.cad, args.real, args.mask, args.mapping]):
            p.error('Provide --demo or all four input paths.')
        cad, real, mask = [read_image(x) for x in [args.cad, args.real, args.mask]]
        mapping = json.loads(Path(args.mapping).read_text())
    report, warped, masks = inspect(cad, real, mask, mapping, identity=args.demo or args.aligned, manual=json.loads(Path(args.points).read_text()) if args.points else None, reference=read_image(args.reference) if args.reference else None)
    report['source'] = 'Synthetic demonstration' if args.demo else 'User dataset'
    Path(args.out).write_bytes(bundle(report, overlay(cad, masks, report['parts']), overlay(warped, masks, report['parts'])))
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
