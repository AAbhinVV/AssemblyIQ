"""Package source, supplied inputs, annotations and measured evidence; exclude local review DB."""
import hashlib,json,zipfile
from pathlib import Path

ROOT=Path(__file__).parent
FILES=['app.py','workspace_ui.py','inspection.py','shape_detector.py','storage.py','demo.py','run.py','metrics.py','annotation.py','labels.py','release_evaluation.py','verify_release.py','baseline_inspection.py','package_release.py','requirements.txt','requirements-lock.txt','README.md','STATUS.md','ARCHITECTURE.md','DEMO.txt','VALIDATION.txt','release-config.json']
paths=[ROOT/name for name in FILES]
for folder in ['.streamlit','tests','data','annotations','release-results']:
    paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='source-manifest.json')
paths.extend(p for p in (ROOT/'testing-results').glob('*.json'))
paths.append(ROOT/'testing-results'/'TEST-REPORT.txt')
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(ROOT/'release-results'/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
paths.append(ROOT/'release-results'/'source-manifest.json')
destination=ROOT.parent/'AssemblyIQ-v2-delivery.zip'
with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(set(paths)):z.write(p,Path('AssemblyIQ')/p.relative_to(ROOT))
with zipfile.ZipFile(destination) as z:assert z.testzip() is None
print(json.dumps(dict(path=str(destination),bytes=destination.stat().st_size,files=len(set(paths)),sha256=hashlib.sha256(destination.read_bytes()).hexdigest())))
