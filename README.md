# AssemblyIQ v2

CAD-guided component inspection with named overlays, shape evidence, manual alignment, persistent human review and reproducible evaluation.

**Current release: assisted inspection, with measured limitations.** On 63 provisionally labeled observable part instances, v2 detects 2 of 4 missing instances with no false missing alerts. The two empty mounting holes in TestCase2 remain review cases. Labels were recorded by the same agent that developed the detector, not independently certified. See `release-results/comparison.json`, `annotations/provenance.txt` and `STATUS.md`.

## Install and run

Tested on Windows with Python 3.13.15. Open a terminal in this directory:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python -m streamlit run app.py
```

Open http://127.0.0.1:8501. Stop and restart Streamlit after upgrading source files; old imported modules may remain loaded during a live update. The runtime requirement list is `requirements.txt`; the complete tested environment is pinned in `requirements-lock.txt`.

## Five-minute demonstration

1. Select **Local dataset** and folder `data`.
2. Select `data/FG_00.png`, photograph `data/BG_00_TestImage.png`, and **Automatic features**. Leave the optional complete-photo reference empty. Click **Run inspection**.
3. Expected v2 counts: **10 present, 2 missing candidates, 2 review, 18 unobservable**. The two candidates are the upper-right washer and bolt-head region, separately named by the supplied mapping.
4. Select either flagged component to inspect the CAD/photo crops and shape evidence. Use **Show registration blend** to examine doubled boundaries.
5. Record human decisions and click **Save human review**. Download the evidence ZIP, which separates algorithm output from human review.
6. Run the original `BG_00.png`: expected **13 present, 0 missing candidates, 1 review, 18 unobservable**.
7. Select TestCase2 to demonstrate the limitation: its empty upper holes receive review rather than confident missing decisions. Do not describe this scene as fully solved.

The Synthetic demonstration offers a small deterministic smoke test; it is not a real-world accuracy benchmark.

## Input formats and registration

The supplied dataset uses `FG_00.png` for CAD, `BG_*.png` for photographs, `Mask_00_00.bmp` for the stencil mask and `0000.json` for Name/StencilValue mappings. These stencil values are encoded as `[value,0,0]`. Anti-aliased masks contain isolated pixels matching unrelated IDs; v2 removes incoherent fragments before extracting components. Removed/no coherent surfaces are reported as unobservable, not absent.

Local dataset mode also recognizes `<prefix>_CAD.png`, `<prefix>_Real.*`, `<prefix>_Mask.png` and `<prefix>_PartNamesToPixelMap.json`. Upload mode accepts the four inputs separately, up to 100 MB per file. Generic JSON supports `{"Bracket":40,"Motor":[80,120,160]}`; scalar values mean grayscale RGB. CAD/mask dimensions must match.

For automatic alignment failures, select **Interactive matching points**, open **Alignment**, click the same four well-spaced landmarks in both images, add each pair and save. Alternatively enter four rows of `cad_x,cad_y,photo_x,photo_y`. With a complete-photo reference, fitting points describe CAD-to-reference correspondence. Already aligned mode is an explicit user assertion and requires equal dimensions.

Add at least two different landmarks in the independent validation field to measure registration error in CAD pixels, then rerun inspection. They are not used to fit the transform. If the worst supplied error exceeds 5% of a component's smaller dimension, that component requires review. Real-data landmark accuracy has not been independently certified. Perspective transforms cannot remove arbitrary 3D parallax.

An optional confirmed complete photograph can supply reference edges instead of rendered CAD boundaries. Confirm completeness before using it. This enhancement is supplementary to the required CAD-only path; no automatic assumption is made by the UI.

## Evidence and persistence

Shape evidence combines orientation-compatible boundary support (70%) and nearby edge support (30%). Processing is normalized to a maximum width of 1,600 pixels. Local matching is bounded to 2% of component width, capped at 12 processing pixels. Default thresholds are 0.20 missing candidate and 0.45 present; weak or conflicting evidence yields review. Missing candidates additionally need low local contrast. Scores are not probabilities.

Local SQLite records in `local-state/` retain inspections, registration points and human review. An input/settings/version hash identifies each inspection. Input changes hide stale results and exports. Hosted filesystems may be ephemeral; there is no account system or shared durable backend. Evidence ZIPs contain JSON, CSV, full-resolution CAD/photo overlays and separate human review when recorded. Photographs are displayed in CAD coordinates; these are not original-coordinate masks.

## CLI and evaluation

```powershell
python run.py --demo --out demo-evidence.zip
python run.py --cad data/FG_00.png --real data/BG_00_TestImage.png --mask data/Mask_00_00.bmp --mapping data/0000.json --out inspection.zip
python -m pytest -q --basetemp=local-state/test-temp
python release_evaluation.py
python verify_release.py
```

CLI options `--aligned`, `--points points.json` and `--reference complete-photo.png` cover registration/reference choices. `metrics.py report.json labels.csv` computes metrics; its label input contains `part,label`, with Present/Missing/Unobservable/Ambiguous values. `release_evaluation.py` selects labels by input from the full annotation CSV.

`annotations/` contains prediction-free component sheets, provisional labels, notes and provenance. `release-results/` contains current reports, example output boards, baseline comparisons and runtime checks. `testing-results/` and `baseline_inspection.py` preserve the earlier baseline. Old `audit_testing.py`/`evaluate.py` are historical audit helpers; use the v2 commands above for current evaluation.

## Submission and hosting

Submit the runnable source, README, measured results, real-data output boards and architecture. `ARCHITECTURE.md` covers the proposed location/dimension extension; physical metrology is not implemented. `DEMO.txt` gives a short walkthrough.

No external repository, live deployment or assignment submission has been made. To host, deploy this app with its requirements and a writable local-state directory; provide uploaded inputs or authorized bundled data. Verify the deployed workflow before sharing a link. Local execution is the tested release path.
