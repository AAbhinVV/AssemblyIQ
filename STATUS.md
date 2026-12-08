# AssemblyIQ v2 release status

## Delivered

- Coherent stencil regions: render noise no longer creates comparison regions spanning unrelated components.
- CAD-only shape evidence with orientation matching, local contrast, bounded search and normalized processing.
- Explicit Unobservable status, evidence crops and registration blend.
- Interactive four-point selection, saved correspondences and independent landmark validation fields.
- SQLite inspection/history/review persistence; algorithm decisions remain separate from human decisions.
- Versioned configuration and report identifiers, stale-result protection, cached image decoding and exports.
- Prediction-free annotation sheets, provisional labels, repeatable evaluation and release evidence.

## Measured against provisional visual labels

There are 160 listed part instances across five photos: 63 observable labels, 96 unobservable and 1 ambiguous. Root image variants share a single capture. The same agent developed the detector and annotated the images; no untouched independent holdout exists.

| Metric | Frozen baseline | v2 |
|---|---:|---:|
| Correct missing candidates | 2 | 2 |
| False missing candidates on labeled present parts | 35 | 0 |
| Missed missing instances, including review | 2 | 2 |
| Missing precision | 5.4% | 100% (2/2 alerts) |
| Missing recall | 50% | 50% (2/4 missing instances) |
| Missing F1 | 9.8% | 66.7% |

The high precision rests on only two alerts and is not evidence of broad accuracy. The TestCase2 empty holes remain review cases, so the planned recall target was not achieved. No labeled missing instance is classified Present by v2. Thresholds were frozen after development on the three root examples; TestImage3 and TestCase2 outcomes were reported without threshold tuning. Mask normalization was a subsequent performance change and all five inputs were re-evaluated.

V2 median engine time across five images: 3.444 seconds. Three original-image repeats gave consistent decisions, a 7.255-second median end-to-end path including overlays/export, and descriptive p95 of 7.423 seconds. Three runs are insufficient for a production latency claim. Earlier development had unexplained long timing outliers, preserved in development/audit logs; do not omit them from performance history.

Automated checks: see VALIDATION.txt. Browser inspection confirmed the current real-data removal example displays 10 present, 2 missing candidates, 2 review and 18 unobservable after a fresh server restart. The interactive registration panel mounts in the browser. Real-data landmark error and exhaustive upload/browser interaction coverage remain unmeasured.

## Remaining limitations

The assignment's automatic detection goal is only partly met: TestCase2 needs review. The release is an assisted inspection demonstration, not unattended factory inspection. Shape ambiguity, lighting, shallow depth differences and hidden components remain failure modes. Annotation review by the user or an independent reviewer is needed before relying on the metrics.

The next accuracy iteration should collect independent complete/missing views of the second assembly and evaluate a hole-versus-fastener geometry detector without tuning on these same five images. No custom model training, authentication, billing or physical metrology was added. Hosting and submission are not completed.
