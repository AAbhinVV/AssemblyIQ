# Location and dimension verification

Problem 2 is an architecture proposal. The current application implements presence evidence only.

```mermaid
flowchart LR
 A[Calibrated camera and fixture] --> B[Lens correction and pose estimation]
 B --> C[CAD coordinate registration]
 C --> D[Part segmentation and landmark detection]
 D --> E[Position and angle deviation]
 D --> F[Metric dimensions and uncertainty]
 E --> G[Engineering tolerance rules]
 F --> G
 G --> H[Pass / fail / review with audit evidence]
```

## Acquisition and reference

Store camera intrinsics, distortion, calibration date and residuals. Capture a known-size target or fixture markers, stable lighting and reference poses. Associate each CAD part with nominal geometry, datum, dimensional tolerances and expected visibility. Version CAD and calibration together in every report.

## Measurement

Undistort the image, solve pose from known markers, then map visible landmarks into the engineering coordinate frame. A known plane permits millimetre measurements using its calibrated transform. For arbitrary depth use calibrated stereo, depth sensing or multiple views with 3D reconstruction; a rendered CAD PNG alone is insufficient to recover physical dimensions.

Compare part centroid/landmarks and orientation against nominal coordinates. Measure relevant boundaries, holes and distances; propagate calibration, pose and segmentation uncertainty. Pass only when the uncertainty interval lies within tolerance, fail when fully outside, otherwise request review. Occluded features and invalid calibration must abstain.

## Service boundary and operation

Separate versioned reference storage, image acquisition, registration, inference, metrology, tolerance decisions and report storage. Each inspection records input hashes, reference/calibration/model versions, transforms, per-part evidence, deviations, uncertainty, reviewer corrections and timestamps. A future API accepts reference ID and capture ID, returns an inspection ID, then exposes status and report. These services and API are proposed, not implemented.

## Validation

Compare measurements to certified gauges or coordinate measurement equipment across poses, lighting and parts. Track millimetre error, repeatability, uncertainty coverage, false accept/reject rate and review rate. Validate tolerance decisions per part family before factory use. Monitor calibration drift using a daily reference artifact and route failed checks to review.
