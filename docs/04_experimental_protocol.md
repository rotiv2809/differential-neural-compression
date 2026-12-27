# Experimental protocol

## Questions and controls
- Does the derivative objective improve over fairly tuned 0-Jet proximal Ridge?
- Is any improvement attributable to genuine tangent structure rather than Gram conditioning?
- Does an advantage survive equal parameters, calibration tokens and wall-clock budget?

## Required controls
Matched initialization, masks, data and preprocessing; separately tuned regularization; randomized derivative controls; identical model parameters; equal-time comparison; multiple seeds.

## Splits
Record document-level train/calibration, validation and final test splits. Select all hyperparameters on validation only. Never select checkpoints against the final test.

## Metrics
Report relative reconstruction error, PPL, teacher KL, parameter count, wall-clock time, hardware, precision, seeds, and variability. Distinguish locally compressed layers from complete-model compression.

## Historical experiments
Label exploratory runs separately. Do not merge metrics collected under incompatible protocols into a leaderboard.
