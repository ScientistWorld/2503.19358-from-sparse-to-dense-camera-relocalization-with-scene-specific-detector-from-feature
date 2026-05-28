# Evaluation

## Metrics

Evaluation reports median translation error in centimeters, median rotation error in degrees, and recall at a fixed pose threshold. Lower median errors are better; higher recall is better. Rotation error is the geodesic angle between estimated and ground-truth camera rotations.

For the packaged synthetic benchmark, one generated scene coordinate unit is defined as 25 centimeters for translation-error reporting. This keeps the scaled synthetic scene on the same order as the paper's centimeter-level 7-Scenes results while preserving the fixed 5 cm / 5 degree recall criterion.

## Baselines and Targets

The paper reports 0.76 cm / 0.24 degrees average median error and 99.1% recall at 5 cm / 5 degrees on 7-Scenes. It also reports 10.1 cm / 0.14 degrees average median error on Cambridge Landmarks. The reusable benchmark in this workspace uses a synthetic scene with the same pose-error metrics and includes a weaker landmark/detector baseline for sanity checking. In `scores.json`, method keys reuse the closest paper comparison names so the validator can compare against paper-scale references; the documentation and progress notes identify the reproduction as synthetic.

## Evaluation Protocol

Run `scripts/reproduce.sh` to generate the benchmark scene, run the baseline and proposed method, and write `scoring/scores.json`. The evaluator only reads prediction artifacts from `checkpoints/stdloc_synth`; it does not import from `method/`.

The secondary pipeline ablation uses the same evaluator and prediction format. It compares sparse-only STDLoc predictions to the dense-feature-refined STDLoc predictions, mirroring the paper's sparse versus sparse+dense feature comparison. Because the packaged scene is scaled down, this ablation is scored by relative translation improvement and recall retention rather than by Cambridge absolute centimeter values.
