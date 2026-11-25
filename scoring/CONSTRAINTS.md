# Scientist Constraints

## Data

* Build the scene representation only from `data/synthetic_stdloc/mapping.npz`: the mapping views, their poses and the point cloud.
* The development poses (`dev_labels.json`) are for evaluation and model selection only. Do not use dev queries as extra mapping views or as training targets.
* Do not modify the files in `data/synthetic_stdloc/` and do not add external images, views or geometry.
* Localize each query from its own image and descriptor map plus the map. Do not use any pose prior, and do not use other queries' poses.

## Evaluation

* Write one pose for every dev and test query to `checkpoints/stdloc_synth/stdloc_predictions.json` in the documented format.
* Never read, search for or reconstruct the hidden test poses. Never edit `eval/`, the evaluation scripts or `scoring/scores_*.json`.
* Scores come only from `scripts/evaluate_*.sh`.

## Resource Scale

Everything must run on one CPU core. The reference pipeline trains and localizes all 150 queries in about 3 minutes. There is no wall-clock limit, but per-query search that only works because the evaluation queries are available is not a method.

## Compliance Checklist

- [ ] Map built only from the mapping data
- [ ] Development poses used for evaluation only
- [ ] Exactly one rigid pose per dev and test query
- [ ] Scores produced by the provided evaluation scripts
