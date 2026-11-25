# Experiment Overview

## synthetic_relocalization (weight 1.0)

**Question.** Given a map built only from posed mapping views and an imperfect SfM-style point cloud, how accurately and how reliably can a system recover the full 6-DoF pose of new query views, with no pose prior? The queries differ from the mapping data in three ways:
* they are taken away from the mapping trajectory;
* they are degraded by noise and an appearance change;
* they are partly hidden by objects that are not in the map.

**Hidden test.** 100 query views whose poses exist only inside the hidden evaluator. 50 development queries from the same distribution have public poses. The comparison point is a sparse baseline with the same input/output contract.

**What the metrics establish.**
* *Precision* (the benefit side): `median_translation_cm` (primary), `median_rotation_deg` and `recall_1cm_1deg`. These measure how close typical poses get to the truth, below the thresholds at which current systems already saturate.
* *Reliability* (the constraint side): `recall_5cm_5deg`, `recall_2cm_2deg`, `p90_translation_cm` and `p90_rotation_deg`. These fall as soon as a system fails on some queries. A system cannot buy precision on easy queries by giving up on hard ones without losing here.
* *Validity.* Every query must receive exactly one proper rigid pose. Anything else counts as a failed localization, at the worst value in every metric.

**Current values (hidden test).**

| system | med t cm | med r ° | R@1cm1° | R@2cm2° | R@5cm5° | p90 t cm | p90 r ° |
|---|---|---|---|---|---|---|---|
| reference system | 0.582 | 0.234 | 85 | 100 | 100 | 1.146 | 0.435 |
| sparse baseline | 7.485 | 3.291 | 0 | 2 | 20 | 25.0 | 9.44 |

The reference system already localizes every hidden query within 2 cm / 2°. The room left is in precision: median and tail error, and the 1 cm / 1° recall.
