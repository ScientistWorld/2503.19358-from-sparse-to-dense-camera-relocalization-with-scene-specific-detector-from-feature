# Problem Definition

## Research Question

Estimate the 6-DoF camera pose of a query view in a pre-mapped scene without any pose prior (no image retrieval oracle, no initial pose). The system builds its scene representation from posed mapping views and a sparse 3D point cloud, then must return, for every query, a camera rotation and translation that are as accurate as possible and that do not fail on hard queries.

## Why It Matters

Reliable relocalization is needed for AR/VR, robotics and autonomous navigation whenever a device revisits a known environment. Accuracy at the centimetre / sub-degree level and a low failure rate are both required in practice.

## The Benchmark Scene

The gym uses one synthetic scene (`data/synthetic_stdloc/`, see its `README.md`):

* **Mapping data** (`mapping.npz`): 20 posed views (RGB image and a dense 32-d local-descriptor map per view, 96x128 px, known intrinsics) and an SfM-style point cloud. Like a real reconstruction, the cloud is incomplete, its points carry position noise, and it contains spurious "floater" points. The scene itself (its primitives and their descriptors) is not given; it can only be inferred from the mapping views.
* **Query views**: an RGB image and a descriptor map per query, no pose. Queries are taken away from the mapping trajectory and are degraded by sensor noise in descriptor space, an appearance change of the descriptors, and occluding objects that are not part of the map.
  * `queries_dev.npz` (50 queries) has public ground-truth poses in `dev_labels.json` for development.
  * `queries_test.npz` (100 queries, drawn from the same distribution) is the hidden test: its poses are not available anywhere in the workspace.

Images are rendered with the isotropic splat rasteriser in `data/synthetic_scene.py`, which any method may use. One scene unit corresponds to 39 cm.

## Success Criteria

Low median translation and rotation error, a high fraction of queries within tight pose thresholds, and no catastrophic failures (low 90th-percentile error), on the hidden queries.
