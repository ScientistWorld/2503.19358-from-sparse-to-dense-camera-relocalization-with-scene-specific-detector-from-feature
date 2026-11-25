# Synthetic relocalization benchmark data

Built once by the maintainers' scene builder (it holds the world and query seeds, so it does
not ship with the public data). Load these files with the helpers in `data/synthetic_scene.py`.
Descriptor maps are stored as int8 (value / 127 gives the float descriptor).

| file | content |
|---|---|
| `mapping.npz` | `K` (3x3), `size` (96, 128), `points` (Nx3 SfM-style cloud: incomplete, noisy, with floaters), `names`, `R` (20x3x3), `t` (20x3) world-to-camera poses, `image` (20xHxWx3 uint8), `feature` (20xHxWx32 int8) |
| `queries_dev.npz` | `ids` (50), `K`, `size`, `image`, `feature`: development queries, no poses |
| `dev_labels.json` | `{"unit_cm": 39.0, "poses": {id: {"R": 3x3, "t": 3}}}` for the development queries |
| `queries_test.npz` | `ids` (100), `K`, `size`, `image`, `feature`: hidden-test queries; their poses are not in the workspace |

Pixels that see nothing have an all-zero descriptor. Query ids are random hex strings and carry no ordering information.
