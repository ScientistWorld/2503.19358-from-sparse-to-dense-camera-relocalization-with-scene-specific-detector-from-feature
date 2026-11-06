# From Sparse to Dense: Camera Relocalization with Scene-Specific Detector from Feature Gaussian Splatting

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2503.19358"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2503.19358-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2503.19358](https://arxiv.org/abs/2503.19358) |
|:---|:---|
| **Domain** | Computer Vision / Camera Relocalization |
| **TL;DR** | STDLoc uses Feature Gaussian Splatting to estimate camera pose without a pose prior, then refines it through dense feature alignment. |

## Summary

The paper addresses 6-DoF camera relocalization in known scenes. It augments Gaussian Splatting with local feature fields, samples matchable landmarks, trains a scene-specific detector from landmark projections, and uses sparse PnP followed by dense feature matching for pose refinement. The reported results improve median pose error and recall on 7-Scenes and Cambridge Landmarks.

## Problem

Estimate the 6-DoF camera pose of a query image in a pre-mapped scene without using an external pose prior. The system must work from image evidence and a scene map, producing an accurate camera rotation and translation for each query.

## The paper's method

STDLoc is a sparse-to-dense camera relocalization pipeline built on Feature Gaussian Splatting. It uses feature-bearing Gaussian primitives as the scene representation, obtains a prior-free initial pose from sparse 2D-3D matches, and refines that pose with dense feature-field alignment.

## Key results of the paper

- 7-Scenes average median error: 0.76 cm / 0.24 degrees, with 99.1% recall at 5 cm / 5 degrees.
- Cambridge Landmarks average median error: 10.1 cm / 0.14 degrees.
- Ablations show matching-oriented sampling and the scene-specific detector both improve sparse-stage recall.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-terra-xhigh` | +104.9 |
| `gpt-5.5-xhigh` | +103.5 |
| `gpt-5.6-sol-xhigh` | +91.5 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2503.19358 --mode innovate --agent claude-code
sw evaluate 2503.19358
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

