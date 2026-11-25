# Paper's Method

## Key Contribution

STDLoc is a sparse-to-dense camera relocalization pipeline built on Feature Gaussian Splatting. It uses feature-bearing Gaussian primitives as the scene representation, obtains a prior-free initial pose from sparse 2D-3D matches, and refines that pose by dense alignment of the query feature map to the rendered feature field.

## Approach (paper)

1. **Feature Gaussian (Sec 3.1).** Gaussians initialised from SfM points carry colour and a local-feature vector. They are trained by rendering with L = (0.8 L1 + 0.2 D-SSIM)(RGB) + L1(feature). Features are L2-normalised before and after alpha blending (Eq. 10).
2. **Matching-oriented sampling (Sec 3.2).** Each Gaussian gets a score: its mean cosine similarity with the training-view feature at its projection, over the views where it is visible (Eq. 4). Random anchors are drawn; for each, the best-scoring Gaussian among its k = 32 nearest neighbours becomes a landmark.
3. **Scene-specific detector (Sec 3.3).** A 4-layer SiLU CNN on the feature map, trained with BCE against heatmaps of the projected landmarks. NMS (radius 4) at inference.
4. **Sparse stage (Sec 3.4).** Each detected keypoint's descriptor is matched to its nearest landmark, then PnP + RANSAC gives the initial pose.
5. **Dense stage (Sec 3.4).** At the current pose, render the feature and depth maps. Match coarsely at 1/8 resolution (dual-softmax + mutual nearest neighbours), then finely on 8x8 patches (dual-softmax + MNN). Lift the rendered pixels to 3D with the rendered depth and solve PnP + RANSAC. 4 iterations on 7-Scenes.

## The reproduced pipeline (`method/stdloc_synthetic.py`)

The code implements steps 1-5 at the scale of the synthetic scene:
* Feature Gaussian: 100 full-batch Adam steps with cosine decay, initialised from projected averages.
* Sampling: 384 random anchors, k = 32.
* Detector: 1,500 steps with cosine decay.
* Sparse stage: 256 keypoints, plain nearest-landmark matching, OpenCV EPnP-RANSAC + LM.
* Dense stage: 16x12 coarse cells, 8x8 fine patches, tau = 0.1, 4 iterations.

Departures from the paper, all documented:
* **Geometry is frozen.** Centres stay at the SfM points; isotropic splats keep a fixed pixel radius and opacity. Only colour and feature attributes are optimised.
* **Detector targets** are dilated 5x5 with positive weight 6.
* **Fine query patch** carries a 2-pixel border.
* **Pose solver** is OpenCV EPnP-RANSAC + LM instead of PoseLib.
* **Features** come from the synthetic scene's own descriptor maps, not SuperPoint.

## Main Claims

* **Primary claim.** The sparse-to-dense pipeline gives accurate prior-free relocalization and improves both pose accuracy and recall over prior structure-based, scene-coordinate-regression and radiance-field localization methods.
* **Secondary claims.**
  * Matching-oriented sampling improves sparse matching quality.
  * The scene-specific detector selects more useful keypoints than a generic detector.
  * Direct feature-field refinement is more accurate than the sparse stage alone, and more accurate than RGB-rendering-based refinement.
