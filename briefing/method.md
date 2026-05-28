# Paper's Method

## Key Contribution

STDLoc is a sparse-to-dense camera relocalization pipeline built on Feature Gaussian Splatting. It uses feature-bearing Gaussian primitives as the scene representation, obtains a prior-free initial pose from sparse 2D-3D matches, and refines that pose with dense feature-field alignment.

## Approach

The scene is represented by Gaussian primitives with geometry, color, opacity, and a learned local-feature vector. Training jointly optimizes RGB reconstruction and feature-map reconstruction. A matching-oriented sampling step scores Gaussians by cosine agreement with projected image features, then selects high-score neighbors around spatial anchors to form scene landmarks. A shallow scene-specific detector is trained self-supervised from landmark projections. At inference, detected query features are matched to landmark features and PnP-RANSAC estimates an initial pose. The dense stage renders a feature map and depth map from the Feature Gaussian scene at the initial pose, performs coarse-to-fine dense feature matching, lifts rendered pixels to 3D with depth, and solves PnP again for refinement.

## Main Claims

The primary claim is that this sparse-to-dense pipeline gives accurate prior-free relocalization and improves both pose accuracy and recall over prior structure-based, scene-coordinate regression, and radiance-field localization methods. Secondary claims are that matching-oriented sampling improves sparse matching quality, the scene-specific detector selects more useful keypoints than a generic detector, and direct feature-field refinement is more accurate than RGB-rendering-based refinement.
