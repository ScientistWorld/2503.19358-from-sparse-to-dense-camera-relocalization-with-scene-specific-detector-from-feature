# Problem Definition

## Research Question

Estimate the 6-DoF camera pose of a query image in a pre-mapped scene without using an external pose prior. The system must work from image evidence and a scene map, producing an accurate camera rotation and translation for each query.

## Why It Matters

Reliable camera relocalization is needed for AR/VR, robotics, and autonomous navigation when a device revisits a known environment.

## Success Criteria

A successful solution returns poses with low median translation and rotation error and high recall under fixed pose-error thresholds. It should remain robust when sparse local texture is limited and should not depend on image retrieval as an oracle for the initial pose.
