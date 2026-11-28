# Real-Time 3D Cloth Simulation

[![Real-Time 3D Cloth Simulation](docs/thumbnail.png)](https://berkyesildurak.com/experiments/cloth-simulation)

Cloth physics on an animated character.

A t-shirt simulated on an animated Mixamo character. It follows the animation, collides with the body and with itself.

**Demo:** [Live demo scenes](https://berkyesildurak.com/experiments/cloth-simulation)

## Technical notes

**Libraries:** three.js 0.169, glTF-Transform, meshoptimizer, sharp, esbuild.

**Techniques**
- XPBD (extended position-based dynamics) on a low-poly proxy mesh, with distance and bending constraints and several substeps per frame.
- The detailed shirt is not simulated. Each vertex is bound to a proxy triangle with barycentric coordinates and a local frame, and rebuilt from the deformed proxy every frame.
- Body collision uses convex hulls skinned to the character's skeleton, so the cloth is tested against a few simple volumes instead of the animated mesh.
- Self-collision through a spatial hash. The collar is pinned to the animation with a soft falloff.
