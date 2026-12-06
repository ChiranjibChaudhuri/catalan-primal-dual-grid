# Local deep-learning implementation inventory

Inspected 2026-10-30 in the sibling repositories; implementation status updated
2026-11-02 against the current Catalan code. This is a code inventory,
not an external novelty or literature review. Sibling repositories remain
untouched. Adaptations below are independently implemented mathematical ideas,
without a source/runtime dependency or copied implementation.

Paths such as `terracube-geode/...` name files in sibling projects that are not part of
this repository and are given only as provenance of the idea.

| Local implementation | Idea | Catalan DGGS disposition |
| --- | --- | --- |
| terracube-geode/examples/torch_dl/geode_torch.py: MeshConv, sparse_basis | Export fixed geometric bases once; apply learned channel mixing on GPU | v0.5 HexConv already implements isotropic and local-slot counterparts using gather/GEMM; this stage extends sparse topology across levels |
| terracube-geode/crates/geode-core/src/spectral.rs: heat_diffuse | Repeated sparse operator application / Chebyshev heat filter | Adapted as learned PolynomialHexConv over native normalized adjacency. This is a graph polynomial, not a port of certified metric heat diffusion |
| terracube-geode/crates/geode-core/src/dl/pooling.rs: pool/unpool_lossless | Coarse band plus recoverable detail for multiscale networks | Adapted as HierarchyResidual with exact algebraic reconstruction and a full fine residual. Four-child orthogonal Haar assumptions do not apply to overlapping hex relationships |
| terracube-geode/examples/torch_dl/geode_torch.py: aggregate_messages; dl/message_passing.rs | Incidence aggregation and edge/node message MLPs | TopologyReduce and CrossLevelConv provide sparse incidence aggregation/channel mixing. Optional nonlinear EdgeMessageMLP blocks are now implemented; see [optional operators](OPTIONAL_GPU_OPERATORS.md) |
| terracube-geode/crates/geode-core/src/dl/stencil.rs: Pdo/CotanFv | Geometry-derived derivative/finite-volume basis weights | [Positive finite-volume operators](FINITE_VOLUME.md) now use native metric coefficients, conditioning checks and explicit sphere/physical units |
| terracube-geode/paper/system/scripts/ml/common.py: GaugeConvC3; dl/gauge.rs | Group-valued features with edge transport | Native tangent transport and optional GaugeVectorConv now implement tangent SO(2) covariance; native directional slots alone remain frame-dependent |
| terracube-geode/crates/geode-core/src/dl/soft_raster.rs | Soft point assignment and differentiable scatter | [Fixed-candidate spherical scatter](OPTIONAL_GPU_OPERATORS.md) is now implemented; discrete candidate selection is not differentiable |
| spectrally-equivariant-dggs/src/sedggs/autodiff.py | Differentiable harmonic/FEM mesh optimization with orientation barriers | Different objective: changes geometry. Not applied to the analytically defined native grid as a feature-layer shortcut |

The implemented operators have distinct contracts and validation scopes; see
their linked guides. Candidate ideas should be checked against this inventory
before being proposed as new capabilities.
