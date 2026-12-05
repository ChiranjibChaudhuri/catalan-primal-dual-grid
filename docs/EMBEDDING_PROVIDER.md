# Native provider handoff

The provider supplies geometry, ordering, complete input support and tinygrad
operators to the embedding repository. JEPA, SIGReg, attention, EMA and training
remain in that repository. There is no DGGAL dependency or automatic
PyTorch/autograd bridge.

## Freeze the grid once

From the repository root, build the native executable and export a configuration:

```powershell
cargo build --release
target/release/mbd.exe configuration-snapshot -o configuration.json
target/release/mbd.exe --snapshot configuration.json capabilities
```

This selects the [single-level Catalan primal/dual default](PRIMAL_DUAL_DEFAULT.md),
aperture 4, with 32 level-zero cells and no base refinement offset. To use a
historical geometry, export its explicit recipe instead; saved snapshots keep
their named policy regardless of command defaults.

Use the same snapshot for every worker, cache and checkpoint. It stores exact
binary64 coarse vertices and ordered faces, surface, family and geometry policy.
Loading validates the mesh and recomputes the existing configuration fingerprint.
The three historical compatibility fingerprints remain unchanged. Procedural
recipes alone are runtime-local: native/WASM experiments found one-ULP coordinate
differences. The three recorded historical snapshots replay identically in both
runtimes; the new default has separate native/host codec tests. This is not a claim of
Linux execution or bit-identical floating-point intersections on every platform.
See [stable IDs](STABLE_IDS.md).

`--snapshot` rejects conflicting recipe/surface overrides. Resource limits may
still be tightened. Aperture families 3, 4, 7, 13 and supported grouped families
are configuration choices; use separate snapshots and caches for each.

## Export a complete multiresolution patch

Install the pinned GPU package in a suitable environment (`pip install -e gpu`).
Host loaders require NumPy but do not import tinygrad or initialize a GPU.

```python
from catalan_dggs_gpu import ProviderPatch

patch = ProviderPatch.from_native(
    "target/release/mbd.exe", "configuration.json", fine_level=3,
    zones=fine_output_ids,  # typed native text IDs, not compact local indices
    grid_args=("--max-sites", "100000", "--max-visits", "1000000"),
)
patch.save("patch.json")
patch = ProviderPatch.load("patch.json")
```

Let O be the requested fine output cells, C every geometric coarse parent of O,
F every fine cell intersecting C, and N the complete fine neighbor input domain
of O. The assembled fine feature domain is D = F union N. All domains use sorted
global ranks. Public fields are:

| Field | Meaning |
|---|---|
| `fine_output_ids` | O, in output row order |
| `coarse_ids` | C, matching children outputs and parents inputs |
| `fine_input_ids` | D, the required fine feature row order |
| `fine_halo_ids` | D minus O; fetch these values before evaluating the patch |
| `children` | Complete fine-to-coarse geometric rows over C |
| `parents` | Complete coarse-to-fine geometric rows over O |
| `neighbors` | Self and cyclic one-ring rows over O |
| `select_children`, `select_neighbors`, `select_outputs` | Sparse selections from D |

`FeatureGather(selection, channels, dtype=..., device=...)` aligns features with
these compact domains and accumulates the reverse gradient without a dense
one-hot matrix. It supports FP16/FP32/FP64; FP64 gathering preserves the original
binary64 values. Each selection has one input per output. Static boolean masks
can use the selection's CSR indices as a device integer index tensor.

The cache is bounded JSON with a canonical-document digest. Loading checks the
snapshot fingerprint, ID families/levels/ranges, support, ordering and domain
closure. Same-ID coarse/fine masses and reciprocal overlap entries must agree
exactly between hierarchy directions. Grouped apertures and requested levels
must fit the native core-level and u64 face domains. It checks interchange
consistency; a digest is not producer
authentication or an independent proof of intersection geometry. Native export
is the geometry producer. Per-table caps are `max_input_cells`,
`max_output_cells`, neighbor `max_samples`, CSR `max_edges` and
`max_padded_samples`; `max_vertices`/`max_faces` cap the snapshot. The combined D
also obeys the input cap. Use bounded patches at fine levels rather than whole
globe enumeration.

## Ordering and masks

Geometric rows retain **all numerically resolved positive-area intersections**
and their steradian areas. They are not truncated to a three-parent/seven-child
template. Child execution uses central-first, counterclockwise side order with
a stable minimum-rank origin. Physical roles remain exported separately. Parent
execution in `ProviderPatch` uses ascending global rank; raw cyclic parent
metadata is also retained. Neighbor order is native cyclic order, with pentagon
padding explicitly inactive. These slots are not compass bearings.

`OrderedParentConv(..., max_slots=capacity)` gives shared learned weights the
same shape across patches. Choose one capacity for the model/checkpoint; a patch
requiring more slots raises an error. The backward-compatible default infers the
observed patch width and is unsuitable for sharing parameters across patches
with different widths. There is no universal three-parent bound advertised.

`OrderedChildConv`, `OrderedParentConv`, `DihedralNeighborConv` and the separate,
parameter-free `ParentPrefixMixture` retain the pinned consumer mathematics,
including shared weights and per-slot GELU before pooling where specified.
Visibility and optional slot masks are discrete, fixed for differentiation.
Hidden NaN/Inf values are selected out before arithmetic; their input gradients
are zero. Learned biases can remain in an all-hidden ordered row, as in the
reference model. The consumer must define any subsequent coarse observation
mask explicitly.

Support metadata describes **geometric/topological completeness**, independently
of observation visibility. `rowComplete` certifies resolved required support;
`requiredInputIds` lists its full feature domain. `haloIds` means required inputs
outside the output ID set; a cross-level stencil therefore lists all its inputs.
`inputComplete` and coverage fractions account for cropped columns: complete
output rows do not imply a complete input partition. Legacy caches without
support can still load in low-level APIs, but `ProviderPatch` requires complete
support and stable parent ordering.

For physical covariates use `FeatureGather(dtype="float64")` followed by
`GeometricReduce(dtype="float64")`. `normalization="available"` renormalizes
visible intersection areas and can return available support fractions;
`normalization="output_area"` uses fixed physical output area. Only the latter
on complete, fully observed partitions has the original integral identity.
Neural ordered operators retain FP32 arithmetic after optional FP16 storage.

Run the small reusable composition example:

```powershell
python gpu/examples/provider_patch.py --exe target/release/mbd.exe --snapshot configuration.json --level 1 --device CUDA
```

Whole-grid/patch composition tests compare outputs, feature gradients and every
learned gradient, including hidden NaNs and all-hidden cases. They validate the
provider/kernel handoff, not adoption by the external training repository.

## Geometry-derived differential operators

`finite-volume-stencil L --zones IDs.json` exports positive areas, center
distances, shared dual-edge lengths, reciprocal conductances and a local CFL
bound with the same complete one-ring support. `FiniteVolumeTopology` loads or
caches that document. `FiniteVolumeOperator` supplies edge gradients, divergence,
Laplacian and explicit diffusion in unit-sphere or physical units, with FP32 or
FP64 execution, pairwise visibility gates, sparse adjoints and fixed-signature
JIT replay. See [identities and limits](FINITE_VOLUME.md) and the
[source-hashed measurements](../experiments/finite-volume-v0.8/README.md).

The [IVEA3H benchmark](../experiments/ivea3h-performance-v0.8/SUMMARY.md) separates
intrinsic and historical interpolating geometry, direct bindings and public
wrappers, warm queries and construction. It is a throughput comparison between
different grid geometries, not a claim that their cells are identical.
