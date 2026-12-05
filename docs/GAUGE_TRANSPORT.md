# Tangent transport and spin-one convolution

`mbd transport-stencil L [--zones FILE]` exports complete native one-ring
support, unit input centers, positively oriented tangent frames and a 2x2
rotation for each active neighbor slot. Fine queries require bounded selected
outputs. The factory uses the same integer topology and exact grid snapshot
identity as ordinary stencils. Its separate frame identity includes a version
separator, the configuration, level, ranks and binary64 center/frame bits.
Vectors are tangent to the configured sphere, the WGS84 authalic sphere by default.

```powershell
cargo build --release --bin mbd
mbd transport-stencil 1 -o transport.json
mbd --snapshot configuration.json transport-stencil 12 --zones core-ids.json -o patch.json
```

The JSON schema is `catalan-tangent-transport-v1`. `stencil` contains the
ordinary `catalan-hex-stencil-v1` document with complete support metadata.
`inputCenters` has shape `[Ni,3]`; `inputFrames` has `[Ni,2,3]`, storing
basis vectors as rows. `rotations` has `[No,6,2,2]` in the stencil's native
neighbor order. Each matrix maps neighbor vector coordinates to center
coordinates. Pentagon padding is exactly zero. No padded value is an edge.

For a unit center p, choose the Cartesian axis least aligned with p (ties
X, then Y, then Z), set e1=normalize(axis-(axis dot p)p), and e2=p cross e1.
This avoids a longitude/pole singularity. The canonical frame itself can
change discontinuously at axis-selection boundaries; covariance uses the
connection matrices and does not require one continuous global frame.

Parallel transport from source p to target q along the shorter great-circle
arc is

    v' = v - (v dot q)/(1+p dot q) * (p+q).

The exporter rejects unresolved or nearly antipodal edges. It computes each
undirected pair in ascending rank order once and uses an exact transpose
for the reciprocal slot. Products around triangles have the spherical-area
holonomy; this connection is not flat. Rust factory seals reject changes to
public geometry or topology before export and enforce the originating
configuration and generation resource requirements.

`TransportTopology.from_document/from_json/from_native` validates the nested
support, numeric shapes, caps, unit centers, oriented orthonormal frames,
canonical frame policy, geometric transport formula, SO(2) rotations, exact
reciprocal transposes and zero padding. `save/load` uses pickle-free NPZ with
ZIP expansion and NPY header byte limits before loading geometry. Frame and
geometry mutations are detected by `validate_integrity`. Validation of a JSON
document cannot establish that arbitrary supplied centers are the actual
native grid; use a trusted producer and retain the exact configuration snapshot.

With column basis matrices E, `regauge(theta)` uses E'=E R(theta). Coordinates
transform as f'=R(-theta)f, and each source-to-target connection transforms as
T'=R(-theta_target) T R(theta_source). Regauging preserves the grid identity
and changes the frame identity when the frame bits change. It transforms each undirected pair once so
reciprocal matrices remain exact transposes.

```python
from tinygrad import Tensor
from catalan_dggs_gpu import TransportTopology, GaugeVectorConv

topology = TransportTopology.from_json("transport.json")
layer = GaugeVectorConv(topology, 4, 8, device="CUDA", gate_eps=0.01)
# x: float32 [batch, Ni, 4, 2]
# observed: bool [batch, Ni] or [batch, Ni, 4]
y = layer(x, observed)  # [batch, No, 8, 2]
parameters = layer.parameters()  # shared real/imaginary [2, Cin, Cout]
runner = layer.compiled()        # fixed vector/mask signatures
```

The layer combines self vectors and the mean of available transported
neighbors using shared channel matrices of the form A I+B J, where
J(x,y)=(-y,x). Both components share visibility. Hidden NaNs are selected
out before transport, mixing or norms; missing neighbors are excluded from
the mean denominator. An empty neighbor set contributes zero. A hidden
center can still receive visible neighbors. No vector bias is introduced.

The optional smooth scalar gate is y/(1+sqrt(||y||^2+eps)), separately per
output vector, with eps restricted to positive normal finite FP32 values. It commutes with every local
SO(2) frame rotation. The inherited bounded reverse-incidence gather VJP
accumulates every input use without constructing a dense global adjacency.
`gradient` covers features and both channel matrices. The inference runner
accepts changing vector/mask contents with fixed signatures and rejects
replacing parameter tensor objects.

The claim is **local SO(2) tangent-frame covariance for spin-one vectors**.
It is not an SO(3) CNN theorem or a claim about an entire learning model.
Numerical tests include actual default levels 0/1, pentagons and hexagons,
poles, geometric reciprocity, nonzero triangle holonomy, independent NumPy
forward equations, finite differences, feature/parameter gradient covariance,
hidden-NaN masks and fixed-shape JIT replay. See the retained evidence in
`experiments/gauge-transport-v1` for executed checks and device limitations.
