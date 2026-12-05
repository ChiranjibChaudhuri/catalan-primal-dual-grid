# Positive two-point finite volumes on the checked native dual

The native exporter constructs coefficients from actual selected spherical dual
polygons. For adjacent sites i,j let m_i > 0 be cell area in steradians,
d_ij > 0 their center distance in radians, l_ij > 0 their shared dual-edge arc
length, and c_ij = l_ij/d_ij. Each undirected pair is evaluated once in canonical
rank order. Reciprocal rows therefore share bit-identical coefficients. Local
dual validity, unambiguous adjacent shared vertices, positive lengths and
resolution margins are checked; unresolved or invalid geometry is rejected.
This is not a global or all-level Delaunay certificate.

The exported stencil contains complete one-ring inputs for each selected output.
Active edge column k corresponds to `topology.indices[i][k+1]`; pentagon padding
is zero. `FiniteVolumeTopology` checks table/coverage/reciprocity/unit/CFL
consistency and supports bounded pickle-free caches. It cannot authenticate a
producer or reconstruct a geometry proof from a table alone.

## Algebraic identities and proofs

Consider a complete closed reciprocal domain. Give each undirected edge e=(i,j)
an arbitrary orientation and define (Bu)_e = u_j-u_i. Let
M=diag(m_i) and W=diag(c_e). The implemented operator is

    (Lu)_i = (1/m_i) sum_{j~i} c_ij (u_j-u_i),
    L = -M^-1 B^T W B.

These identities follow in exact arithmetic from symmetric positive c and
complete reciprocal support; they do not require uniform areas.

1. **Constants.** B1=0, hence L1=0.
2. **Mass.** 1^T MLu=-(B1)^T WBu=0. Summing the edge contributions cancels each
   reciprocal pair exactly in real arithmetic.
3. **Weighted adjoint.** For arbitrary u,v,
   u^T MLv=-(Bu)^T WBv=v^T MLu. Thus L is self-adjoint in the M inner product.
4. **Energy.** u^T MLu=-sum_e c_e(u_j-u_i)^2 <= 0. For du/dt=Lu,
   d(0.5*u^T Mu)/dt=u^T MLu, so mass-weighted quadratic energy cannot increase.
   On a connected domain the nullspace consists precisely of constants.
5. **Sparse backward.** For an ordinary Euclidean upstream gradient g,
   d(loss)/du=L^T g=-B^T WB M^-1 g. The bounded transpose gather accumulates all
   shared inputs; M-self-adjointness does not permit replacing this by Lg.

Define outward edge gradient G_ij=(u_j-u_i)/d_ij and divergence
(Dq)_i=sum_j l_ij q_ij/m_i. Then DG=L when q=G. For arbitrary flux q, total
mass cancellation requires q_ji=-q_ij. With that convention and one orientation
per edge, u^T MDq=-sum_e l_e(u_j-u_i)q_e: gradient and divergence are negative
adjoints under the edge weight l_e*d_e. The public flux array has six directed
columns per output, including an inactive pentagon column.

## Explicit step and maximum principle

Let s_i=sum_j c_ij and choose 0 <= dt <= min_i m_i/s_i. The Euler step is

    u_i' = (1-dt*s_i/m_i)u_i + sum_j (dt*c_ij/m_i)u_j.

All coefficients are nonnegative and sum to one. Each output lies between the
minimum and maximum of its center and neighbors. On a complete reciprocal
domain M is invariant for this stochastic map. Applying Jensen's inequality
rowwise and summing against M proves mass-weighted L2 contraction as well as
mass conservation. Floating execution satisfies numerical tolerances; a modest
safety factor below the reported CFL bound avoids last-bit coefficient rounding
at its endpoint. `diffuse` rejects negative, nonfinite, over-bound or
execution-precision-unrepresentable dt. If casting a valid endpoint would cross
the declared CFL bound, the execution scalar is rounded toward zero by one ULP.

## Physical units, masks and patches

For radius R, areas become R²m and distances/lengths become Rd/Rl. Conductances
stay dimensionless. Gradient and divergence acquire factors 1/R, the Laplacian
1/R², and the physical CFL bound is R² times the unit-sphere bound. Diffusivity
kappa may be represented by an effective step dt*kappa; the caller must keep
that effective step within the bound. This is diffusion on the configured
authalic sphere, not a full ellipsoidal differential operator.

Visibility is boolean [batch,input] or [batch,input,channel]. Every active edge
is gated by the AND of its two endpoint observations. Both operands are selected
before arithmetic, excluding hidden NaN/Inf and giving zero hidden gradients.
The same gate on reciprocal edges preserves the above identities on the visible
subdomain; the ungated CFL bound remains sufficient after removing edges.
Hidden centers produce zero in the masked diffusion output. There is no
available-area renormalization or claim of conserving an unknown hidden field.

On a cropped output patch, each row equals its corresponding full-grid row
when supplied the complete halo. Summing only patch outputs excludes boundary
flux cancellation; it does not conserve the whole-domain integral. The local
CFL bound certifies those selected row updates, not an unexported global system.
General divergence inputs must enforce reciprocal flux consistency themselves.

## APIs and evidence

```python
from catalan_dggs_gpu import FiniteVolumeTopology, FiniteVolumeOperator

metric = FiniteVolumeTopology.from_native(
    "target/release/mbd.exe", 3,
    grid_args=("--snapshot", "configuration.json"), zones=output_ids)
operator = FiniteVolumeOperator(metric, channels=4, dtype="float64", device="CUDA")
laplacian = operator(x, visibility)  # x: [batch, required inputs, channels]
updated = operator.diffuse(x, 0.9*operator.max_stable_step, visibility)
replay = operator.compiled(dt=0.9*operator.max_stable_step)
```

Fixed-signature replay permits changing values/masks but fixes shapes, dtype,
device, metric, units and (for diffusion) dt. Coefficients are derived from raw
binary64 geometry before one cast to FP32 or FP64. The implementation rejects
precisions/units in which coefficients become nonpositive or nonfinite.

Native tests check positivity, reciprocal identity, constants, weighted
adjointness, mass/energy, analytic icosahedral coefficients, patches, resource
limits and fine-level bounded halos across all four apertures. GPU tests use
independent NumPy matrix/flux references, input and flux gradients, masks,
pentagons, physical scaling, CFL guards, caches and JIT replay.

The [source-hashed harmonic experiment](../experiments/finite-volume-v0.8/README.md)
samples x,y,z, whose unit-sphere Laplacian is -2 times the coordinate. Aperture-4
levels 0–3 (12,42,162,642 cells) reduce area-weighted relative error from 0.13019
to 0.00458 for interpolating geometry and 0.00409 for intrinsic geometry.
Observed orders are about 1.52–1.76. These are finite measurements, not a
second-order theorem, uniform convergence proof or novelty claim. Positive
graph energy identities alone do not prove continuum consistency on arbitrary
meshes. A four-output native halo export also succeeds at A3 L16, A4 L13,
A7 L9 and A13 L7 under bounded work; this is not whole-globe enumeration.
