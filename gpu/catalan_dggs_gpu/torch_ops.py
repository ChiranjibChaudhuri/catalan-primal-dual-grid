"""Native first-class PyTorch CUDA/CPU sparse operators for Catalan DGGS.

Consumes the exact same validated host topology interchange objects (`Stencil`,
`SparseTopology`, `GeometricTopology`, `FiniteVolumeTopology`, `TransportTopology`)
directly in PyTorch without tinygrad context copies, supporting:
  - Autograd (first- and higher-order differentiation)
  - CUDA Graphs and `torch.compile`
  - FP32 / FP64 / BF16 precision
  - Arbitrary spin-k SO(2) gauge-equivariant tangent convolutions (`spin=0, 1, 2, ...`)
  - Area-normalized FiniteVolumeOperator avoiding FP32 dynamic-range cancellation
  - Native GPU V-cycle conservative geometric multigrid solver
"""
from __future__ import annotations

import math
import warnings
import numpy as np
import torch
import torch.nn as nn

from .geometric import GeometricTopology
from .metric import FiniteVolumeTopology
from .multigrid import ConservativeMultigrid, TransferPair
from .stencil import Stencil, _integer
from .transport import TransportTopology


def _to_sparse_csr_quiet(mat: torch.Tensor) -> torch.Tensor:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Sparse CSR tensor support is in beta state",
            category=UserWarning,
        )
        return mat.to_sparse_csr()


def _make_sparse_csr_quiet(
    crow_indices: torch.Tensor,
    col_indices: torch.Tensor,
    values: torch.Tensor,
    size: tuple[int, int],
) -> torch.Tensor:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Sparse CSR tensor support is in beta state",
            category=UserWarning,
        )
        return torch.sparse_csr_tensor(
            crow_indices,
            col_indices,
            values,
            size=size,
            device=values.device,
            dtype=values.dtype,
        )


def _resolve_device(device) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str) and device.upper() == "CUDA":
        if torch.cuda.is_available():
            return torch.device("cuda")
        warnings.warn("device='cuda' requested but CUDA is unavailable; falling back to CPU", RuntimeWarning, stacklevel=3)
        return torch.device("cpu")
    if isinstance(device, str) and device.upper() == "CPU":
        return torch.device("cpu")
    return torch.device(device)


def _resolve_dtype(dtype) -> torch.dtype:
    if dtype is None:
        return torch.float32
    if isinstance(dtype, torch.dtype):
        if not dtype.is_floating_point or dtype not in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            raise ValueError(f"unsupported torch floating dtype: {dtype!r}")
        return dtype
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float64": torch.float64,
        "fp64": torch.float64,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    if isinstance(dtype, str) and dtype.lower() in mapping:
        return mapping[dtype.lower()]
    raise ValueError(f"unsupported torch dtype: {dtype!r}")


class TorchHexConv(nn.Module):
    """Native PyTorch isotropic 2-parameter (center + neighbor mean) hex convolution."""

    def __init__(self, stencil: Stencil, in_channels: int, out_channels: int,
                 *, bias: bool = True, device="cuda", dtype=torch.float32, seed: int = 0):
        super().__init__()
        if not isinstance(stencil, Stencil):
            raise TypeError("validated Stencil required")
        _integer(in_channels, 1, 2**30 - 1, "in_channels")
        _integer(out_channels, 1, 2**30 - 1, "out_channels")
        dev = _resolve_device(device)
        dt = _resolve_dtype(dtype)
        self.stencil = stencil
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.register_buffer("center_index", torch.as_tensor(stencil.indices[:, 0].copy(), dtype=torch.long, device=dev))
        self.register_buffer("neighbor_indices", torch.as_tensor(stencil.indices[:, 1:].copy(), dtype=torch.long, device=dev))
        nbr_mask = np.arange(6)[None, :] < stencil.degrees[:, None]
        inv_deg = 1.0 / stencil.degrees.astype(np.float64)
        self.register_buffer("neighbor_mask", torch.as_tensor(nbr_mask.copy(), dtype=torch.bool, device=dev))
        self.register_buffer("inv_degree", torch.as_tensor(inv_deg, dtype=dt, device=dev).unsqueeze(-1))

        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(2 * in_channels)
        self.weight_self = nn.Parameter(torch.as_tensor((rng.normal(size=(in_channels, out_channels)) * scale), dtype=dt, device=dev))
        self.weight_neighbor = nn.Parameter(torch.as_tensor((rng.normal(size=(in_channels, out_channels)) * scale), dtype=dt, device=dev))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels, dtype=dt, device=dev))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.stencil.input_count or x.shape[2] != self.in_channels:
            raise ValueError("x must have shape [batch, input_cells, in_channels]")
        if x.device != self.inv_degree.device or x.dtype != self.inv_degree.dtype:
            raise ValueError("x device/dtype must match module buffers")
        center = x[:, self.center_index, :]  # [B, no, C]
        nbrs = x[:, self.neighbor_indices, :]  # [B, no, 6, C]
        nbrs = torch.where(self.neighbor_mask[None, :, :, None], nbrs, torch.zeros((), dtype=x.dtype, device=x.device))
        mean_nbr = nbrs.sum(dim=2) * self.inv_degree[None, :, :]
        out = torch.matmul(center, self.weight_self) + torch.matmul(mean_nbr, self.weight_neighbor)
        if self.bias is not None:
            out = out + self.bias
        return out


class TorchGeometricReduce(nn.Module):
    """Native PyTorch area-weighted geometric transfer with safe NaN visibility masking."""

    def __init__(self, topology: GeometricTopology, *, normalization: str = "available",
                 device="cuda", dtype=torch.float32):
        super().__init__()
        if not isinstance(topology, GeometricTopology):
            raise TypeError("validated GeometricTopology required")
        if normalization not in ("available", "output_area"):
            raise ValueError("invalid area normalization")
        dev = _resolve_device(device)
        dt = _resolve_dtype(dtype)
        self.topology = topology
        self.normalization = normalization
        weights = np.zeros(topology.indices.shape, dtype=np.float64)
        for i, (a, b) in enumerate(zip(topology.offsets, topology.offsets[1:])):
            weights[i, : b - a] = topology.overlap_areas[a:b] / topology.output_areas[i]
        self.register_buffer("indices", torch.as_tensor(topology.indices.copy(), dtype=torch.long, device=dev))
        self.register_buffer("mask", torch.as_tensor(topology.mask.copy(), dtype=torch.bool, device=dev))
        self.register_buffer("weights", torch.as_tensor(weights, dtype=dt, device=dev))

    def with_support(self, x: torch.Tensor, visibility: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or x.shape[1] != self.topology.input_count:
            raise ValueError("x must have shape [batch, input_cells, channels]")
        if x.device != self.weights.device or x.dtype != self.weights.dtype:
            raise ValueError("x device/dtype must match module buffers")
        batch = x.shape[0]
        zero = torch.zeros((), dtype=x.dtype, device=x.device)
        if visibility is not None:
            if (
                visibility.dtype != torch.bool
                or visibility.device != x.device
                or visibility.shape not in (x.shape[:2], x.shape)
            ):
                raise ValueError("visibility must be bool [batch, input_cells] or [batch, input_cells, channels] on x device")
            if visibility.ndim == 2:
                safe_x = torch.where(visibility.unsqueeze(-1), x, zero)
                valid = self.mask.unsqueeze(0) & visibility[:, self.indices]
                w = torch.where(valid, self.weights.unsqueeze(0), zero)
                samples = safe_x[:, self.indices, :]
                num = (samples * w.unsqueeze(-1)).sum(dim=2)
                sup = w.sum(dim=2)
            else:
                safe_x = torch.where(visibility, x, zero)
                valid = self.mask[None, :, :, None] & visibility[:, self.indices, :]
                w = torch.where(valid, self.weights[None, :, :, None], zero)
                samples = safe_x[:, self.indices, :]
                num = (samples * w).sum(dim=2)
                sup = w.sum(dim=2)
        else:
            # Padded slots gather cell 0; select them out so a NaN/Inf there cannot leak through 0 * x.
            samples = torch.where(self.mask[None, :, :, None], x[:, self.indices, :], zero)
            w = self.weights[None, :, :, None]
            num = (samples * w).sum(dim=2)
            sup = self.weights.sum(dim=1).unsqueeze(0).expand(batch, -1)
        if self.normalization == "available":
            denom = torch.where(sup > 0, sup, torch.ones((), dtype=sup.dtype, device=sup.device))
            if denom.ndim == 2:
                denom = denom.unsqueeze(-1)
            return num / denom, sup
        return num, sup

    def forward(self, x: torch.Tensor, visibility: torch.Tensor | None = None) -> torch.Tensor:
        return self.with_support(x, visibility)[0]


class TorchFiniteVolumeOperator(nn.Module):
    """Native PyTorch two-point finite-volume operators with mean-area normalization."""

    def __init__(self, metric: FiniteVolumeTopology, *, units: str = "unit-sphere",
                 device="cuda", dtype=torch.float32):
        super().__init__()
        if not isinstance(metric, FiniteVolumeTopology):
            raise TypeError("validated FiniteVolumeTopology required")
        if units not in ("unit-sphere", "physical"):
            raise ValueError("invalid finite-volume units")
        metric.topology.require_complete_support()
        dev = _resolve_device(device)
        dt = _resolve_dtype(dtype)
        self.metric = metric
        self.units = units
        self.max_stable_step = metric.max_stable_step(units)
        radius = metric.radius_meters if units == "physical" else 1.0
        active = metric.active
        areas = np.broadcast_to(metric.output_areas[:, None], active.shape)
        mean_area = float(np.mean(metric.output_areas))
        self._mean_area_r2 = mean_area * radius * radius
        laplacian_scale_f64 = 1.0 / self._mean_area_r2

        grad = np.zeros(active.shape, dtype=np.float64)
        div = np.zeros_like(grad)
        lap_norm = np.zeros_like(grad)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            grad[active] = 1.0 / metric.edge_distances[active] / radius
            div[active] = metric.dual_lengths[active] / areas[active] / radius
            lap_norm[active] = metric.conductances[active] * (mean_area / areas[active])

        edge_mask_cpu = torch.as_tensor(active.copy(), dtype=torch.bool)
        grad_cpu = torch.as_tensor(grad, dtype=dt)
        div_cpu = torch.as_tensor(div, dtype=dt)
        lap_norm_cpu = torch.as_tensor(lap_norm, dtype=dt)
        areas_cpu = torch.as_tensor(metric.output_areas.copy(), dtype=dt)
        scale_t = torch.tensor(laplacian_scale_f64, dtype=dt)

        for coeff in (grad_cpu, div_cpu, lap_norm_cpu):
            if not bool(torch.isfinite(coeff).all().item()) or not bool((coeff[edge_mask_cpu] > 0).all().item()):
                raise ValueError("requested precision/units cannot resolve finite-volume coefficients")
        if not bool(torch.isfinite(areas_cpu).all().item()) or not bool((areas_cpu > 0).all().item()):
            raise ValueError("requested precision/units cannot resolve finite-volume output areas")
        if not bool(torch.isfinite(scale_t).item()) or float(scale_t.item()) <= 0.0:
            raise ValueError("requested precision/units cannot resolve finite-volume Laplacian scale")
        self._laplacian_scale = float(scale_t.item())

        self.register_buffer("center_index", torch.as_tensor(metric.topology.indices[:, 0].copy(), dtype=torch.long, device=dev))
        self.register_buffer("neighbor_indices", torch.as_tensor(metric.topology.indices[:, 1:].copy(), dtype=torch.long, device=dev))
        self.register_buffer("edge_mask", edge_mask_cpu.to(device=dev))
        self.register_buffer("grad_coeff", grad_cpu.to(device=dev))
        self.register_buffer("div_coeff", div_cpu.to(device=dev))
        self.register_buffer("lap_norm_coeff", lap_norm_cpu.to(device=dev))
        self.register_buffer("output_areas", areas_cpu.to(device=dev))

    def _components(self, x: torch.Tensor, visibility: torch.Tensor | None = None):
        if x.ndim != 3 or x.shape[1] != self.metric.input_count:
            raise ValueError("x must have shape [batch, input_cells, channels]")
        if x.device != self.lap_norm_coeff.device or x.dtype != self.lap_norm_coeff.dtype:
            raise ValueError("x device/dtype must match module buffers")
        zero = torch.zeros((), dtype=x.dtype, device=x.device)
        if visibility is not None:
            if (
                visibility.dtype != torch.bool
                or visibility.device != x.device
                or visibility.shape not in (x.shape[:2], x.shape)
            ):
                raise ValueError("visibility must be bool [batch, input_cells] or [batch, input_cells, channels] on x device")
            vis = visibility.unsqueeze(-1) if visibility.ndim == 2 else visibility
            safe_x = torch.where(vis, x, zero)
            c_vis = vis[:, self.center_index, :]
            n_vis = vis[:, self.neighbor_indices, :]
            valid = self.edge_mask[None, :, :, None] & c_vis.unsqueeze(2) & n_vis
            center = safe_x[:, self.center_index, :]
            nbrs = safe_x[:, self.neighbor_indices, :]
            diff = torch.where(valid, nbrs - center.unsqueeze(2), zero)
            return diff, center
        center = x[:, self.center_index, :]
        nbrs = x[:, self.neighbor_indices, :]
        diff = torch.where(self.edge_mask[None, :, :, None], nbrs - center.unsqueeze(2), zero)
        return diff, center

    def edge_gradient(self, x: torch.Tensor, visibility: torch.Tensor | None = None) -> torch.Tensor:
        diff, _ = self._components(x, visibility)
        return diff * self.grad_coeff[None, :, :, None]

    def divergence(self, flux: torch.Tensor) -> torch.Tensor:
        if flux.ndim != 4 or flux.shape[1] != self.metric.output_count or flux.shape[2] != 6:
            raise ValueError("flux must have shape [batch, output_cells, 6, channels]")
        if flux.device != self.div_coeff.device or flux.dtype != self.div_coeff.dtype:
            raise ValueError("flux device/dtype must match module buffers")
        zero = torch.zeros((), dtype=flux.dtype, device=flux.device)
        safe = torch.where(self.edge_mask[None, :, :, None], flux, zero)
        return (safe * self.div_coeff[None, :, :, None]).sum(dim=2)

    def laplacian(self, x: torch.Tensor, visibility: torch.Tensor | None = None) -> torch.Tensor:
        diff, _ = self._components(x, visibility)
        norm_sum = (diff * self.lap_norm_coeff[None, :, :, None]).sum(dim=2)
        return norm_sum * self._laplacian_scale

    def diffuse(self, x: torch.Tensor, dt: float, visibility: torch.Tensor | None = None) -> torch.Tensor:
        if type(dt) not in (int, float) or not math.isfinite(dt) or dt < 0.0 or dt > self.max_stable_step:
            raise ValueError("dt must lie in [0, max_stable_step]")
        diff, center = self._components(x, visibility)
        dt_f64 = float(dt)
        if dt_f64 == 0.0:
            alpha = 0.0
        else:
            exec_dt = self.lap_norm_coeff.dtype
            alpha_f64 = dt_f64 / self._mean_area_r2
            alpha_t = torch.tensor(alpha_f64, dtype=exec_dt)
            if not bool(torch.isfinite(alpha_t).item()):
                raise ValueError("diffusion alpha overflows execution precision")
            zero_t = torch.zeros((), dtype=exec_dt)
            while float(alpha_t.item()) > 0.0 and (
                float(alpha_t.item()) > alpha_f64 or float(alpha_t.item()) * self._mean_area_r2 > dt_f64
            ):
                alpha_t = torch.nextafter(alpha_t, zero_t)
            alpha = float(alpha_t.item())
            if not math.isfinite(alpha) or alpha <= 0.0:
                raise ValueError("diffusion alpha underflows execution precision")
        norm_sum = (diff * self.lap_norm_coeff[None, :, :, None]).sum(dim=2)
        return center + alpha * norm_sum

    def forward(self, x: torch.Tensor, visibility: torch.Tensor | None = None) -> torch.Tensor:
        return self.laplacian(x, visibility)


class TorchGaugeVectorConv(nn.Module):
    """Native PyTorch spin-k SO(2) gauge-equivariant tangent convolution.

    Supports arbitrary integer spin weights `spin >= 0`:
      - `spin=0`: complex scalar pairs (identity transport)
      - `spin=1`: tangent vector fields (wind, velocity, flux)
      - `spin=2`: symmetric traceless 2-tensors (strain, ocean stress, E/B polarization)
    """

    def __init__(self, transport: TransportTopology, in_channels: int, out_channels: int,
                 *, spin: int = 1, gate_eps: float | None = None,
                 device="cuda", dtype=torch.float32, seed: int = 0):
        super().__init__()
        if not isinstance(transport, TransportTopology):
            raise TypeError("validated TransportTopology required")
        transport.validate_integrity()
        _integer(in_channels, 1, 2**30 - 1, "in_channels")
        _integer(out_channels, 1, 2**30 - 1, "out_channels")
        spin = _integer(spin, 0, 16, "spin")
        dev = _resolve_device(device)
        dt = _resolve_dtype(dtype)
        if gate_eps is not None:
            finfo = torch.finfo(dt)
            if (
                type(gate_eps) not in (int, float)
                or not math.isfinite(gate_eps)
                or not float(finfo.tiny) <= float(gate_eps) <= float(finfo.max)
            ):
                raise ValueError(f"gate_eps must be a positive normal finite {dt} number")
            gate_eps = float(torch.tensor(gate_eps, dtype=dt).item())
            if not math.isfinite(gate_eps) or gate_eps < float(finfo.tiny):
                raise ValueError(f"gate_eps must be a positive normal finite {dt} number")
        self.transport = transport
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.spin = spin
        self.gate_eps = gate_eps

        rotors = transport.spin_rotors(spin)  # [no, 6, 2] -> (cos k*theta, sin k*theta)
        nbr_mask = np.arange(6)[None, :] < transport.stencil.degrees[:, None]
        self.register_buffer("center_index", torch.as_tensor(transport.stencil.indices[:, 0].copy(), dtype=torch.long, device=dev))
        self.register_buffer("neighbor_indices", torch.as_tensor(transport.stencil.indices[:, 1:].copy(), dtype=torch.long, device=dev))
        self.register_buffer("neighbor_mask", torch.as_tensor(nbr_mask.copy(), dtype=torch.bool, device=dev))
        self.register_buffer("rotor_cos", torch.as_tensor(rotors[..., 0].copy(), dtype=dt, device=dev))
        self.register_buffer("rotor_sin", torch.as_tensor(rotors[..., 1].copy(), dtype=dt, device=dev))

        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(2 * in_channels)
        self.weight_real = nn.Parameter(torch.as_tensor(rng.normal(size=(2 * in_channels, out_channels)) * scale, dtype=dt, device=dev))
        self.weight_imag = nn.Parameter(torch.as_tensor(rng.normal(size=(2 * in_channels, out_channels)) * scale, dtype=dt, device=dev))

    def forward(self, x: torch.Tensor, visibility: torch.Tensor | None = None) -> torch.Tensor:
        """Apply spin-k equivariant conv to `x` of shape `[batch, input_cells, in_channels, 2]`."""
        self.transport.validate_integrity()
        if x.ndim != 4 or x.shape[1:] != (self.transport.input_count, self.in_channels, 2):
            raise ValueError("x must have shape [batch, input_cells, in_channels, 2]")
        if x.device != self.rotor_cos.device or x.dtype != self.rotor_cos.dtype:
            raise ValueError("x device/dtype must match module buffers")
        batch, ni, ch, _ = x.shape
        zero = torch.zeros((), dtype=x.dtype, device=x.device)
        if visibility is not None:
            if (
                visibility.dtype != torch.bool
                or visibility.device != x.device
                or visibility.shape not in ((batch, ni), (batch, ni, ch))
            ):
                raise ValueError("visibility must be bool [batch, input_cells] or [batch, input_cells, in_channels] on x device")
            vis = visibility.unsqueeze(-1) if visibility.ndim == 2 else visibility
            safe_x = torch.where(vis.unsqueeze(-1), x, zero)
            valid = self.neighbor_mask[None, :, :, None] & vis[:, self.neighbor_indices, :]
        else:
            safe_x = x
            valid = self.neighbor_mask[None, :, :, None].expand(batch, -1, -1, ch)

        center = safe_x[:, self.center_index, :, :]  # [B, no, C, 2]
        nbr = safe_x[:, self.neighbor_indices, :, :]  # [B, no, 6, C, 2]
        nbr = torch.where(valid.unsqueeze(-1), nbr, zero)
        c = self.rotor_cos[None, :, :, None]
        s = self.rotor_sin[None, :, :, None]
        # R(k*theta) * [u, v]^T = [c*u - s*v, s*u + c*v]
        u = c * nbr[..., 0] - s * nbr[..., 1]
        v = s * nbr[..., 0] + c * nbr[..., 1]
        count = valid.sum(dim=2).to(x.dtype).clamp_min(1.0)
        mean_u = u.sum(dim=2) / count
        mean_v = v.sum(dim=2) / count

        feat_r = torch.cat((center[..., 0], mean_u), dim=-1)  # [B, no, 2*C]
        feat_i = torch.cat((center[..., 1], mean_v), dim=-1)  # [B, no, 2*C]
        out_r = torch.matmul(feat_r, self.weight_real) - torch.matmul(feat_i, self.weight_imag)
        out_i = torch.matmul(feat_i, self.weight_real) + torch.matmul(feat_r, self.weight_imag)
        out = torch.stack((out_r, out_i), dim=-1)
        if self.gate_eps is not None:
            min_scale = max(1.0, math.sqrt(self.gate_eps))
            scale = out.abs().amax(dim=-1, keepdim=True).clamp_min(min_scale).detach()
            scaled = out / scale
            eps_scaled = math.sqrt(self.gate_eps) / scale
            denom = (1.0 / scale) + torch.sqrt((scaled * scaled).sum(dim=-1, keepdim=True) + eps_scaled * eps_scaled)
            out = scaled / denom
        return out


class TorchConservativeMultigrid(nn.Module):
    """GPU-accelerated V-cycle conservative geometric multigrid solver in PyTorch."""

    def __init__(self, host_mg: ConservativeMultigrid, *, device="cuda", dtype=torch.float64):
        super().__init__()
        if not isinstance(host_mg, ConservativeMultigrid):
            raise TypeError("ConservativeMultigrid required")
        dev = _resolve_device(device)
        dt = _resolve_dtype(dtype)
        if dt not in (torch.float32, torch.float64):
            raise ValueError("TorchConservativeMultigrid supports float32 or float64 only")
        self.omega = host_mg.omega
        self.pre_smooth = host_mg.pre_smooth
        self.post_smooth = host_mg.post_smooth
        self.num_levels = len(host_mg.levels)

        # Build PyTorch sparse CSR matrices for L_k, R_k, P_k on GPU!
        self._L_mats = []
        for k, lvl in enumerate(host_mg.levels):
            row_ids = np.repeat(np.arange(lvl.n, dtype=np.int64), np.diff(lvl.offsets))
            off_vals = lvl.conductances * lvl.inv_scale[row_ids]
            diag_idx = np.arange(lvl.n, dtype=np.int64)
            all_r = np.concatenate([row_ids, diag_idx])
            all_c = np.concatenate([lvl.indices, diag_idx])
            all_v = np.concatenate([off_vals, lvl.diag_laplacian])
            mat = _to_sparse_csr_quiet(
                torch.sparse_coo_tensor(
                    torch.as_tensor(np.stack([all_r, all_c]), dtype=torch.long, device=dev),
                    torch.as_tensor(all_v, dtype=dt, device=dev),
                    size=(lvl.n, lvl.n),
                    device=dev,
                    dtype=dt,
                ).coalesce()
            )
            self._L_mats.append(mat)
            self.register_buffer(f"_diag_L_{k}", torch.as_tensor(lvl.diag_laplacian.copy(), dtype=dt, device=dev))

        self._R_mats = []
        self._P_mats = []
        for tr in host_mg.transfers:
            r_rows = np.repeat(np.arange(tr.coarse_count, dtype=np.int64), np.diff(tr.r_offsets))
            R_mat = _to_sparse_csr_quiet(
                torch.sparse_coo_tensor(
                    torch.as_tensor(np.stack([r_rows, tr.r_indices]), dtype=torch.long, device=dev),
                    torch.as_tensor(tr.r_values, dtype=dt, device=dev),
                    size=(tr.coarse_count, tr.fine_count),
                    device=dev,
                    dtype=dt,
                ).coalesce()
            )
            p_rows = np.repeat(np.arange(tr.fine_count, dtype=np.int64), np.diff(tr.p_offsets))
            P_mat = _to_sparse_csr_quiet(
                torch.sparse_coo_tensor(
                    torch.as_tensor(np.stack([p_rows, tr.p_indices]), dtype=torch.long, device=dev),
                    torch.as_tensor(tr.p_values, dtype=dt, device=dev),
                    size=(tr.fine_count, tr.coarse_count),
                    device=dev,
                    dtype=dt,
                ).coalesce()
            )
            self._R_mats.append(R_mat)
            self._P_mats.append(P_mat)

        self.register_buffer("coarse_stiffness", torch.as_tensor(host_mg._coarse_stiffness.copy(), dtype=dt, device=dev))
        self.register_buffer("coarse_areas", torch.as_tensor(host_mg._coarse_areas.copy(), dtype=dt, device=dev))
        # Derived geometry, not learned state: keep it out of state_dict so saved states stay loadable.
        self.register_buffer(
            "fine_areas", torch.as_tensor(host_mg.levels[0].areas.copy(), dtype=dt, device=dev), persistent=False
        )

    @property
    def device(self) -> torch.device:
        return self.coarse_areas.device

    @property
    def dtype(self) -> torch.dtype:
        return self.coarse_areas.dtype

    @staticmethod
    def _convert_sparse_csr(mat: torch.Tensor, fn) -> torch.Tensor:
        vals = fn(mat.values())
        if vals.dtype not in (torch.float32, torch.float64):
            raise ValueError("TorchConservativeMultigrid supports float32 or float64 only")
        crow = mat.crow_indices().to(device=vals.device)
        col = mat.col_indices().to(device=vals.device)
        return _make_sparse_csr_quiet(crow, col, vals, tuple(mat.shape))

    def _apply(self, fn, recurse: bool = True):
        probe = fn(self.coarse_areas[:1])
        if probe.dtype not in (torch.float32, torch.float64):
            raise ValueError("TorchConservativeMultigrid supports float32 or float64 only")
        super()._apply(fn, recurse=recurse)
        self._L_mats = [self._convert_sparse_csr(m, fn) for m in self._L_mats]
        self._R_mats = [self._convert_sparse_csr(m, fn) for m in self._R_mats]
        self._P_mats = [self._convert_sparse_csr(m, fn) for m in self._P_mats]
        return self

    def _apply_operator(self, level_idx: int, u: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
        Lu = torch.sparse.mm(self._L_mats[level_idx], u)
        return alpha * u - beta * Lu

    def _smooth(self, level_idx: int, u: torch.Tensor, b: torch.Tensor,
                alpha: float, beta: float, steps: int) -> torch.Tensor:
        diag_L = getattr(self, f"_diag_L_{level_idx}")
        inv_diag = (self.omega / (alpha - beta * diag_L)).unsqueeze(-1)
        for _ in range(steps):
            r = b - self._apply_operator(level_idx, u, alpha, beta)
            u = u + inv_diag * r
        return u

    def _solve_coarsest(self, b: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
        a = self.coarse_areas
        sys_mat = alpha * torch.diag(a) + beta * self.coarse_stiffness
        rhs = a.unsqueeze(-1) * b
        if alpha == 0.0:
            total_a = a.sum()
            scale = torch.diag(sys_mat).mean()
            sys_mat = sys_mat + scale * torch.outer(a, a) / torch.dot(a, a)
            rhs = rhs - a.unsqueeze(-1) * (rhs.sum(dim=0, keepdim=True) / total_a)
        return torch.linalg.solve(sys_mat, rhs)

    @staticmethod
    def _validate_coeffs(alpha: float, beta: float) -> tuple[float, float]:
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or float(alpha) < 0.0:
            raise ValueError("alpha must be a finite nonnegative number")
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or float(beta) < 0.0:
            raise ValueError("beta must be a finite nonnegative number")
        a, b = float(alpha), float(beta)
        if a + b <= 0.0:
            raise ValueError("alpha + beta must be strictly positive")
        return a, b

    def v_cycle(self, u: torch.Tensor, b: torch.Tensor, *, alpha: float = 1.0, beta: float = 1.0,
                level_idx: int = 0) -> torch.Tensor:
        alpha, beta = self._validate_coeffs(alpha, beta)
        if u.device != self.device or u.dtype != self.dtype or b.device != self.device or b.dtype != self.dtype:
            raise ValueError("u and b device/dtype must match module buffers")
        if level_idx == self.num_levels - 1:
            return self._solve_coarsest(b, alpha, beta)
        u = self._smooth(level_idx, u, b, alpha, beta, self.pre_smooth)
        res = b - self._apply_operator(level_idx, u, alpha, beta)
        res_c = torch.sparse.mm(self._R_mats[level_idx], res)
        err_c = self.v_cycle(torch.zeros_like(res_c), res_c, alpha=alpha, beta=beta, level_idx=level_idx + 1)
        u = u + torch.sparse.mm(self._P_mats[level_idx], err_c)
        u = self._smooth(level_idx, u, b, alpha, beta, self.post_smooth)
        return u

    @torch.no_grad()
    def solve(self, b: torch.Tensor, *, alpha: float = 1.0, beta: float = 1.0,
              tol: float = 1e-10, max_cycles: int = 40) -> tuple[torch.Tensor, dict]:
        """Solve `(alpha * I - beta * L) u = b` and return `(u, convergence_info)`.

        With `alpha == 0` (pure Poisson) the operator is singular: `b` must have zero
        area-weighted mean (per channel, up to `1e-8` of its area-weighted RMS, which is
        then projected out), otherwise `ValueError` is raised. The returned `u` then has
        zero area-weighted mean. Same contract as `ConservativeMultigrid.solve`.
        """
        alpha, beta = self._validate_coeffs(alpha, beta)
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(tol) or float(tol) <= 0.0:
            raise ValueError("tol must be a finite positive number")
        tol = float(tol)
        max_cycles = _integer(max_cycles, 1, 2**31 - 1, "max_cycles")
        if not isinstance(b, torch.Tensor):
            raise TypeError("b must be a torch.Tensor")
        if b.dtype == torch.bool or b.is_complex():
            raise ValueError("b must be a real numeric (non-boolean) tensor")
        if b.ndim not in (1, 2) or b.shape[0] != self._L_mats[0].shape[0] or (b.ndim == 2 and b.shape[1] == 0):
            raise ValueError("b must have shape [fine_cells] or [fine_cells, channels]")
        squeeze = b.ndim == 1
        rhs = b.unsqueeze(-1) if squeeze else b
        rhs = rhs.to(device=self.device, dtype=self.dtype)
        if not bool(torch.isfinite(rhs).all().item()):
            raise ValueError("b must contain finite values")
        u = torch.zeros_like(rhs)
        areas = self.fine_areas
        total_area = areas.sum()
        if alpha == 0.0:
            # Pure Poisson: -beta L u = b is solvable only for zero area-weighted mean b (per channel).
            b_mean = (areas @ rhs) / total_area
            b_rms = torch.sqrt((areas @ (rhs * rhs)) / total_area)
            if bool((b_mean.abs() > 1e-8 * b_rms).any().item()):
                raise ValueError(
                    "right-hand side is incompatible with the pure-Poisson operator (alpha=0): its "
                    "area-weighted mean is not zero; project it first with "
                    "b - (areas @ b) / areas.sum() using the fine-level cell areas"
                )
            rhs = rhs - b_mean
        b_norm = float(torch.linalg.norm(rhs).item())
        if b_norm == 0.0:
            return (u[:, 0] if squeeze else u), {"cycles": 0, "relative_residual": 0.0, "history": [0.0]}
        history = []
        for _ in range(max_cycles):
            u = self.v_cycle(u, rhs, alpha=alpha, beta=beta)
            res = rhs - self._apply_operator(0, u, alpha, beta)
            rel = float(torch.linalg.norm(res).item()) / b_norm
            history.append(rel)
            if rel <= tol:
                break
        if alpha == 0.0:
            # Zero-mean gauge for the returned solution.
            u = u - (areas @ u) / total_area
        return (u[:, 0] if squeeze else u), {"cycles": len(history), "relative_residual": history[-1], "history": history}
