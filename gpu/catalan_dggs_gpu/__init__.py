"""GPU scalar-feature convolution on native hex/pentagon topology."""
from .stencil import Stencil
from .topology import SparseTopology
from .geometric import GeometricTopology
from .ordered_topology import OrderedGeometry
from .support import SupportMetadata
from .provider import ProviderPatch, snapshot_identity
from .metric import FiniteVolumeTopology
from .transport import TransportTopology
from .multigrid import (
    TransferPair, SparseFiniteVolumeLevel, GalerkinCoarsener,
    ConservativeMultigrid, ConservativeWavelet, second_order_conservative_remap,
)

__all__ = ["Stencil", "SparseTopology", "HexConv", "HexDepthwiseConv", "autotune",
           "TopologyReduce", "CrossLevelConv", "HexGraphOperator", "PolynomialHexConv", "HierarchyResidual",
           "GeometricTopology", "GeometricReduce", "OrderedGeometry",
           "DihedralNeighborConv", "OrderedChildConv", "OrderedParentConv", "ParentPrefixMixture",
           "SupportMetadata", "ProviderPatch", "snapshot_identity",
           "FeatureGather", "FiniteVolumeTopology", "FiniteVolumeOperator",
           "TransportTopology", "GaugeVectorConv", "EdgeMessageMLP", "FixedCandidateAssignment",
           "TransferPair", "SparseFiniteVolumeLevel", "GalerkinCoarsener",
           "ConservativeMultigrid", "ConservativeWavelet", "second_order_conservative_remap",
           "TorchHexConv", "TorchGeometricReduce", "TorchFiniteVolumeOperator",
           "TorchGaugeVectorConv", "TorchConservativeMultigrid",
           "torch_apply", "runtime_call",
           "AmrFiniteVolumeTopology", "AmrTransferPair", "build_amr_transfer", "build_amr_multigrid",
           "TorchAmrFiniteVolumeOperator",
           "SphericalLaplaceVoronoi", "SphericalExponentialGeoInd", "OverlappingParentGeoInd",
           "MultiApertureHistogramDP", "audit_geo_indistinguishability",
           "CrossApertureOverlap", "compute_cross_aperture_overlap",
           "zcdp_rho_from_eps_delta", "eps_from_zcdp_rho_delta",
           "geodesic_distances", "voronoi_polygons_from_centers", "project_nonneg_simplex",
           "DecComplex", "TorchDecOperator", "TorchTopologicalNeuralOperator",
           "OptimalTransportResult", "BeckmannW1Solver", "BenamouBrenierW2Solver",
           "spherical_wasserstein_barycenter", "otda_analysis",
           "TorchBeckmannW1", "TorchBenamouBrenierW2",
           "SphericalAttentionGeometry", "TokenizedField", "ConservativeAmrTokenizer",
           "TorchS2GaugeRoPEAttention", "TorchAmrViTBlock",
           "ConservationWaveletCodec", "hilbert_order_sphere",
           "CatalanNativeBridge", "CatalanGridInfo", "DuckDBParquetSpacetimeHelper",
           "find_native_ffi_library", "latlon_grid_geometry",
           "REMAP_SCHEMA", "DecodedSpacetimeKeys", "CachedLatLonRemapper",
           "ConservativeRemapOperator"]


def __getattr__(name):
    # Loading/validating a cache is a host operation and needs no GPU runtime.
    if name in ("SphericalAttentionGeometry", "TokenizedField", "ConservativeAmrTokenizer",
                "TorchS2GaugeRoPEAttention", "TorchAmrViTBlock"):
        from . import attention
        return getattr(attention, name)
    if name in ("ConservationWaveletCodec", "hilbert_order_sphere"):
        from . import codec
        return getattr(codec, name)
    if name in ("CatalanNativeBridge", "CatalanGridInfo", "DuckDBParquetSpacetimeHelper",
                "find_native_ffi_library", "latlon_grid_geometry",
                "REMAP_SCHEMA", "DecodedSpacetimeKeys", "CachedLatLonRemapper",
                "ConservativeRemapOperator"):
        from . import interop
        return getattr(interop, name)
    if name in ("DecComplex", "TorchDecOperator", "TorchTopologicalNeuralOperator"):
        from . import dec
        return getattr(dec, name)
    if name in ("OptimalTransportResult", "BeckmannW1Solver", "BenamouBrenierW2Solver",
                "spherical_wasserstein_barycenter", "otda_analysis",
                "TorchBeckmannW1", "TorchBenamouBrenierW2"):
        from . import optimal_transport
        return getattr(optimal_transport, name)
    if name in ("AmrFiniteVolumeTopology", "AmrTransferPair", "build_amr_transfer",
                "build_amr_multigrid", "TorchAmrFiniteVolumeOperator"):
        from . import amr
        return getattr(amr, name)
    if name in ("SphericalLaplaceVoronoi", "SphericalExponentialGeoInd", "OverlappingParentGeoInd",
                "MultiApertureHistogramDP", "audit_geo_indistinguishability",
                "CrossApertureOverlap", "compute_cross_aperture_overlap",
                "zcdp_rho_from_eps_delta", "eps_from_zcdp_rho_delta",
                "geodesic_distances", "voronoi_polygons_from_centers", "project_nonneg_simplex"):
        from . import privacy
        return getattr(privacy, name)
    if name in ("torch_apply", "runtime_call"):
        from . import torch_bridge
        return getattr(torch_bridge, name)
    if name in ("TorchHexConv", "TorchGeometricReduce", "TorchFiniteVolumeOperator",
                "TorchGaugeVectorConv", "TorchConservativeMultigrid"):
        from . import torch_ops
        return getattr(torch_ops, name)
    if name in ("HexConv", "HexDepthwiseConv"):
        from . import conv
        return getattr(conv,name)
    if name == "autotune":
        from .execution import autotune
        return autotune
    if name in ("TopologyReduce", "CrossLevelConv", "HexGraphOperator", "FeatureGather"):
        from . import operators
        return getattr(operators,name)
    if name in ("PolynomialHexConv", "HierarchyResidual"):
        from . import multiscale
        return getattr(multiscale,name)
    if name == "GeometricReduce":
        from .weighted import GeometricReduce
        return GeometricReduce
    if name == "FiniteVolumeOperator":
        from .physics import FiniteVolumeOperator
        return FiniteVolumeOperator
    if name == 'GaugeVectorConv':
        from .gauge import GaugeVectorConv
        return GaugeVectorConv
    if name == 'EdgeMessageMLP':
        from .edge_messages import EdgeMessageMLP
        return EdgeMessageMLP
    if name == 'FixedCandidateAssignment':
        from .soft_assignment import FixedCandidateAssignment
        return FixedCandidateAssignment
    if name in ("DihedralNeighborConv", "OrderedChildConv", "OrderedParentConv", "ParentPrefixMixture"):
        from . import model_ops
        return getattr(model_ops, name)
    raise AttributeError(name)
