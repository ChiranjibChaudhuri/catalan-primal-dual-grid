use super::*;
use serde_json::{Value, json};
impl NativeGrid {
    /// Discover this configuration's native contracts, formats and limitations.
    pub fn capabilities(&self) -> Value {
        let reference: Value =
            serde_json::from_str(include_str!("../../docs/dggal-method-map.json"))
                .expect("validated embedded method map");
        json!({"implementation":"catalan-dggs","version":env!("CARGO_PKG_VERSION"),
            "configuration":self.configuration_id(),"dggrs":self.dggrs_uri(),
            "configurationSnapshot":{"available":true,"profile":"catalan-dggs/native-configuration","version":1,
                "encoding":"ordered binary64 mesh bits and faces","identity":"existing fingerprint recomputed on replay",
                "proceduralRecipeBitPortable":false},
            "family":format!("{:?}",self.family()),"hexGeometry":self.hex_geometry().map(|g|format!("{g:?}")),
            "refinementRatio":self.refinement_ratio(),"maxLevel":self.max_level(),
            "primalDualGeometry":{"directSliceDice":self.hex_geometry()==Some(HexGeometry::SliceDice),
                "smoothCatalan":self.hex_geometry()==Some(HexGeometry::SmoothCatalan),
                "supportedHexGeometries":["slice-dice","smooth-catalan","interpolating","intrinsic"],
                "sliceDicePolicy":"slice-dice-primal-v1","levelMeaning":"logical triangular refinement level from the configured base",
                "elementaryPrimalStepsPerLevel":self.stride,
                "originalCatalanLevelZeroCells":32,"originalCatalanLevelZeroPentagons":12,
                "dualConstruction":"spherical circumcenters with strict local Delaunay checks",
                "attribution":"direct slice-and-dice primal/dual extension; not a hexagonal algorithm specified by the 2024 MBD paper",
                "hexAreaOptimalityClaimed":false},
            "crs":["EPSG:4326","OGC:CRS84"],
            "numericIDs":{"encoding":"level-prefix-dense-v1","nativeBits":128,"checkedBits":64,
                "maxCompleteU64Level":self.max_u64_level(),"scope":"requires this grid configuration; not DGGAL packed IDs"},
            "formats":{"geojson":true,"dggsJSONScalar":true,"dggsJSONTensor":data::TENSOR_ORDER,
                "tensorMaximumDimensions":16,"tensorAxisSelection":"explicit index for every named dimension",
                "ubjson":false,"dggsJSONFG":false},
            "nativeSubzoneOrder":self.order_name(),"subzoneSelection":if self.family()==Family::Triangle {"nested children"}else{"positive-area intersection"},
            "neighborSlots":"local integer topology order and reciprocal slot; not compass directions or polygon edge numbers",
            "areaModel":"configured sphere or authalic sphere; not exactly equal-area cells",
            "limits":{"zones":self.limits.max_zones,"visits":self.limits.max_visits,"sites":self.limits.max_sites},
            "gpuStencil":{"available":self.family()!=Family::Triangle,"schema":"catalan-hex-stencil-v1","slots":7,"patchHalo":"complete one-hop","gpuBackend":"optional tinygrad Python package"},
            "gpuHierarchy":{"available":true,"schema":"catalan-hierarchy-stencil-v1","layout":"csr-input-rows-v1","relations":["parents","children"],"sharedRelationships":true,"patchInputs":"complete related union"},
            "gpuGeometricHierarchy":{"available":true,"schema":"catalan-geometric-hierarchy-v1","areas":"fixed spherical intersections in steradians","support":"complete resolved positive-area overlap; not logical parents only","ordering":"central-first-ccw-min-rank-v1","numerics":"f64 clipping with contact/coverage guards"},
            "supportMetadata":{"available":true,"schema":"catalan-stencil-support-v1",
                "requiredInputIDs":true,"haloIDs":true,"rowAndColumnCoverage":true,
                "scope":"geometry/topology completeness, independent of observation visibility",
                "parentOrder":"ascending-global-rank-v1"},
            "finiteVolume":{"available":self.family()!=Family::Triangle,"schema":"catalan-finite-volume-v1",
                "geometry":"locally checked positive dual-edge length / center distance",
                "operators":["edge gradient","flux divergence","laplacian","CFL-bounded diffusion"],
                "units":["unit-sphere","physical"],"gpuBackend":"optional tinygrad Python package",
                "globalIdentities":"require complete reciprocal domain; cropped outputs alone do not conserve total mass"},
            "tangentTransport":{"available":self.family()!=Family::Triangle,"schema":"catalan-tangent-transport-v1",
                "connection":"shortest-great-circle-spin-one-v1","framePolicy":"least-aligned-axis-v1",
                "reciprocal":"exact transpose","frameIdentitySeparateFromGeometry":true,
                "gpuOperator":"optional GaugeVectorConv, tangent SO(2) covariance"},
            "optionalGpuOperators":{"nonlinearEdgeMessages":true,"fixedCandidateSphericalScatter":true,
                "backend":"tinygrad Python package","discreteCandidateGradients":false,
                "torchBridge":"optional first-order autograd with explicit CUDA context copies"},
            "ogcConformanceClaimed":false,"dggalRuntimeRequired":false,
            "dggalReference":reference["referenceSource"],"dggalRevision":reference["referenceRevision"],
            "dggalMethods":reference["methods"]})
    }
}
