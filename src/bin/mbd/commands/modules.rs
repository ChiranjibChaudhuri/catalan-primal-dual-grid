//! Commands for the newer library modules (codec, remapping, space-time keys,
//! exterior-calculus and adaptive-mesh export, swath cover).
//!
//! Add a command by appending a `Command` to `COMMANDS`; see the template in
//! `commands/mod.rs`. Nothing outside this file needs to change. Each module's
//! commands live in their own file under `modules/`; `support.rs` holds the
//! argument helpers they share.

use super::Command;

mod codec;
mod meshes;
mod remap;
mod spacetime;
mod support;
mod swath;

pub const COMMANDS: &[Command] = &[
    Command {
        name: "codec-encode",
        help: "codec-encode FILE -o OUT  Wavelet shard of a level field (--level L --coarse-level C --tolerance T, 0 = lossless, [--block-size B]); prints statistics",
        value_options: &["coarse-level", "tolerance", "block-size"],
        flag_options: &[],
        allowed_options: &["level"],
        positionals: (1, 1),
        owns_output: true,
        run: codec::encode,
    },
    Command {
        name: "codec-decode",
        help: "codec-decode FILE        Decode a wavelet shard (--level L --coarse-level C) to a JSON value array",
        value_options: &["coarse-level"],
        flag_options: &[],
        allowed_options: &["level"],
        positionals: (1, 1),
        owns_output: false,
        run: codec::decode,
    },
    Command {
        name: "remap-latlon",
        help: "remap-latlon FILE [L]    Conservative remap of a row-major --nlon N --nlat M field (south to north, from -180) to level L; --latitude geodetic|authalic (default geodetic), --second-order, or --adjoint for level L back to the grid",
        value_options: &["nlon", "nlat", "latitude"],
        flag_options: &["second-order", "adjoint"],
        allowed_options: &["level"],
        positionals: (1, 2),
        owns_output: false,
        run: remap::latlon,
    },
    Command {
        name: "remap-weights",
        help: "remap-weights [L]        catalan-cross-dggs-remap-v1 weights from --nlon N --nlat M (--latitude geodetic|authalic) to level L",
        value_options: &["nlon", "nlat", "latitude"],
        flag_options: &[],
        allowed_options: &["level"],
        positionals: (0, 1),
        owns_output: false,
        run: remap::weights,
    },
    Command {
        name: "st-encode",
        help: "st-encode zone T         Space-time key of a zone at time step T [--altitude-step Z] (--regime hyperbolic-2d|diffusive-2d|hyperbolic-3d|diffusive-3d, --curve hilbert|morton, --gamma G, --z-onset K); default aperture-4 grid only",
        value_options: &["altitude-step", "regime", "curve", "gamma", "z-onset"],
        flag_options: &[],
        allowed_options: &[],
        positionals: (2, 2),
        owns_output: false,
        run: spacetime::encode,
    },
    Command {
        name: "st-decode",
        help: "st-decode KEY            Zone, level, time step, altitude step and configuration of a 0x-prefixed 128-bit space-time key",
        value_options: &[],
        flag_options: &[],
        allowed_options: &[],
        positionals: (1, 1),
        owns_output: false,
        run: spacetime::decode,
    },
    Command {
        name: "dec-complex",
        help: "dec-complex [L]          catalan-dec-complex-v1 exterior-calculus document of level L; default aperture-4 grid only",
        value_options: &[],
        flag_options: &[],
        allowed_options: &["level"],
        positionals: (0, 1),
        owns_output: false,
        run: meshes::dec,
    },
    Command {
        name: "amr-mesh",
        help: "amr-mesh                 catalan-amr-finite-volume-v1 document refined from --coarse-level C to --level F inside --cap 'c1,c2,RADIUS_M[,LEVEL];...' (order per --crs); default aperture-4 grid only",
        value_options: &["coarse-level", "cap"],
        flag_options: &[],
        allowed_options: &["level", "crs"],
        positionals: (0, 0),
        owns_output: false,
        run: meshes::amr,
    },
    Command {
        name: "swath",
        help: "swath [L]                Space-time key intervals swept by a nadir swath at level L (default 5): --sma-km --inc-deg --half-swath-deg --t1 [--ecc --raan-deg --argp-deg --ma-deg --epoch --t0, default 0] [--regime --curve --gamma (default 13) --z-onset] [--max-cells-per-step --max-intervals --coalesce-gap]; Earth rotation is measured from t = 0 for every orbit",
        value_options: &[
            "sma-km",
            "ecc",
            "inc-deg",
            "raan-deg",
            "argp-deg",
            "ma-deg",
            "half-swath-deg",
            "epoch",
            "t0",
            "t1",
            "regime",
            "curve",
            "gamma",
            "z-onset",
            "max-cells-per-step",
            "max-intervals",
            "coalesce-gap",
        ],
        flag_options: &[],
        allowed_options: &["level"],
        positionals: (0, 1),
        owns_output: false,
        run: swath::swath,
    },
];
