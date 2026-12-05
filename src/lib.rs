#![doc = include_str!("../README.md")]

pub mod amr;
pub mod analytic_base;
pub mod bim;
pub mod codec;
pub mod dec;
pub mod dggs;
pub mod geodesic;
pub mod geographic;
pub mod hex_a3;
pub mod hex_metric;
pub mod lookup;
pub mod mesh;
pub mod native;
pub mod orbital;
pub mod polyhedra;
pub mod projection;
pub mod remap;
pub mod smooth_map;
pub mod spatiotemporal;
pub mod spherical;
pub mod topology;

pub use glam::DVec3 as Vec3;
