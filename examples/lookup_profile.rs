//! Point-lookup profile: median ns per point on one thread, plus a checksum so
//! that variants of the lookup can be compared for identical answers.
//!
//! cargo run --release --example lookup_profile -- [points] [levels...]
use catalan_dggs::{
    Vec3,
    geographic::Surface,
    native::{Family, Limits, NativeGrid, Zone, bulk::Threads},
};
use std::{num::NonZeroUsize, time::Instant};

fn points(n: usize, seed: u64) -> Vec<Vec3> {
    let mut s: u64 = seed.max(1);
    let mut unit = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let z = 2.0 * unit() - 1.0;
            let t = std::f64::consts::TAU * unit();
            let r = (1.0 - z * z).max(0.0).sqrt();
            Vec3::new(r * t.cos(), r * t.sin(), z)
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(200_000);
    let levels: Vec<u8> = if args.len() > 1 {
        args[1..].iter().map(|s| s.parse().unwrap()).collect()
    } else {
        vec![2, 4, 6, 7, 9, 12, 15]
    };
    let grid = NativeGrid::primal_dual(Family::Hexagon4, Surface::Wgs84Authalic, Limits::default())
        .unwrap();
    let pts = points(n, 0x5EED);
    let one = Threads::Exactly(NonZeroUsize::new(1).unwrap());
    println!("level,ns_per_point,checksum");
    for &l in &levels {
        let mut times = Vec::new();
        let mut sum = 0u64;
        for _ in 0..5 {
            let t = Instant::now();
            let zs = grid.points_to_zones_bulk(l, &pts, one).unwrap();
            times.push(t.elapsed().as_secs_f64() * 1e9 / n as f64);
            sum = zs.iter().fold(0u64, |a, z| {
                let v = match z {
                    Zone::Hexagon(c) => c.vertex,
                    Zone::Triangle(_) => unreachable!(),
                };
                a.wrapping_mul(31).wrapping_add(v)
            });
        }
        times.sort_by(f64::total_cmp);
        println!("{l},{:.0},{sum:016x}", times[2]);
    }
}
