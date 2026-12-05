//! Native MBD command-line operations. Run `mbd --help` for syntax.
use catalan_dggs::{
    Vec3,
    geographic::{Crs, GeoExtent, Surface},
    hex_a3::{Aperture, HexGeometry},
    mesh::TriMesh,
    native::{DataDimension, Family, HierarchyRelation, Limits, NativeGrid, Zone},
    polyhedra::icosahedron,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs,
};
// The command registry lives beside this file so that `src/bin/mbd.rs` keeps its path
// (provenance scripts and manifests hash it by name).
#[path = "mbd/commands/mod.rs"]
mod commands;
use commands::Command;
pub(crate) type Result<T> = std::result::Result<T, Box<dyn Error>>;

// The `\` line continuations strip each line's leading spaces, so the printed
// command lines start at column 0. Registered command help lines are printed
// between these two parts.
pub(crate) const HELP_COMMANDS: &str = "Native Catalan slice-and-dice primal/dual and analytical MBD\n\
Usage: mbd [--family triangle|hex] [options] COMMAND [arguments]\n\
Commands:\n\
  info [zone]             Grid metadata or zone details\n\
  configuration-snapshot Exact-bit portable grid configuration\n\
  zone coord1,coord2 [L]   Locate a coordinate (default EPSG:4326 lat,lon)\n\
  level [L]               Counts, mean area, size and scale\n\
  grid [L]                GeoJSON grid, optionally --bbox S,W,N,E\n\
  geom zone               GeoJSON zone geometry\n\
  list [L]                JSON zone IDs\n\
  rel zone1 zone2         Hierarchy and geometric relationships\n\
  sub zone [index]        Ordered subzones (--depth D, default 1)\n\
  index parent child      Subzone index\n\
  compact file [L]        Reversible discrete compaction\n\
  decompact file [L]      Expand to a specified/stored level\n\
  togeo file              Scalar or explicitly sliced tensor DGGS-JSON to GeoJSON\n\
  encode-data zone file   Encode native {dimensions,values} as DGGS-JSON\n\
  capabilities            Configured native capabilities and DGGAL method map\n\
  numeric-id zone|number  Convert configuration-scoped numeric and text IDs\n\
  neighbors zone          Neighbor IDs with local and reciprocal slots\n\
  extent zone             CRS-aware geographic bounds with wrap flag\n\
  stencil L               GPU hex stencil, optional --zones FILE patch\n\
  hierarchy-stencil L     GPU CSR hierarchy, --relation parents|children\n\
  geometric-stencil L     Intersection-area hierarchy, --relation parents|children\n\
  finite-volume-stencil L Geometry-derived edge diffusion coefficients\n\
  transport-stencil L     Tangent spin-one great-circle transport\n\
  metrics zone            Cell area, perimeter, quality and area centroid\n\
  disk zone radius        Zones within a graph-hop radius, with distances\n\
  ring zone radius        Zones at exactly that graph-hop distance\n\
  distance zone1 zone2    Minimum edge-adjacency hop count\n\
  path zone1 zone2        Deterministic minimum-hop path\n\
  validate L              Complete budgeted numerical audit of level L\n";
pub(crate) const HELP_OPTIONS: &str = "Options:\n\
  --mesh FILE             JSON {vertices:[[x,y,z],...],faces:[[i,j,k],...]}\n\
  --snapshot FILE         Replay exact grid identity; resource options allowed\n\
  --base catalan|icosahedron|paper|analytic (default: catalan; triangle: icosahedron)\n\
  --frequency N (analytic default: 16; unavailable for catalan)\n\
  --refinements N (paper default: 4)\n\
  --hex-geometry slice-dice|smooth-catalan|interpolating|intrinsic (hex only)\n\
  --max-base-faces N --aperture 3|4|7|13 or integer powers of one (hex)\n\
  --surface authalic|sphere --radius R (sphere only; default 6371007.180918474)\n\
  --crs EPSG:4326|OGC:CRS84 --level L --depth D --bbox S,W,N,E\n\
  --centroids --compact --segments N (default 16) -o FILE\n\
  --slice time=1,band=0    Dimension indices, or JSON [[name,index],...]\n\
  --mpp M --scale-denom S --pixels W,H --display-res MM (default 0.28)\n\
  --max-zones N --max-visits N --max-sites N\n\
GeoJSON always uses CRS84 longitude,latitude. Counts/indices use JSON strings.\n\
Default: hex aperture 4 on the unrefined Catalan seed with slice-dice geometry.\n\
Explicit legacy bases/meshes retain their historical family/aperture defaults\n\
and interpolating hex geometry. The Catalan base has no refinement offset.\n\
Hex compaction preserves the recorded target-level discrete set.\n";
/// Built-in option names that take a value.
pub(crate) const BUILTIN_VALUE_OPTIONS: [&str; 27] = [
    "family",
    "mesh",
    "snapshot",
    "base",
    "frequency",
    "refinements",
    "max-base-faces",
    "aperture",
    "hex-geometry",
    "surface",
    "radius",
    "crs",
    "level",
    "depth",
    "bbox",
    "segments",
    "slice",
    "zones",
    "relation",
    "o",
    "mpp",
    "scale-denom",
    "pixels",
    "display-res",
    "max-zones",
    "max-visits",
    "max-sites",
];
/// Built-in option names that take no value.
pub(crate) const BUILTIN_FLAGS: [&str; 4] = ["help", "centroids", "compact", "count"];
/// `--help` text: the built-in text with registered command lines inserted
/// after the built-in commands.
fn help_text(registry: &[&Command]) -> String {
    let mut text = String::from(HELP_COMMANDS);
    for command in registry {
        text.push_str(command.help);
        text.push('\n');
    }
    text.push_str(HELP_OPTIONS);
    text
}
/// Parsed command line. `positionals[0]` is the command name.
pub(crate) struct Args {
    pub(crate) options: BTreeMap<String, String>,
    pub(crate) flags: BTreeSet<String>,
    pub(crate) positionals: Vec<String>,
}
impl Args {
    fn parse(registry: &[&Command]) -> Result<Self> {
        Self::parse_from(std::env::args().skip(1), registry)
    }
    fn parse_from(
        arguments: impl IntoIterator<Item = String>,
        registry: &[&Command],
    ) -> Result<Self> {
        let mut args = arguments.into_iter();
        let mut result = Self {
            options: BTreeMap::new(),
            flags: BTreeSet::new(),
            positionals: Vec::new(),
        };
        let takes_value = |key: &str| {
            BUILTIN_VALUE_OPTIONS.contains(&key)
                || registry.iter().any(|c| c.value_options.contains(&key))
        };
        let is_flag = |key: &str| {
            BUILTIN_FLAGS.contains(&key) || registry.iter().any(|c| c.flag_options.contains(&key))
        };
        while let Some(arg) = args.next() {
            let key = arg.trim_start_matches('-');
            if arg.starts_with('-') && takes_value(key) {
                let value = args.next().ok_or("option requires a value")?;
                if result.options.insert(key.into(), value).is_some() {
                    return Err("duplicate option".into());
                }
            } else if arg.starts_with('-') && is_flag(key) {
                if !result.flags.insert(key.into()) {
                    return Err("duplicate flag".into());
                }
            } else if arg.starts_with("--")
                || (arg.starts_with('-')
                    && !arg
                        .chars()
                        .nth(1)
                        .is_some_and(|c| c.is_ascii_digit() || c == '.'))
            {
                return Err(format!("unknown option {arg}").into());
            } else {
                result.positionals.push(arg)
            }
        }
        Ok(result)
    }
    /// Arguments after the command name.
    pub(crate) fn operands(&self) -> &[String] {
        self.positionals.get(1..).unwrap_or(&[])
    }
    /// Value of a value-taking option, if given.
    pub(crate) fn option(&self, key: &str) -> Option<&str> {
        self.options.get(key).map(String::as_str)
    }
    /// Whether a flag was given.
    pub(crate) fn flag(&self, key: &str) -> bool {
        self.flags.contains(key)
    }
    /// Parses an option value, or returns `default` when it is absent.
    pub(crate) fn number<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T>
    where
        T::Err: Error + 'static,
    {
        self.options
            .get(key)
            .map(|v| v.parse().map_err(Into::into))
            .unwrap_or(Ok(default))
    }
    pub(crate) fn crs(&self) -> Result<Crs> {
        match self
            .options
            .get("crs")
            .map(String::as_str)
            .unwrap_or("EPSG:4326")
        {
            "EPSG:4326" => Ok(Crs::Epsg4326),
            "OGC:CRS84" | "CRS84" => Ok(Crs::Crs84),
            _ => Err("unsupported CRS".into()),
        }
    }
    pub(crate) fn bbox(&self) -> Result<Option<GeoExtent>> {
        self.options
            .get("bbox")
            .map(|v| {
                let a = csv::<f64>(v, 4)?;
                Ok(GeoExtent::new(a[0], a[1], a[2], a[3])?)
            })
            .transpose()
    }
    /// Rejects options that do not apply to `command`. `registered` is the
    /// registry entry for `command`, if it is not a built-in command.
    fn allowed(&self, command: &str, registered: Option<&Command>) -> Result<()> {
        let globals = [
            "family",
            "mesh",
            "snapshot",
            "base",
            "frequency",
            "refinements",
            "max-base-faces",
            "aperture",
            "hex-geometry",
            "surface",
            "radius",
            "o",
            "max-zones",
            "max-visits",
            "max-sites",
        ];
        let own: &[&[&str]] = match registered {
            Some(c) => &[c.value_options, c.flag_options],
            None => &[],
        };
        let extra: &[&str] = if let Some(c) = registered {
            c.allowed_options
        } else {
            match command {
                "info" | "metrics" | "extent" => &["crs"],
                "zone" => &[
                    "crs",
                    "level",
                    "mpp",
                    "scale-denom",
                    "pixels",
                    "bbox",
                    "display-res",
                    "depth",
                ],
                "level" => &[
                    "level",
                    "mpp",
                    "scale-denom",
                    "pixels",
                    "bbox",
                    "display-res",
                    "depth",
                ],
                "grid" => &[
                    "level",
                    "bbox",
                    "mpp",
                    "scale-denom",
                    "pixels",
                    "display-res",
                    "depth",
                    "segments",
                    "centroids",
                    "compact",
                ],
                "list" => &[
                    "level",
                    "bbox",
                    "mpp",
                    "scale-denom",
                    "pixels",
                    "display-res",
                    "depth",
                    "compact",
                ],
                "geom" => &["segments", "centroids"],
                "rel" | "index" => &[],
                "disk" | "ring" | "distance" | "path" | "validate" => &[],
                "capabilities" | "numeric-id" | "neighbors" | "configuration-snapshot" => &[],
                "stencil" => &["zones"],
                "hierarchy-stencil" => &["zones", "relation"],
                "geometric-stencil" => &["zones", "relation"],
                "finite-volume-stencil" | "transport-stencil" => &["zones"],
                "encode-data" => &["depth"],
                "sub" => &["depth", "crs", "centroids", "count"],
                "compact" | "decompact" => &["level"],
                "togeo" => &["depth", "segments", "centroids", "slice"],
                _ => return Err("unknown command".into()),
            }
        };
        for key in self.options.keys().chain(self.flags.iter()) {
            let key_str = key.as_str();
            if !globals.contains(&key_str)
                && !extra.contains(&key_str)
                && !own.iter().any(|names| names.contains(&key_str))
            {
                return Err(format!("option {key} is not applicable to {command}").into());
            }
        }
        Ok(())
    }
}
pub(crate) fn csv<T: std::str::FromStr>(value: &str, n: usize) -> Result<Vec<T>>
where
    T::Err: Error + 'static,
{
    let parsed = value
        .split(',')
        .map(|s| s.parse().map_err(Into::into))
        .collect::<Result<Vec<T>>>()?;
    if parsed.len() != n {
        return Err("incorrect number of comma-separated coordinates".into());
    }
    Ok(parsed)
}
pub(crate) fn read_bounded_file(path: &str, cap: usize, label: &str) -> Result<Vec<u8>> {
    use std::io::Read;
    let limit = u64::try_from(cap)
        .ok()
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| format!("{label} byte budget overflow"))?;
    let mut bytes = Vec::new();
    fs::File::open(path)?.take(limit).read_to_end(&mut bytes)?;
    if bytes.len() > cap {
        return Err(format!("{label} exceeds byte budget").into());
    }
    Ok(bytes)
}
fn read_mesh(path: &str, limits: Limits, max_base_faces: usize) -> Result<TriMesh> {
    let cap = limits
        .max_sites
        .min(limits.max_visits / 3)
        .saturating_mul(192)
        .saturating_add(max_base_faces.min(limits.max_visits / 3).saturating_mul(96))
        .saturating_add(8192)
        .min(usize::MAX / 2);
    let doc: Value = serde_json::from_slice(&read_bounded_file(path, cap, "mesh")?)?;
    let raw_vertices = doc["vertices"]
        .as_array()
        .ok_or("mesh vertices must be an array")?;
    let raw_faces = doc["faces"]
        .as_array()
        .ok_or("mesh faces must be an array")?;
    if raw_vertices.len() > limits.max_sites
        || raw_faces.len() > max_base_faces
        || raw_vertices.len() > u32::MAX as usize
        || raw_faces.len() > u32::MAX as usize
        || raw_vertices
            .len()
            .checked_add(raw_faces.len())
            .and_then(|n| n.checked_mul(3))
            .is_none_or(|n| n > limits.max_visits)
    {
        return Err("mesh exceeds configured resource limits".into());
    }
    let vertices = raw_vertices
        .iter()
        .map(|v| {
            let a = v
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or("mesh vertex must have three coordinates")?;
            Ok(Vec3::new(
                a[0].as_f64().ok_or("invalid coordinate")?,
                a[1].as_f64().ok_or("invalid coordinate")?,
                a[2].as_f64().ok_or("invalid coordinate")?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let faces = raw_faces
        .iter()
        .map(|v| {
            let a = v
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or("mesh face must have three indices")?;
            let mut f = [0; 3];
            for i in 0..3 {
                f[i] = u32::try_from(a[i].as_u64().ok_or("invalid mesh index")?)?;
            }
            Ok(f)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(TriMesh::new(vertices, faces)?)
}
fn grid(args: &Args) -> Result<NativeGrid> {
    let grid = base_grid(args)?;
    match args.options.get("hex-geometry").map(String::as_str) {
        None => Ok(grid),
        Some("slice-dice") => Ok(grid.with_hex_geometry(HexGeometry::SliceDice)?),
        Some("smooth-catalan") => Ok(grid.with_hex_geometry(HexGeometry::SmoothCatalan)?),
        Some("interpolating") => Ok(grid.with_hex_geometry(HexGeometry::Interpolating)?),
        Some("intrinsic") => Ok(grid.with_hex_geometry(HexGeometry::Intrinsic)?),
        Some(_) => Err(
            "hex-geometry must be slice-dice, smooth-catalan, interpolating, or intrinsic".into(),
        ),
    }
}
fn base_grid(args: &Args) -> Result<NativeGrid> {
    if let Some(path) = args.options.get("snapshot") {
        if [
            "family",
            "mesh",
            "base",
            "frequency",
            "refinements",
            "aperture",
            "hex-geometry",
            "surface",
            "radius",
        ]
        .iter()
        .any(|key| args.options.contains_key(*key))
        {
            return Err("snapshot conflicts with geometry recipe options".into());
        }
        let defaults = Limits::default();
        let limits = Limits {
            max_zones: args.number("max-zones", defaults.max_zones)?,
            max_visits: args.number("max-visits", defaults.max_visits)?,
            max_sites: args.number("max-sites", defaults.max_sites)?,
        };
        let max_faces = args.number("max-base-faces", 100_000usize)?;
        let cap = limits
            .max_sites
            .checked_mul(192)
            .and_then(|v| max_faces.checked_mul(96).and_then(|f| v.checked_add(f)))
            .and_then(|v| v.checked_add(8192))
            .ok_or("snapshot byte budget overflow")?;
        let bytes = read_bounded_file(path, cap, "snapshot")?;
        return Ok(NativeGrid::from_configuration_snapshot(
            &serde_json::from_slice(&bytes)?,
            limits,
            max_faces,
        )?);
    }
    // Historical explicit bases and custom meshes keep their implicit recipe.
    // The unqualified Catalan recipe uses the single public refinement level.
    let legacy_base = args.options.contains_key("mesh")
        || args
            .options
            .get("base")
            .is_some_and(|base| base != "catalan");
    let family_name = args.options.get("family").map(String::as_str);
    let mut family = match family_name.unwrap_or(if legacy_base { "triangle" } else { "hex" }) {
        "triangle" => Family::Triangle,
        "hex" | "hexagon" if legacy_base => Family::Hexagon,
        "hex" | "hexagon" => Family::Hexagon4,
        "hex4" => Family::Hexagon4,
        "hex7" => Family::Hexagon7,
        "hex13" => Family::Hexagon13,
        _ => return Err("family must be triangle or hex".into()),
    };
    if let Some(aperture) = args.options.get("aperture") {
        if family == Family::Triangle {
            return Err("aperture applies to the hex family".into());
        }
        let selected = match aperture.as_str() {
            "3" => Family::Hexagon,
            "4" => Family::Hexagon4,
            "7" => Family::Hexagon7,
            "13" => Family::Hexagon13,
            _ => {
                let value = aperture.parse::<u64>()?;
                let mut choice = None;
                for base in [
                    Aperture::Three,
                    Aperture::Four,
                    Aperture::Seven,
                    Aperture::Thirteen,
                ] {
                    let mut remainder = value;
                    let mut steps = 0u8;
                    while remainder > 1 && remainder % base.ratio() == 0 {
                        remainder /= base.ratio();
                        steps += 1;
                    }
                    if remainder == 1 && steps >= 2 {
                        choice = Some(Family::HexPower {
                            aperture: base,
                            steps,
                        });
                        break;
                    }
                }
                choice.ok_or("unsupported hex aperture")?
            }
        };
        if matches!(family_name, Some("hex4" | "hex7" | "hex13")) && family != selected {
            return Err("conflicting family and aperture".into());
        }
        family = selected;
    }
    let surface = match args
        .options
        .get("surface")
        .map(String::as_str)
        .unwrap_or("authalic")
    {
        "authalic" => {
            if args.options.contains_key("radius") {
                return Err("radius is only applicable to sphere surface".into());
            }
            Surface::Wgs84Authalic
        }
        "sphere" => Surface::Sphere {
            radius: args.number("radius", 6371007.180918474)?,
        },
        _ => return Err("surface must be authalic or sphere".into()),
    };
    let defaults = Limits::default();
    let limits = Limits {
        max_zones: args.number("max-zones", defaults.max_zones)?,
        max_visits: args.number("max-visits", defaults.max_visits)?,
        max_sites: args.number("max-sites", defaults.max_sites)?,
    };
    if let Some(path) = args.options.get("mesh") {
        if ["base", "frequency", "refinements"]
            .iter()
            .any(|k| args.options.contains_key(*k))
        {
            return Err("mesh conflicts with base options".into());
        }
        let max_base_faces = args.number("max-base-faces", 100_000usize)?;
        return Ok(NativeGrid::new(
            read_mesh(path, limits, max_base_faces)?,
            family,
            surface,
            limits,
        )?);
    }
    match args
        .options
        .get("base")
        .map(String::as_str)
        .unwrap_or(if family == Family::Triangle {
            "icosahedron"
        } else {
            "catalan"
        }) {
        "catalan" => {
            if args.options.contains_key("frequency") || args.options.contains_key("refinements") {
                return Err(
                    "catalan base has no frequency or refinement offset; select the public level"
                        .into(),
                );
            }
            if args.number("max-base-faces", 100_000usize)? < 60 {
                return Err("catalan seed exceeds base face budget".into());
            }
            Ok(NativeGrid::primal_dual(family, surface, limits)?)
        }
        "icosahedron" => {
            if args.options.contains_key("frequency")
                || args.options.contains_key("refinements")
                || args.options.contains_key("max-base-faces")
            {
                return Err("frequency and base budget require the analytic base".into());
            }
            Ok(NativeGrid::new(icosahedron(), family, surface, limits)?)
        }
        "paper" => {
            if args.options.contains_key("frequency") {
                return Err("paper base uses --refinements rather than --frequency".into());
            }
            Ok(NativeGrid::paper_with_family(
                family,
                args.number("refinements", 4u8)?,
                surface,
                limits,
                args.number("max-base-faces", 100_000usize)?,
            )?)
        }
        "analytic" => {
            if args.options.contains_key("refinements") {
                return Err("refinements requires the paper base".into());
            }
            Ok(NativeGrid::analytical(
                family,
                args.number("frequency", 16u32)?,
                surface,
                limits,
                args.number("max-base-faces", 100_000usize)?,
            )?)
        }
        _ => Err("base must be catalan, icosahedron, paper, or analytic".into()),
    }
}
pub(crate) fn ids(g: &NativeGrid, zones: &[Zone]) -> Result<Value> {
    Ok(json!(
        zones
            .iter()
            .map(|&z| g.text_id(z))
            .collect::<std::result::Result<Vec<_>, _>>()?
    ))
}
pub(crate) fn selected_level(g: &NativeGrid, a: &Args, pos: Option<&String>) -> Result<u8> {
    let alternatives = ["level", "mpp", "scale-denom", "pixels"]
        .iter()
        .filter(|&&k| a.options.contains_key(k))
        .count()
        + usize::from(pos.is_some());
    if alternatives > 1 {
        return Err("specify only one level selection method".into());
    }
    let depth = a.number("depth", 0)?;
    let result = if let Some(p) = pos {
        p.parse()?
    } else if a.options.contains_key("level") {
        a.number("level", 0)?
    } else if a.options.contains_key("mpp") {
        g.level_from_meters(a.number("mpp", 0.)?, depth)?
    } else if a.options.contains_key("scale-denom") {
        g.level_from_scale(
            a.number("scale-denom", 0.)?,
            depth,
            a.number("display-res", 0.28)?,
        )?
    } else if let Some(p) = a.options.get("pixels") {
        let p = csv(p, 2)?;
        g.level_from_pixels(
            a.bbox()?.ok_or("pixels requires bbox")?,
            [p[0], p[1]],
            depth,
        )?
    } else {
        0
    };
    g.count_zones(result)?;
    Ok(result)
}
fn level_info(g: &NativeGrid, l: u8, a: &Args) -> Result<Value> {
    let depth = a.number("depth", 0)?;
    Ok(
        json!({"level":l,"count":g.count_zones(l)?.to_string(),"referenceArea_m2":g.reference_area(l)?,"referenceMeters":g.meters_from_level(l,depth)?,"scaleDenominator":g.scale_from_level(l,depth,a.number("display-res",0.28)?)?}),
    )
}
pub(crate) fn set_document(g: &NativeGrid, zones: &[Zone], level: u8) -> Result<Value> {
    Ok(json!({"dggrs":g.dggrs_uri(),"expansionLevel":level,"zones":ids(g,zones)?}))
}
pub(crate) fn input_zones(g: &NativeGrid, path: &str) -> Result<(Vec<Zone>, Option<u8>)> {
    let cap = g
        .limits()
        .max_zones
        .saturating_mul(256)
        .saturating_add(8192)
        .min(usize::MAX / 2);
    let document: Value = serde_json::from_slice(&read_bounded_file(path, cap, "zone input")?)?;
    let (array, level) = if document.is_array() {
        (&document, None)
    } else {
        if document["dggrs"].as_str() != Some(g.dggrs_uri().as_str()) {
            return Err("foreign compacted set".into());
        }
        let level = u8::try_from(
            document["expansionLevel"]
                .as_u64()
                .ok_or("missing expansion level")?,
        )?;
        (&document["zones"], Some(level))
    };
    let array = array
        .as_array()
        .ok_or("expected JSON zone ID array or compacted set")?;
    if array.len() > g.limits().max_zones {
        return Err("zone input exceeds budget".into());
    }
    Ok((
        array
            .iter()
            .map(|v| Ok(g.parse_id(v.as_str().ok_or("invalid zone ID")?)?))
            .collect::<Result<Vec<_>>>()?,
        level,
    ))
}
fn slice_indices(text: &str) -> Result<BTreeMap<String, usize>> {
    let pairs: Vec<(String, usize)> = if text.trim_start().starts_with('[') {
        serde_json::from_str(text)?
    } else {
        text.split(',')
            .map(|pair| {
                let (name, index) = pair
                    .rsplit_once('=')
                    .ok_or("slice requires name=index pairs")?;
                Ok((name.into(), index.parse()?))
            })
            .collect::<Result<_>>()?
    };
    let mut indices = BTreeMap::new();
    for (name, index) in pairs {
        if name.is_empty() || indices.insert(name, index).is_some() {
            return Err("slice dimension names must be nonempty and unique".into());
        }
    }
    Ok(indices)
}
fn encode_data(g: &NativeGrid, parent: Zone, depth: u8, path: &str) -> Result<Value> {
    let limits = g.limits();
    let cap = limits
        .max_visits
        .saturating_mul(256)
        .saturating_add(16_384)
        .min(usize::MAX / 2);
    let doc: Value = serde_json::from_slice(&read_bounded_file(path, cap, "data input")?)?;
    let raw_dims = doc
        .get("dimensions")
        .map(|v| v.as_array().ok_or("dimensions must be an array"))
        .transpose()?;
    let mut cells = 1usize;
    let mut coordinates = 0usize;
    if let Some(dims) = raw_dims {
        if dims.len() > 16 {
            return Err("too many data dimensions".into());
        }
        for d in dims {
            let _ = d["name"].as_str().ok_or("dimension name required")?;
            let coords = d["coordinates"]
                .as_array()
                .ok_or("dimension coordinates required")?;
            if coords.is_empty() {
                return Err("dimension coordinates must be nonempty".into());
            }
            cells = cells
                .checked_mul(coords.len())
                .ok_or("dimension product overflow")?;
            coordinates = coordinates
                .checked_add(coords.len())
                .ok_or("dimension coordinate count overflow")?;
            if cells > limits.max_visits || coordinates > limits.max_visits {
                return Err("dimension coordinates exceed budget".into());
            }
        }
    }
    let raw_values = doc["values"].as_object().ok_or("values object required")?;
    let subzones = g.count_subzones(parent, depth)?;
    if subzones > limits.max_zones as u128 {
        return Err("subzone count exceeds budget".into());
    }
    let subzones = usize::try_from(subzones)?;
    let expected_len = subzones.checked_mul(cells).ok_or("value count overflow")?;
    if expected_len > limits.max_visits {
        return Err("property data exceeds budget".into());
    }
    let mut total = coordinates;
    for data in raw_values.values() {
        let arr = data.as_array().ok_or("property data must be an array")?;
        if arr.len() != expected_len {
            return Err("property data length does not match subzone tensor shape".into());
        }
        total = total.checked_add(arr.len()).ok_or("value count overflow")?;
        if total > limits.max_visits {
            return Err("property data exceeds budget".into());
        }
    }
    let dimensions = raw_dims
        .map(|dims| {
            dims.iter()
                .map(|d| DataDimension {
                    name: d["name"].as_str().unwrap().into(),
                    coordinates: d["coordinates"].as_array().unwrap().clone(),
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let values = raw_values
        .iter()
        .map(|(name, data)| (name.clone(), data.as_array().unwrap().clone()))
        .collect::<BTreeMap<_, _>>();
    Ok(g.encode_dggs_json_tensor(parent, depth, &dimensions, &values)?)
}
/// The registry entry for the command named on the command line, if any.
fn registered<'r>(a: &Args, registry: &[&'r Command]) -> Option<&'r Command> {
    let command = a.positionals.first()?;
    registry.iter().copied().find(|c| c.name == command)
}
fn execute(g: &NativeGrid, a: &Args, registry: &[&Command]) -> Result<Value> {
    let command = a.positionals.first().ok_or("missing command; use --help")?;
    let registered = registered(a, registry);
    a.allowed(command, registered)?;
    let p = a.operands();
    let (min, max) = if let Some(c) = registered {
        c.positionals
    } else {
        match command.as_str() {
            "info" | "level" | "grid" | "list" => (0, 1),
            "zone" | "sub" | "compact" | "decompact" => (1, 2),
            "geom"
            | "togeo"
            | "metrics"
            | "validate"
            | "numeric-id"
            | "neighbors"
            | "extent"
            | "stencil"
            | "hierarchy-stencil"
            | "geometric-stencil"
            | "finite-volume-stencil"
            | "transport-stencil" => (1, 1),
            "encode-data" => (2, 2),
            "rel" | "index" | "disk" | "ring" | "path" | "distance" => (2, 2),
            _ => (0, 0),
        }
    };
    if p.len() < min || p.len() > max {
        return Err("incorrect command argument count".into());
    }
    if let Some(c) = registered {
        return (c.run)(g, a);
    }
    let segments = a.number("segments", 16usize)?;
    let centroids = a.flag("centroids");
    match command.as_str() {
        "configuration-snapshot" => Ok(g.configuration_snapshot()?),
        "transport-stencil" => {
            let outputs = a
                .options
                .get("zones")
                .map(|path| input_zones(g, path).map(|(z, _)| z))
                .transpose()?;
            Ok(
                g.tangent_transport_stencil(p[0].parse()?, outputs.as_deref())?
                    .to_document(g)?,
            )
        }
        "finite-volume-stencil" => {
            let outputs = a
                .options
                .get("zones")
                .map(|path| input_zones(g, path).map(|(z, _)| z))
                .transpose()?;
            Ok(g.finite_volume_stencil(p[0].parse()?, outputs.as_deref())?
                .to_document(g)?)
        }
        "geometric-stencil" => {
            let relation = match a.options.get("relation").map(String::as_str) {
                Some("parents") => HierarchyRelation::Parents,
                Some("children") => HierarchyRelation::Children,
                _ => return Err("--relation parents|children is required".into()),
            };
            let outputs = a
                .options
                .get("zones")
                .map(|path| input_zones(g, path).map(|(z, _)| z))
                .transpose()?;
            let s = g.geometric_hierarchy_stencil(p[0].parse()?, relation, outputs.as_deref())?;
            let support = s.support_document(g)?;
            let parent_inputs = if relation == HierarchyRelation::Parents {
                Some(s.parent_input_order()?)
            } else {
                None
            };
            Ok(
                json!({"schema":"catalan-geometric-hierarchy-v1","layout":"csr-input-rows-v1",
                "configuration":g.configuration_id(),"relation":s.relation.as_str(),
                "inputLevel":s.input_level,"outputLevel":s.output_level,
                "inputRanks":s.input_ranks.iter().map(u128::to_string).collect::<Vec<_>>(),
                "outputRanks":s.output_ranks.iter().map(u128::to_string).collect::<Vec<_>>(),
                "offsets":s.offsets,"indices":s.indices,"overlapAreas":s.overlap_areas,
                "inputAreas":s.input_areas,"outputAreas":s.output_areas,"areaUnits":"steradians",
                "centralInputs":s.central_inputs,"cyclicInputs":s.cyclic_inputs,"cyclicOrder":"central-first-ccw-min-rank-v1",
                "parentInputs":parent_inputs,"parentOrder":if parent_inputs.is_some() {Some("ascending-global-rank-v1")} else {None},
                "support":support,
                "relativeOverlapThreshold":catalan_dggs::native::OVERLAP_RELATIVE_THRESHOLD,
                "relativeClosureTolerance":catalan_dggs::native::OVERLAP_CLOSURE_TOLERANCE}),
            )
        }
        "hierarchy-stencil" => {
            let relation = match a.options.get("relation").map(String::as_str) {
                Some("parents") => HierarchyRelation::Parents,
                Some("children") => HierarchyRelation::Children,
                _ => return Err("--relation parents|children is required".into()),
            };
            let outputs = a
                .options
                .get("zones")
                .map(|path| input_zones(g, path).map(|(z, _)| z))
                .transpose()?;
            let s = g.hierarchy_stencil(p[0].parse()?, relation, outputs.as_deref())?;
            Ok(
                json!({"schema":"catalan-hierarchy-stencil-v1","layout":"csr-input-rows-v1",
                "configuration":g.configuration_id(),"relation":s.relation.as_str(),
                "inputLevel":s.input_level,"outputLevel":s.output_level,
                "inputRanks":s.input_ranks.iter().map(u128::to_string).collect::<Vec<_>>(),
                "outputRanks":s.output_ranks.iter().map(u128::to_string).collect::<Vec<_>>(),
                "offsets":s.offsets,"indices":s.indices}),
            )
        }
        "stencil" => {
            let outputs = a
                .options
                .get("zones")
                .map(|path| input_zones(g, path).map(|(z, _)| z))
                .transpose()?;
            let s = g.hex_stencil(p[0].parse()?, outputs.as_deref())?;
            let support = s.support_document(g)?;
            Ok(
                json!({"schema":"catalan-hex-stencil-v1","layout":"center-plus-native-neighbor-slots-v1",
                "configuration":g.configuration_id(),"level":s.level,
                "inputRanks":s.input_ranks.iter().map(u128::to_string).collect::<Vec<_>>(),
                "outputRanks":s.output_ranks.iter().map(u128::to_string).collect::<Vec<_>>(),
                "indices":s.indices,"degrees":s.degrees,"neighborOrder":"native-cyclic-v1","support":support}),
            )
        }
        "capabilities" => Ok(g.capabilities()),
        "numeric-id" => {
            let zone = if p[0].starts_with("mbd1.") {
                g.parse_id(&p[0])?
            } else {
                let ordinal: u128 = p[0].parse()?;
                if ordinal.to_string() != p[0] {
                    return Err("numeric ID must be canonical unsigned decimal".into());
                }
                g.zone_from_numeric_id(ordinal)?
            };
            Ok(
                json!({"zoneId":g.text_id(zone)?,"ordinal128":g.numeric_id(zone)?.to_string(),
                "ordinal64":g.numeric_id_u64(zone).ok().map(|x|x.to_string()),
                "encoding":"level-prefix-dense-v1","configuration":g.configuration_id()}),
            )
        }
        "neighbors" => {
            Ok(
                json!(g.neighbor_relations(g.parse_id(&p[0])?)?.into_iter().map(|r|
            Ok(json!({"zoneId":g.text_id(r.zone)?,"slot":r.slot,"reverseSlot":r.reverse_slot})))
            .collect::<Result<Vec<_>>>()?),
            )
        }
        "extent" => {
            let e = g.extent_crs(g.parse_id(&p[0])?, a.crs()?)?;
            Ok(
                json!({"zoneId":p[0],"crs":if e.crs==Crs::Crs84 {"OGC:CRS84"}else{"EPSG:4326"},
                "lower":e.lower,"upper":e.upper,"wrapsAntimeridian":e.wraps_antimeridian}),
            )
        }
        "encode-data" => encode_data(g, g.parse_id(&p[0])?, a.number("depth", 1)?, &p[1]),
        "metrics" => {
            let zone = g.parse_id(&p[0])?;
            let m = g.cell_metrics(zone)?;
            Ok(
                json!({"zoneId":p[0],"edgeCount":m.edge_count,"area_m2":m.area_m2,
                "area_steradians":m.area_steradians,"areaRatio":m.area_ratio,"perimeter_m":m.perimeter_m,
                "minimumEdge_m":m.min_edge_m,"maximumEdge_m":m.max_edge_m,"sphericalCompactness":m.compactness,
                "representativeCenter":g.zone_center_crs(zone,a.crs()?)?,
                "areaCentroid":g.surface().to_crs(a.crs()?,m.area_centroid)?,
                "centroidOffset_m":m.centroid_offset_m,"localDelaunayMargin":m.local_delaunay_margin}),
            )
        }
        "disk" => {
            let disk = g.grid_disk(g.parse_id(&p[0])?, p[1].parse()?)?;
            let rows = disk
                .into_iter()
                .map(|x| Ok(json!({"zoneId":g.text_id(x.zone)?,"distance":x.distance})))
                .collect::<Result<Vec<_>>>()?;
            Ok(json!(rows))
        }
        "ring" => ids(g, &g.grid_ring(g.parse_id(&p[0])?, p[1].parse()?)?),
        "distance" => Ok(
            json!({"distance":g.grid_distance(g.parse_id(&p[0])?,g.parse_id(&p[1])?)?,"units":"edge-hops"}),
        ),
        "path" => {
            let path = g.shortest_path(g.parse_id(&p[0])?, g.parse_id(&p[1])?)?;
            Ok(json!({"distance":path.len()-1,"zones":ids(g,&path)?}))
        }
        "validate" => {
            let r = g.validate_level(p[0].parse()?)?;
            Ok(
                json!({"dggrs":g.dggrs_uri(),"complete":true,"scope":"single-level numerical audit","level":r.level,
                "checkedZones":r.checked_zones.to_string(),"neighborLinks":r.neighbor_links.to_string(),
                "triangles":r.triangles.to_string(),"pentagons":r.pentagons.to_string(),"hexagons":r.hexagons.to_string(),
                "referenceArea_m2":r.reference_area_m2,"totalArea_steradians":r.total_area_steradians,
                "coverageResidual_steradians":r.area_closure_residual,"coverageTolerance_steradians":r.area_closure_tolerance,
                "neighborReciprocityChecked":true,"delaunayChecked":r.min_delaunay_margin.is_some(),"minimumDelaunayMargin":r.min_delaunay_margin,
                "areaRatioStats":{"mean":r.area.mean_ratio,"std":r.area.std_ratio,"cv":r.area.cv,"rmseFromIdeal":r.area.rmse_ratio,"min":r.area.min_ratio,"max":r.area.max_ratio}}),
            )
        }
        "info" => {
            if let Some(id) = p.first() {
                let z = g.parse_id(id)?;
                let extent = g.extent(z)?;
                Ok(
                    json!({"zoneId":id,"level":z.level(),"center":g.zone_center_crs(z,a.crs()?)?,"area_m2":g.area(z)?,"extent":[extent.south,extent.west,extent.north,extent.east],"neighbors":ids(g,&g.neighbors(z)?)?,"parents":ids(g,&g.parents(z)?)?,"children":if z.level()<g.max_level(){ids(g,&g.children(z)?)?}else{Value::Null}}),
                )
            } else {
                Ok(
                    json!({"dggrs":g.dggrs_uri(),"family":format!("{:?}",g.family()),"hexGeometry":g.hex_geometry().map(|x|format!("{x:?}")),"surface":format!("{:?}",g.surface()),"radius_m":g.surface().radius(),"refinementRatio":g.refinement_ratio(),"maxLevel":g.max_level(),"maxParents":g.max_parents(),"maxNeighbors":g.max_neighbors(),"maxChildren":g.max_children(),"depth64K":g.depth_64k(),"limits":{"zones":g.limits().max_zones,"visits":g.limits().max_visits,"sites":g.limits().max_sites}}),
                )
            }
        }
        "zone" => {
            let c = csv(&p[0], 2)?;
            let l = selected_level(g, a, p.get(1))?;
            let z = g.zone_from_crs(l, a.crs()?, [c[0], c[1]])?;
            Ok(json!({"zoneId":g.text_id(z)?,"level":l}))
        }
        "level" => {
            if p.is_empty()
                && !["level", "mpp", "scale-denom", "pixels"]
                    .iter()
                    .any(|&k| a.options.contains_key(k))
            {
                let depth = a.number("depth", 0u8)?;
                if depth > g.max_level() {
                    return Err("relative depth exceeds maximum level".into());
                }
                Ok(Value::Array(
                    (0..=(g.max_level() - depth))
                        .map(|l| level_info(g, l, a))
                        .collect::<Result<Vec<_>>>()?,
                ))
            } else {
                level_info(g, selected_level(g, a, p.first())?, a)
            }
        }
        "list" | "grid" => {
            let l = selected_level(g, a, p.first())?;
            let mut zones = g.list_zones(l, a.bbox()?)?;
            if a.flags.contains("compact") {
                zones = g.compact(&zones, Some(l))?.zones;
            }
            if command == "list" {
                if a.flags.contains("compact") {
                    set_document(g, &zones, l)
                } else {
                    ids(g, &zones)
                }
            } else {
                let mut out = g.geojson_collection(&zones, segments, centroids)?;
                if a.flags.contains("compact") {
                    out["mbd"]["expansionLevel"] = json!(l);
                }
                Ok(out)
            }
        }
        "geom" => Ok(g.geojson_feature(g.parse_id(&p[0])?, segments, centroids)?),
        "rel" => {
            let (x, y) = (g.parse_id(&p[0])?, g.parse_id(&p[1])?);
            Ok(
                json!({"equal":x==y,"ancestor":g.is_ancestor_of(x,y,None)?,"descendant":g.is_descendant_of(x,y,None)?,"immediateParent":g.is_immediate_parent_of(x,y)?,"immediateChild":g.is_immediate_child_of(x,y)?,"siblings":g.are_siblings(x,y)?,"neighbors":g.are_neighbors(x,y)?,"overlap":g.zones_overlap(x,y)?,"contains":g.contains_zone(x,y)?,"containedIn":g.is_contained_in(x,y)?}),
            )
        }
        "sub" => {
            let z = g.parse_id(&p[0])?;
            let d = a.number("depth", 1)?;
            if a.flags.contains("count") {
                if p.len() > 1 || centroids {
                    return Err("count cannot be combined with index or centroids".into());
                }
                return Ok(json!(g.count_subzones(z, d)?.to_string()));
            }
            if let Some(i) = p.get(1) {
                let sub = g.subzone_at_index(z, d, i.parse()?)?;
                if centroids {
                    Ok(json!(g.zone_center_crs(sub, a.crs()?)?))
                } else {
                    Ok(json!(g.text_id(sub)?))
                }
            } else if centroids {
                Ok(json!(g.subzone_centers_crs(z, d, a.crs()?)?))
            } else {
                ids(g, &g.subzones(z, d)?)
            }
        }
        "index" => Ok(
            json!({"index":g.subzone_index(g.parse_id(&p[0])?,g.parse_id(&p[1])?)?.map(|i|i.to_string())}),
        ),
        "compact" | "decompact" => {
            let (zones, stored) = input_zones(g, &p[0])?;
            if p.len() > 1 && a.options.contains_key("level") {
                return Err("duplicate target level".into());
            }
            let requested = p.get(1).map(|v| v.parse()).transpose()?.or(a
                .options
                .get("level")
                .map(|v| v.parse())
                .transpose()?);
            if command == "compact" {
                let compact = g.compact(&zones, requested.or(stored))?;
                set_document(g, &compact.zones, compact.expansion_level)
            } else {
                ids(
                    g,
                    &g.decompact(
                        &zones,
                        requested
                            .or(stored)
                            .ok_or("decompact requires target level")?,
                    )?,
                )
            }
        }
        "togeo" => {
            let cap = g
                .limits()
                .max_visits
                .saturating_mul(256)
                .saturating_add(16_384)
                .min(usize::MAX / 2);
            let doc = serde_json::from_slice(&read_bounded_file(&p[0], cap, "DGGS-JSON input")?)?;
            let depth = a.options.get("depth").map(|v| v.parse()).transpose()?;
            if let Some(slice) = a.options.get("slice") {
                Ok(g.decode_dggs_json_slice(
                    &doc,
                    depth,
                    &slice_indices(slice)?,
                    segments,
                    centroids,
                )?)
            } else {
                Ok(g.decode_dggs_json(&doc, depth, segments, centroids)?)
            }
        }
        _ => Err("unknown command".into()),
    }
}
/// Where the JSON result goes: the `-o` file, or `None` for standard output.
/// A registered command that owns its output writes `-o` itself, so its JSON
/// result always goes to standard output.
fn json_output_path<'a>(args: &'a Args, registry: &[&Command]) -> Option<&'a str> {
    if registered(args, registry).is_some_and(|c| c.owns_output) {
        None
    } else {
        args.option("o")
    }
}
fn main() {
    let registry: Vec<&'static Command> = commands::all().collect();
    let result = (|| -> Result<()> {
        let args = Args::parse(&registry)?;
        if args.flag("help") {
            print!("{}", help_text(&registry));
            return Ok(());
        }
        let out = execute(&grid(&args)?, &args, &registry)?;
        let mut bytes = serde_json::to_vec_pretty(&out)?;
        bytes.push(b'\n');
        if let Some(path) = json_output_path(&args, &registry) {
            fs::write(path, bytes)?
        } else {
            use std::io::Write;
            std::io::stdout().lock().write_all(&bytes)?
        }
        Ok(())
    })();
    if let Err(error) = result {
        eprintln!("mbd: {error}");
        std::process::exit(2)
    }
}
