//! Turn reviewed match decisions into override files: each accepted
//! replacement mesh is written at the Fallout 34 path it replaces, so the
//! game picks it up without any plugin edits.
//!
//! - `fo4`: the Fallout 4 mesh is copied out of the FO4 data. Its textures and
//!   materials already ship with Fallout 4 and are not copied.
//! - `fo76`: the mesh comes from a folder of FO76 meshes already converted to
//!   FO4 format and retargeted (`nnv nif retarget`); its converted materials
//!   and textures come from `nnv convert76` output.
//! - `fanmade`: the mesh and every material and texture it references that the
//!   fan-made folder has are copied. Plugins are never read or copied.
//!
//! Skinned meshes (armour, bodies, creatures) depend on a skeleton and are
//! skipped unless asked for: swapping them blindly breaks them.

use crate::vfs::DataSource;
use anyhow::{Context, Result, bail};
use nnv_formats::bgsm::Material;
use nnv_formats::terrain::Ground;
use nnv_formats::{collision, nif, paths};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// One reviewed row (from `matches.csv`, possibly edited by hand).
#[derive(Debug, Clone)]
pub struct Decision {
    /// Fallout 34 mesh path being replaced.
    pub path: String,
    /// `fo4`, `fo76` or `fanmade` (other values are skipped).
    pub decision: String,
    /// Source label of the chosen candidate (`fo4`, `fo76`, `fanmade:<id>`).
    pub source: String,
    /// Candidate mesh path.
    pub candidate: String,
}

/// Read `matches.csv`. Rows whose `decision` is not an action are kept and
/// reported as skipped.
pub fn read_matches(path: &Path) -> Result<Vec<Decision>> {
    let mut r = csv::Reader::from_path(path).with_context(|| path.display().to_string())?;
    let h = r.headers()?.clone();
    let col = |n: &str| {
        h.iter()
            .position(|x| x == n)
            .with_context(|| format!("{} has no `{n}` column", path.display()))
    };
    let (pc, dc, sc, bc) = (
        col("path")?,
        col("decision")?,
        col("best_source")?,
        col("best_path")?,
    );
    let mut out = Vec::new();
    for rec in r.records() {
        let rec = rec?;
        let get = |i: usize| rec.get(i).unwrap_or("").trim().to_string();
        out.push(Decision {
            path: paths::normalize(&get(pc)),
            decision: get(dc).to_ascii_lowercase(),
            source: get(sc).to_ascii_lowercase(),
            candidate: paths::normalize(&get(bc)),
        });
    }
    Ok(out)
}

/// What happened to one row.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Applied {
    /// Fallout 34 path.
    pub path: String,
    /// Decision taken.
    pub decision: String,
    /// Mesh used.
    pub candidate: String,
    /// `written`, `skipped` or `failed`.
    pub status: String,
    /// Files written (canonical paths under the output folder).
    pub written: Vec<String>,
    /// Things to look at in game.
    pub warnings: Vec<String>,
}

/// Sources available to `apply`.
pub struct Sources<'a> {
    /// Fallout 34 output, to compare sizes against.
    pub fo34: Option<&'a DataSource>,
    /// Fallout 4 data.
    pub fo4: Option<&'a DataSource>,
    /// FO76 meshes converted to FO4 format (a Data-style folder).
    pub fo76_meshes: Option<&'a DataSource>,
    /// Fan-made folders by label (`fanmade:<id>`).
    pub fanmade: BTreeMap<String, &'a DataSource>,
}

fn write(out: &Path, canonical: &str, bytes: &[u8]) -> Result<()> {
    crate::vfs::write_atomic(out, canonical, bytes)
}

/// A collision error as a reason, without the "invalid data:" prefix.
fn reason(e: &nnv_formats::Error) -> String {
    match e {
        nnv_formats::Error::Invalid(m) => m.clone(),
        e => e.to_string(),
    }
}

/// Whether the game will find `path` without the mod: in Fallout 4's or
/// Fallout 34's data.
fn in_game(src: &Sources, path: &str) -> bool {
    src.fo4.is_some_and(|f| f.contains(path)) || src.fo34.is_some_and(|f| f.contains(path))
}

/// How far apart the centres of two meshes' bounds are, as a fraction of
/// the larger one's size.
/// How two meshes' placed bounds compare: (size ratio b/a, distance between
/// the centres as a fraction of the larger size).
fn fit(a: [f32; 6], b: [f32; 6]) -> Option<(f32, f32)> {
    let edge = |x: [f32; 6]| (0..3).map(|k| x[k + 3] - x[k]).fold(0f32, f32::max);
    let (ea, eb) = (edge(a), edge(b));
    if ea <= 0.0 || eb <= 0.0 {
        return None;
    }
    Some((eb / ea, offset(a, b)?))
}

fn offset(a: [f32; 6], b: [f32; 6]) -> Option<f32> {
    let size = (0..3)
        .map(|k| (a[k + 3] - a[k]).max(b[k + 3] - b[k]))
        .fold(0f32, f32::max);
    if size <= 0.0 {
        return None;
    }
    let d = (0..3)
        .map(|k| ((a[k] + a[k + 3]) - (b[k] + b[k + 3])) / 2.0)
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt();
    Some(d / size)
}

/// How far (game units, or this share of the original's height when
/// larger) a replacement's lowest point may sit from the original's before
/// `apply` keeps the original: the game places both by their origin, so
/// the difference is how far it would float or sink.
pub const MAX_BOTTOM_OFFSET: f32 = 10.0;
/// Share of the original's height allowed instead, for tall meshes.
pub const MAX_BOTTOM_OFFSET_SHARE: f32 = 0.1;
/// Footprint aspect (long side / short side) above which a swap of the
/// long axis between X and Y means the replacement is turned 90 degrees.
pub const YAW_ASPECT: f32 = 1.4;

/// Largest size ratio (either way) of the matching extents, sorted long to
/// short, before a replacement counts as another object.
pub const MAX_SIZE_RATIO: f32 = 2.0;

/// Why a replacement would sit wrong where the original is placed:
/// another size, floating, sinking, lying on its side, or turned. `None`
/// when it fits or can't be told.
/// Bounds are vertex bounds as placed (`[min xyz, max xyz]`).
pub fn misfit(orig: [f32; 6], new: [f32; 6]) -> Option<String> {
    shape_misfit(orig, new)
        .or_else(|| bottom_misfit(orig, new))
        .or_else(|| turn_misfit(orig, new))
}

/// The misfits no shift or turn about Z can fix: another size, or modelled
/// along another axis.
pub fn shape_misfit(orig: [f32; 6], new: [f32; 6]) -> Option<String> {
    let ext = |b: [f32; 6]| [b[3] - b[0], b[4] - b[1], b[5] - b[2]];
    let (eo, en) = (ext(orig), ext(new));
    // Sizes, orientation aside: a household bulb for a lighthouse lamp.
    let sorted = |mut e: [f32; 3]| {
        e.sort_by(|a, b| b.total_cmp(a));
        e
    };
    let (so, sn) = (sorted(eo), sorted(en));
    if so[0] > 0.0 && sn[0] > 0.0 {
        let r = sn[0] / so[0];
        if !(1.0 / MAX_SIZE_RATIO..=MAX_SIZE_RATIO).contains(&r) {
            return Some(format!(
                "replacement is x{r:.1} the original's size: likely another object"
            ));
        }
    }
    // Lying flat against standing on edge: whether the thinnest side is
    // the height. Only told when the thinnest side clearly is one
    // (below 0.7 of the next).
    let thin_is_height = |e: [f32; 3]| {
        let mut i = [0usize, 1, 2];
        i.sort_by(|&a, &b| e[a].total_cmp(&e[b]));
        (e[i[0]] < 0.7 * e[i[1]]).then_some(i[0] == 2)
    };
    if let (Some(a), Some(b)) = (thin_is_height(eo), thin_is_height(en))
        && a != b
    {
        return Some(format!(
            "replacement {} where the original {}: it is modelled along another axis",
            if b { "lies flat" } else { "stands on edge" },
            if a { "lies flat" } else { "stands on edge" }
        ));
    }
    None
}

fn bottom_misfit(orig: [f32; 6], new: [f32; 6]) -> Option<String> {
    let dz = new[2] - orig[2];
    let height = orig[5] - orig[2];
    if dz.abs() > MAX_BOTTOM_OFFSET.max(MAX_BOTTOM_OFFSET_SHARE * height) {
        return Some(format!(
            "replacement's lowest point sits {:.0} units {} than the original's: it would {} \
             (`nnv nif shift --wrap --dz {:.1}` lines the bottoms up)",
            dz.abs(),
            if dz > 0.0 { "higher" } else { "lower" },
            if dz > 0.0 { "float" } else { "sink" },
            -dz
        ));
    }
    None
}

/// Whether a footprint's long side runs along X (`None`: too square to say).
fn long_x(b: [f32; 6]) -> Option<bool> {
    let (x, y) = (b[3] - b[0], b[4] - b[1]);
    if x.min(y) <= 0.0 || x.max(y) / x.min(y) < YAW_ASPECT {
        None
    } else {
        Some(x > y)
    }
}

fn turn_misfit(orig: [f32; 6], new: [f32; 6]) -> Option<String> {
    if let (Some(a), Some(b)) = (long_x(orig), long_x(new))
        && a != b
    {
        return Some(format!(
            "replacement is turned 90 degrees: its long side runs along {} where the original's runs along {}",
            if b { "X" } else { "Y" },
            if a { "X" } else { "Y" }
        ));
    }
    None
}

/// How to line a replacement up with the original: a shift and a turn
/// about Z (degrees), applied through [`collision::wrap_children`].
#[derive(Debug, Clone, PartialEq)]
pub struct Alignment {
    /// Shift, in the original's space.
    pub d: [f32; 3],
    /// Turn about Z in degrees, before the shift.
    pub yaw: f32,
    /// What was done, for the report.
    pub how: String,
}

/// Share of the larger XY extent the footprint centres may be apart before
/// a replacement that otherwise only floats or sinks is centred too.
pub const MAX_CENTRE_OFFSET_SHARE: f32 = 0.1;

fn turn(v: [f32; 3], yaw: f32) -> [f32; 3] {
    let (s, c) = yaw.to_radians().sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]
}

fn bounds(v: &[[f32; 3]]) -> Option<[f32; 6]> {
    let mut b = [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN];
    for p in v {
        for k in 0..3 {
            b[k] = b[k].min(p[k]);
            b[k + 3] = b[k + 3].max(p[k]);
        }
    }
    (b[0] <= b[3]).then_some(b)
}

/// Points spread over a mesh's surface: its vertices, plus points on a
/// barycentric grid over every triangle at about `step` apart (at most 16
/// per edge), so large flat faces count as much as detailed corners.
pub fn surface_points(v: &[[f32; 3]], tris: &[[u32; 3]], step: f32) -> Vec<[f32; 3]> {
    let mut out = v.to_vec();
    if step <= 0.0 {
        return out;
    }
    for t in tris {
        let [a, b, c] = t.map(|k| v[k as usize]);
        let len = |p: [f32; 3], q: [f32; 3]| {
            ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
        };
        let longest = len(a, b).max(len(b, c)).max(len(c, a));
        let n = ((longest / step).ceil() as usize).clamp(1, 16);
        if n < 2 {
            continue;
        }
        for i in 0..=n {
            for j in 0..=n - i {
                let (u, w) = (i as f32 / n as f32, j as f32 / n as f32);
                let z = (1.0 - u - w).max(0.0);
                out.push([0, 1, 2].map(|k| a[k] * u + b[k] * w + c[k] * z));
            }
        }
    }
    out
}

/// How much of the original's volume the replacement fills and vice
/// versa: intersection over union of the occupied cells of a 12 x 12 x 12
/// grid over both meshes' bounds together. Heights count, so a car's
/// bonnet and boot tell front from back where the top-down outline can't.
/// Give surface points (see [`surface_points`]), not bare vertices.
fn volume_iou(orig: &[[f32; 3]], new: &[[f32; 3]]) -> f32 {
    const N: usize = 12;
    let n = N as f32;
    let (Some(a), Some(b)) = (bounds(orig), bounds(new)) else {
        return 0.0;
    };
    let frame = [0, 1, 2, 3, 4, 5].map(|k| {
        if k < 3 {
            a[k].min(b[k])
        } else {
            a[k].max(b[k])
        }
    });
    let cells = |v: &[[f32; 3]]| {
        let mut g = vec![false; N * N * N];
        for p in v {
            let idx = [0, 1, 2].map(|k| {
                let w = (frame[k + 3] - frame[k]).max(1e-3);
                ((p[k] - frame[k]) / w * n).clamp(0.0, n - 1.0) as usize
            });
            g[(idx[2] * N + idx[1]) * N + idx[0]] = true;
        }
        g
    };
    let (a, b) = (cells(orig), cells(new));
    let both = a.iter().zip(&b).filter(|(x, y)| **x && **y).count();
    let any = a.iter().zip(&b).filter(|(x, y)| **x || **y).count();
    if any == 0 {
        0.0
    } else {
        both as f32 / any as f32
    }
}

/// Largest share of the original's height the lowest points may be moved
/// by when no ground measurement says where the replacement belongs,
/// unless the tops then line up too or the replacement stands on its
/// origin: beyond it the replacement may be meant to be partly buried.
pub const MAX_LOWEST_SHIFT_SHARE: f32 = 0.25;
/// Units the lowest points may always be moved by (small clutter floating
/// a hand's width above a table).
pub const MAX_LOWEST_SHIFT: f32 = 32.0;
/// How much better (overlap) a half turn must score than none before a
/// replacement that isn't turned 90 degrees is turned round.
pub const HALF_TURN_MARGIN: f32 = 0.05;

/// Whether a mesh stands on its origin: lowest point between 15% of its
/// height below the origin and 2% above.
fn on_origin(b: [f32; 6]) -> bool {
    let h = b[5] - b[2];
    (-0.15 * h..=0.02 * h).contains(&b[2])
}

/// A measured ground that fits a mesh: inside its lower half, or up to 5%
/// of its height below its lowest point (a mesh resting on a slope).
fn usable(g: Option<&Ground>, b: [f32; 6]) -> Option<&Ground> {
    let h = b[5] - b[2];
    g.filter(|g| g.samples > 0 && (b[2] - 0.05 * h..=b[2] + 0.5 * h).contains(&g.median))
}

/// What `align` is told about a row besides the two meshes.
#[derive(Debug, Clone, Copy, Default)]
pub struct Hints<'a> {
    /// Where the terrain meets the original in its own space.
    pub ground: Option<&'a Ground>,
    /// Where it meets the replacement, over its own game's placements.
    pub candidate_ground: Option<&'a Ground>,
    /// Line the lowest points up whatever the ground says (vehicles: the
    /// wheels touch the road, wherever the terrain under the middle is).
    pub lowest_points: bool,
    /// Turn settled by hand: used instead of the scored choice, and the
    /// row is lined up even when nothing else is off.
    pub yaw: Option<f32>,
}

/// A shift and turn that make the replacement stand where the original
/// does, for one that floats, sinks or is turned 90 degrees. `Err` says
/// why it can't be done (another size or axis, nothing to fix, or a large
/// shift nothing backs). Meshes are (vertices, triangles) as placed.
///
/// - Height: with the original's ground measured (`hints.ground`, terrain
///   under its placements) and the replacement's (its own game's
///   placements, else its origin when it stands on it), the grounds are
///   put together: an original sunk into the terrain by design doesn't
///   sink the replacement, and one meant to be partly buried stays so.
///   A measured ground must fit its mesh (see [`usable`]). Otherwise (and
///   always for `lowest_points`) the lowest points are lined up, up to
///   [`MAX_LOWEST_SHIFT`] units or [`MAX_LOWEST_SHIFT_SHARE`] of the
///   height, or further when the tops then line up within 10% of the
///   height or the replacement stands on its origin.
/// - Turn: a turned replacement gets +90 or -90 degrees, the other a half
///   turn when that fits clearly better ([`HALF_TURN_MARGIN`]); scored by
///   [`volume_iou`] where the replacement will stand.
/// - Footprints are centred when turned or more than
///   [`MAX_CENTRE_OFFSET_SHARE`] apart.
pub fn align(
    orig: (&[[f32; 3]], &[[u32; 3]]),
    new: (&[[f32; 3]], &[[u32; 3]]),
    hints: Hints,
) -> std::result::Result<Alignment, String> {
    let (ob, nb) = match (bounds(orig.0), bounds(new.0)) {
        (Some(o), Some(n)) => (o, n),
        _ => return Err("no vertices".into()),
    };
    if let Some(why) = shape_misfit(ob, nb) {
        return Err(why);
    }
    let turned = turn_misfit(ob, nb).is_some();
    let sinks = bottom_misfit(ob, nb).is_some();
    if !turned && !sinks && hints.yaw.is_none() {
        return Err("it fits already".into());
    }
    let oh = ob[5] - ob[2];
    let nh = nb[5] - nb[2];
    let mut how = Vec::new();
    // Height first: a turn about Z doesn't change it.
    let mut dz = 0.0;
    if sinks {
        let theirs = usable(hints.ground, ob);
        let mine = match usable(hints.candidate_ground, nb) {
            // Never deeper than its own lowest point: a ground measured
            // just below it means it rests on the terrain.
            Some(g) => Some((g.median.max(nb[2]), "its own placements")),
            None => on_origin(nb).then_some((0.0, "its origin")),
        };
        match theirs.zip(mine).filter(|_| !hints.lowest_points) {
            Some((g, (m, from))) => {
                dz = g.median - m;
                how.push(format!(
                    "ground lined up: the original's at {:.1} ({} placements, middle half {:.1} to {:.1}), \
                     the replacement's at {m:.1} (from {from})",
                    g.median, g.samples, g.p25, g.p75
                ));
            }
            None => {
                dz = ob[2] - nb[2];
                let why = if hints.lowest_points {
                    "a vehicle"
                } else if theirs.is_none() {
                    "no usable ground under the original"
                } else {
                    "no usable ground for the replacement"
                };
                // Past the cap only when the two clearly are the same
                // thing around another origin: tops lined up too, or every
                // extent within x1.25 (a paper decal 1.2 units thick).
                let tops = ((nb[5] + dz) - ob[5]).abs() <= (0.1 * oh).max(1.0);
                let ext = |b: [f32; 6], k: usize| (b[k + 3] - b[k]).max(1e-3);
                let alike = (0..3).all(|k| (0.8..=1.25).contains(&(ext(nb, k) / ext(ob, k))));
                if dz.abs() > MAX_LOWEST_SHIFT.max(MAX_LOWEST_SHIFT_SHARE * oh)
                    && !tops
                    && !alike
                    && !on_origin(nb)
                {
                    return Err(format!(
                        "lining up the lowest points would move it {dz:+.0} units ({why}), \
                         more than {:.0}, with the tops apart, the sizes unlike and the \
                         replacement not standing on its origin",
                        MAX_LOWEST_SHIFT.max(MAX_LOWEST_SHIFT_SHARE * oh)
                    ));
                }
                how.push(format!("lowest points lined up ({dz:+.1}; {why})"));
            }
        }
    }
    let step = (oh.max(ob[3] - ob[0]).max(ob[4] - ob[1])) / 24.0;
    let op = surface_points(orig.0, orig.1, step);
    let np = surface_points(new.0, new.1, step.max(nh / 1e4));
    // Where the replacement lands for a given turn: centred on the
    // original's footprint (when turned or far apart) and raised by dz.
    let place = |y: f32| -> ([f32; 3], Vec<[f32; 3]>) {
        let v: Vec<[f32; 3]> = np.iter().map(|p| turn(*p, y)).collect();
        let b = bounds(&v).unwrap_or(nb);
        let c = [
            (ob[0] + ob[3] - b[0] - b[3]) / 2.0,
            (ob[1] + ob[4] - b[1] - b[4]) / 2.0,
        ];
        let size = (ob[3] - ob[0]).max(ob[4] - ob[1]);
        let d = if y != 0.0 || c[0].hypot(c[1]) > MAX_CENTRE_OFFSET_SHARE * size {
            [c[0], c[1], dz]
        } else {
            [0.0, 0.0, dz]
        };
        let moved = v
            .iter()
            .map(|p| [p[0] + d[0], p[1] + d[1], p[2] + d[2]])
            .collect();
        (d, moved)
    };
    let (a, b) = if turned { (90.0, -90.0) } else { (0.0, 180.0) };
    let (sa, sb) = (volume_iou(&op, &place(a).1), volume_iou(&op, &place(b).1));
    let yaw = if let Some(y) = hints.yaw {
        how.push(format!("turned {y:+.0} degrees by hand"));
        y
    } else if turned {
        if sb > sa { b } else { a }
    } else if sb > sa + HALF_TURN_MARGIN {
        b
    } else {
        a
    };
    if hints.yaw.is_none() && (turned || yaw != 0.0) {
        how.push(format!(
            "turned {yaw:+.0} degrees (overlap {:.2} against {:.2} the other way)",
            sa.max(sb),
            sa.min(sb)
        ));
    }
    let (d, _) = place(yaw);
    if d[0].hypot(d[1]) > 0.5 {
        how.push(format!("footprint centred ({:.0} units)", d[0].hypot(d[1])));
    }
    if hints.yaw.is_none() && turned && (sa - sb).abs() < 0.02 {
        how.push("front and back can't be told apart: check which way it faces in game".into());
    }
    Ok(Alignment {
        d,
        yaw,
        how: how.join(", "),
    })
}

/// Vehicles stand on their wheels: their lowest points are lined up
/// rather than their grounds (the terrain under a car's middle says little).
fn is_vehicle(path: &str) -> bool {
    path.contains("/vehicles/")
}

/// How `run` treats replacements.
#[derive(Debug, Clone, Default)]
pub struct Options<'a> {
    /// Let skinned meshes through.
    pub include_skinned: bool,
    /// Keep the original where the replacement would float, sink or be
    /// turned (see [`misfit`]).
    pub fit_check: bool,
    /// With `fit_check`: first try to line the replacement up (see
    /// [`align`]), and keep the original only when that fails.
    pub align: bool,
    /// Where the terrain meets each original, by Fallout 34 mesh path
    /// (`nnv ground`).
    pub ground: Option<&'a BTreeMap<String, Ground>>,
    /// The same for the replacements, measured over their own game's
    /// placements, by candidate mesh path.
    pub candidate_ground: Option<&'a BTreeMap<String, Ground>>,
    /// Facings and keeps settled by hand, by Fallout 34 mesh path.
    pub overrides: Option<&'a BTreeMap<String, Override>>,
}

/// A row settled by hand (`--overrides`): keep the original, or turn the
/// replacement this way.
#[derive(Debug, Clone, Default)]
pub struct Override {
    /// Keep the original.
    pub keep: bool,
    /// Turn about Z in degrees (replaces the automatic choice).
    pub yaw: Option<f32>,
    /// Why, for the report.
    pub note: String,
}

/// Read an overrides CSV: `path,action,note`, where action is `keep` or a
/// turn in degrees (`180`, `-90`, `0`).
pub fn read_overrides(path: &Path) -> Result<BTreeMap<String, Override>> {
    let mut r = csv::Reader::from_path(path).with_context(|| path.display().to_string())?;
    let h = r.headers()?.clone();
    let col = |n: &str| h.iter().position(|x| x.trim().eq_ignore_ascii_case(n));
    let (p, act) = (
        col("path").context("overrides: no path column")?,
        col("action").context("overrides: no action column")?,
    );
    let note = col("note");
    let mut out = BTreeMap::new();
    for row in r.records() {
        let row = row?;
        let action = row.get(act).unwrap_or("").trim();
        let mut o = Override {
            note: note
                .and_then(|i| row.get(i))
                .unwrap_or("")
                .trim()
                .to_string(),
            ..Default::default()
        };
        if action.eq_ignore_ascii_case("keep") {
            o.keep = true;
        } else {
            o.yaw =
                Some(action.parse().with_context(|| {
                    format!("overrides: action `{action}` is not keep or degrees")
                })?);
        }
        out.insert(paths::under_root(row.get(p).unwrap_or(""), "meshes"), o);
    }
    Ok(out)
}

/// Apply every row.
pub fn run(rows: &[Decision], src: &Sources, out: &Path, opts: &Options) -> Vec<Applied> {
    let mut claimed: BTreeSet<String> = BTreeSet::new();
    rows.iter()
        .map(|d| {
            let mut a = Applied {
                path: d.path.clone(),
                decision: d.decision.clone(),
                candidate: d.candidate.clone(),
                ..Default::default()
            };
            if !matches!(d.decision.as_str(), "fo4" | "fo76" | "fanmade") {
                a.status = "skipped".into();
                a.warnings
                    .push(format!("decision `{}` has nothing to apply", d.decision));
                return a;
            }
            match apply_one(d, src, out, opts, &mut claimed, &mut a) {
                Ok(()) => {
                    a.status = if a.written.is_empty() {
                        "skipped".into()
                    } else {
                        "written".into()
                    }
                }
                Err(e) => {
                    a.status = "failed".into();
                    a.warnings.push(format!("{e:#}"));
                }
            }
            a
        })
        .collect()
}

fn apply_one(
    d: &Decision,
    src: &Sources,
    out: &Path,
    opts: &Options,
    claimed: &mut BTreeSet<String>,
    a: &mut Applied,
) -> Result<()> {
    if d.candidate.is_empty() {
        bail!("no candidate path");
    }
    let from: &DataSource = match d.decision.as_str() {
        "fo4" => src.fo4.context("--fo4 not given")?,
        "fo76" => src.fo76_meshes.context("--fo76-meshes not given")?,
        _ => {
            let label = if d.source.starts_with("fanmade") {
                d.source.clone()
            } else {
                bail!("fanmade row without a fanmade source")
            };
            *src.fanmade
                .get(&label)
                .with_context(|| format!("no --fanmade folder for {label}"))?
        }
    };
    let bytes = from
        .read(&d.candidate)
        .with_context(|| format!("{} not in {}", d.candidate, from.label))?;
    let n = nif::Nif::parse(&bytes).with_context(|| format!("parsing {}", d.candidate))?;
    let s = n.summary();
    if s.game != nif::Game::Fo4 {
        bail!(
            "{} is a {:?} mesh, not FO4 format (convert it first)",
            d.candidate,
            s.game
        );
    }
    if s.skinned && !opts.include_skinned {
        a.warnings.push(
            "skinned mesh: skipped (use --include-skinned after checking the skeleton)".into(),
        );
        return Ok(());
    }
    let original = src
        .fo34
        .and_then(|f| f.read(&d.path).ok())
        .and_then(|b| nif::Nif::parse(&b).ok());
    if let Some(old) = original.as_ref().and_then(|n| n.summary().size())
        && let Some(new) = s.size()
    {
        let r = new / old.max(1e-3);
        if !(0.67..=1.5).contains(&r) {
            a.warnings.push(format!(
                "size {new:.0} vs original {old:.0} (x{r:.2}): check placement and scale in game"
            ));
        }
    }
    let mut bytes = bytes;
    // Measured as the game places them: the root's own transform ignored.
    let forced = opts.overrides.and_then(|o| o.get(&d.path));
    if forced.is_some_and(|f| f.keep) {
        a.warnings.push(format!(
            "kept the original: by hand ({})",
            forced.map(|f| f.note.as_str()).unwrap_or("")
        ));
        return Ok(());
    }
    let forced_yaw = forced.and_then(|f| f.yaw);
    if opts.fit_check
        && let Some(o) = original
            .as_ref()
            .and_then(collision::placed_vertex_bounds_in_game)
        && let Some(nb) = collision::placed_vertex_bounds_in_game(&n)
        && let Some(why) = misfit(o, nb).or_else(|| {
            forced_yaw.map(|y| format!("faces another way (set by hand: {y:+.0} degrees)"))
        })
    {
        let fixed = if !opts.align {
            Err("lining up is off".to_string())
        } else {
            let hints = Hints {
                ground: opts.ground.and_then(|g| g.get(&d.path)),
                candidate_ground: opts.candidate_ground.and_then(|g| g.get(&d.candidate)),
                lowest_points: is_vehicle(&d.path),
                yaw: forced_yaw,
            };
            original
                .as_ref()
                .filter(|_| !d.path.contains("/sky/"))
                .and_then(collision::placed_mesh_in_game)
                .zip(collision::placed_mesh_in_game(&n))
                .ok_or_else(|| "a transform can't be read".to_string())
                .and_then(|(o, m)| align((&o.0, &o.1), (&m.0, &m.1), hints))
                .and_then(|al| {
                    let mut m = n.clone();
                    let (sn, cs) = al.yaw.to_radians().sin_cos();
                    let r = [cs, -sn, 0.0, sn, cs, 0.0, 0.0, 0.0, 1.0];
                    collision::wrap_children(&mut m, al.d, r).map_err(|e| reason(&e))?;
                    let mb = collision::placed_vertex_bounds_in_game(&m)
                        .ok_or_else(|| "no bounds after lining up".to_string())?;
                    let turned = if forced_yaw.is_some() {
                        None
                    } else {
                        turn_misfit(o, mb)
                    };
                    match shape_misfit(o, mb).or(turned) {
                        Some(still) => Err(format!("after lining up: {still}")),
                        None => Ok((m, al)),
                    }
                })
        };
        let (m, al) = match fixed {
            Ok(x) => x,
            Err(no) => {
                a.warnings
                    .push(format!("kept the original: {why} (not lined up: {no})"));
                return Ok(());
            }
        };
        a.warnings.push(format!(
            "lined up ({why}): {}; walk around it in game",
            al.how
        ));
        bytes = m.to_bytes();
    }
    let s = n.summary();
    if s.has_collision {
        a.warnings
            .push("has collision from the replacement; the original's collision is gone".into());
    } else {
        // FO76 ports come out of Mesh Converter without collision. Reuse the
        // original's when it is the same size.
        // Vertex bounds see through rotated parts (a turned replacement);
        // bounding spheres are the fallback. Both go through the node
        // transforms: shapes under a moved node are compared where drawn.
        let m = nif::Nif::parse(&bytes)?;
        let sizes = original.as_ref().and_then(|o| {
            collision::placed_vertex_bounds(o)
                .zip(collision::placed_vertex_bounds(&m))
                .or_else(|| collision::placed_bounds(o).zip(collision::placed_bounds(&m)))
                .and_then(|(o, n)| fit(o, n))
        });
        let msg = match original.as_ref().map(collision::take) {
            None => "no collision in the replacement".to_string(),
            Some(Ok(None)) => "no collision (the original has none either)".to_string(),
            Some(Err(e)) => {
                format!(
                    "no collision in the replacement; the original's can't be reused: {}",
                    reason(&e)
                )
            }
            Some(Ok(Some(c))) => match sizes {
                Some((_, off)) if off > 0.25 => format!(
                    "no collision in the replacement; the original's is not reused because the \
                     two sit differently around their origin (centres {:.0}% of the size apart)",
                    off * 100.0
                ),
                Some((r, _)) if (0.8..=1.25).contains(&r) => {
                    let mut n = nif::Nif::parse(&bytes)?;
                    match collision::give(&mut n, &c) {
                        Ok(()) => {
                            bytes = n.to_bytes();
                            "collision copied from the original: walk into it in the test cell"
                                .to_string()
                        }
                        Err(e) => format!(
                            "no collision in the replacement; the original's can't be added: {}",
                            reason(&e)
                        ),
                    }
                }
                Some((r, _)) => format!(
                    "no collision in the replacement; the original's is not reused because the sizes differ (x{r:.2})"
                ),
                None => "no collision in the replacement; the original's is not reused because \
                         the sizes are unknown (rotated parts, or no bounds)"
                    .to_string(),
            },
        };
        a.warnings.push(msg);
    }
    if let Some(o) = original.as_ref() {
        let mut m = nif::Nif::parse(&bytes)?;
        match collision::carry_markers(o, &mut m) {
            Ok(0) => {}
            Ok(k) => {
                bytes = m.to_bytes();
                a.warnings.push(format!(
                    "{k} furniture marker set(s) copied from the original (Fallout 4 \
                     takes seats from the FURN record, which Fallout 34's lack, so this \
                     likely changes nothing in game)"
                ));
            }
            Err(e) => a.warnings.push(format!(
                "the original's furniture markers can't be copied: {}",
                reason(&e)
            )),
        }
    }
    write(out, &d.path, &bytes)?;
    a.written.push(d.path.clone());

    if d.decision == "fanmade" {
        // Copy what the mesh references that the fan-made folder has.
        let mut wanted: BTreeSet<String> = s
            .textures
            .iter()
            .map(|t| paths::under_root(t, "textures"))
            .collect();
        for m in &s.materials {
            let mp = paths::under_root(m, "materials");
            if let Ok(mb) = from.read(&mp) {
                if claimed.insert(mp.clone()) {
                    write(out, &mp, &mb)?;
                    a.written.push(mp.clone());
                }
                if let Ok(mat) = Material::parse(&mb) {
                    wanted.extend(
                        mat.textures()
                            .into_iter()
                            .map(|(_, t)| paths::under_root(t, "textures")),
                    );
                }
            } else if !in_game(src, &mp) {
                // Neither the mod nor the game has it: the mesh renders with
                // a missing material (usually untextured or purple).
                a.warnings.push(format!("missing material {mp}"));
            }
        }
        for t in wanted {
            if t == "textures" || t.is_empty() {
                continue;
            }
            match from.read(&t) {
                Ok(tb) => {
                    if claimed.insert(t.clone()) {
                        write(out, &t, &tb)?;
                        a.written.push(t);
                    }
                }
                Err(_) => {
                    if !in_game(src, &t) {
                        a.warnings.push(format!("missing texture {t}"));
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::tempdir;
    use nnv_formats::bgsm::Bgsm;
    use nnv_formats::fixtures;

    fn put(root: &Path, rel: &str, bytes: &[u8]) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    }

    #[test]
    fn fanmade_mesh_brings_its_material_and_textures_but_not_the_plugin() {
        let dir = tempdir();
        let fan = dir.join("fan");
        put(&fan, "meshes/ncr/can01.nif", &fixtures::fo4_mesh());
        let mut m = Bgsm::new(2);
        m.diffuse_texture = "Clutter\\Can01_d.dds".into();
        m.smooth_spec_texture = "Clutter\\Can01_s.dds".into();
        put(
            &fan,
            "materials/clutter/can01.bgsm",
            &Material::Bgsm(Box::new(m)).to_bytes(),
        );
        for t in ["can01_d", "can01_n", "can01_s"] {
            put(&fan, &format!("textures/clutter/{t}.dds"), b"dds stand-in");
        }
        put(&fan, "NCR.esp", b"TES4");
        let fan_src = DataSource::open("fanmade:98945", &fan, true).unwrap();
        let rows = vec![
            Decision {
                path: "meshes/fallout34/ncr/can01.nif".into(),
                decision: "fanmade".into(),
                source: "fanmade:98945".into(),
                candidate: "meshes/ncr/can01.nif".into(),
            },
            Decision {
                path: "meshes/fallout34/strip/sign.nif".into(),
                decision: "find_fanmade".into(),
                source: String::new(),
                candidate: String::new(),
            },
        ];
        let out = dir.join("mod");
        let src = Sources {
            fo34: None,
            fo4: None,
            fo76_meshes: None,
            fanmade: [("fanmade:98945".to_string(), &fan_src)].into(),
        };
        let done = run(
            &rows,
            &src,
            &out,
            &Options {
                fit_check: true,
                ..Default::default()
            },
        );
        assert_eq!(done[0].status, "written", "{:?}", done[0]);
        let mut w = done[0].written.clone();
        w.sort();
        assert_eq!(
            w,
            [
                "materials/clutter/can01.bgsm",
                "meshes/fallout34/ncr/can01.nif",
                "textures/clutter/can01_d.dds",
                "textures/clutter/can01_n.dds",
                "textures/clutter/can01_s.dds"
            ]
        );
        assert_eq!(
            std::fs::read(out.join("meshes/fallout34/ncr/can01.nif")).unwrap(),
            fixtures::fo4_mesh()
        );
        assert!(!out.join("ncr.esp").exists() && !out.join("NCR.esp").exists());
        assert_eq!(done[1].status, "skipped");
        assert!(
            !done[0]
                .warnings
                .iter()
                .any(|w| w.contains("missing material")),
            "{:?}",
            done[0].warnings
        );

        // Without the material in the fan-made folder or FO4, say so.
        std::fs::remove_file(fan.join("materials/clutter/can01.bgsm")).unwrap();
        let fan_src = DataSource::open("fanmade:98945", &fan, true).unwrap();
        let src = Sources {
            fanmade: [("fanmade:98945".to_string(), &fan_src)].into(),
            ..src
        };
        let done = run(
            &rows[..1],
            &src,
            &dir.join("mod2"),
            &Options {
                fit_check: true,
                ..Default::default()
            },
        );
        assert!(
            done[0]
                .warnings
                .iter()
                .any(|w| w == "missing material materials/clutter/can01.bgsm"),
            "{:?}",
            done[0].warnings
        );
    }

    #[test]
    fn misfits_are_floating_sinking_or_turned() {
        let orig = [-50.0, -20.0, 0.0, 50.0, 20.0, 100.0];
        // Same box, 5 units up: fine.
        assert_eq!(misfit(orig, [-50.0, -20.0, 5.0, 50.0, 20.0, 105.0]), None);
        let up = misfit(orig, [-50.0, -20.0, 40.0, 50.0, 20.0, 140.0]).unwrap();
        assert!(
            up.contains("40 units higher") && up.contains("--dz -40.0"),
            "{up}"
        );
        let down = misfit(orig, [-50.0, -20.0, -30.0, 50.0, 20.0, 70.0]).unwrap();
        assert!(down.contains("sink"), "{down}");
        // A tall tower may be off by 10% of its height.
        let tower = [-10.0, -10.0, 0.0, 10.0, 10.0, 1000.0];
        assert_eq!(
            misfit(tower, [-10.0, -10.0, 60.0, 10.0, 10.0, 1060.0]),
            None
        );
        // Long side along Y instead of X.
        let turned = misfit(orig, [-20.0, -50.0, 0.0, 20.0, 50.0, 100.0]).unwrap();
        assert!(turned.contains("turned 90"), "{turned}");
        // Another object altogether: 3.6x smaller.
        let small = misfit(orig, [-14.0, -5.0, 0.0, 14.0, 5.0, 28.0]).unwrap();
        assert!(small.contains("size"), "{small}");
        // Standing on edge against lying flat (a suitcase).
        let case = [-20.0, -8.0, 0.0, 20.0, 8.0, 42.0];
        let flat = misfit(case, [-25.0, -15.0, 0.0, 25.0, 15.0, 19.8]).unwrap();
        assert!(flat.contains("lies flat"), "{flat}");
        // Square footprints can't be told apart.
        let sq = [-10.0, -10.0, 0.0, 10.0, 10.0, 10.0];
        assert_eq!(misfit(sq, [-11.0, -10.0, 0.0, 11.0, 10.0, 10.0]), None);
    }

    fn boxy(lo: [f32; 3], hi: [f32; 3]) -> Vec<[f32; 3]> {
        let mut v = Vec::new();
        for i in 0..=4 {
            for j in 0..=4 {
                for k in 0..=4 {
                    let f = |a: f32, b: f32, t: i32| a + (b - a) * t as f32 / 4.0;
                    v.push([f(lo[0], hi[0], i), f(lo[1], hi[1], j), f(lo[2], hi[2], k)]);
                }
            }
        }
        v
    }

    fn al(
        o: &[[f32; 3]],
        n: &[[f32; 3]],
        ground: Option<&Ground>,
        candidate_ground: Option<&Ground>,
    ) -> std::result::Result<Alignment, String> {
        let hints = Hints {
            ground,
            candidate_ground,
            lowest_points: false,
            yaw: None,
        };
        align((o, &[]), (n, &[]), hints)
    }

    fn at(median: f32) -> Ground {
        Ground {
            samples: 12,
            skipped: 1,
            median,
            p25: median - 2.0,
            p75: median + 2.0,
        }
    }

    #[test]
    fn sunk_replacements_stand_on_the_ground_under_the_original() {
        // The water tower: NV's is centred on its origin with footings
        // 291 below the terrain; FO4's stands on its origin.
        let nv = boxy([-300.0, -300.0, -1009.5], [300.0, 300.0, 1009.5]);
        let fo4 = boxy([-280.0, -280.0, -57.3], [280.0, 280.0, 2011.0]);
        let g = at(-718.0);
        let a = al(&nv, &fo4, Some(&g), None).unwrap();
        assert_eq!((a.d, a.yaw), ([0.0, 0.0, -718.0], 0.0), "{a:?}");
        assert!(a.how.contains("from its origin"), "{}", a.how);
        // Measured over FO4's own placements: 40 units of it are meant to
        // be under the terrain.
        let a = al(&nv, &fo4, Some(&g), Some(&at(40.0))).unwrap();
        assert_eq!(a.d, [0.0, 0.0, -758.0], "{a:?}");
        assert!(a.how.contains("its own placements"), "{}", a.how);
        // FO4's own ground off its lower half (a bucket mostly placed on
        // furniture, rubble measured where the heightmap is above the
        // street): not believed; its origin is used.
        let a = al(&nv, &fo4, Some(&g), Some(&at(1500.0))).unwrap();
        assert_eq!(a.d[2], -718.0, "{a:?}");
        // The original's ground a hair below its lowest point (a car on a
        // slope): still used.
        let low = at(-1012.0);
        assert_eq!(al(&nv, &fo4, Some(&low), None).unwrap().d[2], -1012.0);
        // No terrain data, but the replacement stands on its origin: the
        // lowest points, however far.
        let a = al(&nv, &fo4, None, None).unwrap();
        assert!((a.d[2] + 952.2).abs() < 1e-3, "{a:?}");
        assert!(
            a.how.contains("no usable ground under the original"),
            "{}",
            a.how
        );
        // Neither on its origin nor measured, 590 units off, tops apart:
        // too far.
        let hung = boxy([-280.0, -280.0, -1600.0], [280.0, 280.0, 1200.0]);
        let e = al(&nv, &hung, None, None).unwrap_err();
        assert!(e.contains("more than 505"), "{e}");
        // ... unless the tops line up too (a same-height mesh around
        // another origin).
        let same = boxy([-280.0, -280.0, -1500.0], [280.0, 280.0, 519.0]);
        assert!((al(&nv, &same, None, None).unwrap().d[2] - 490.5).abs() < 1e-3);
        // A vehicle: lowest points whatever the ground says.
        let hints = Hints {
            ground: Some(&g),
            candidate_ground: None,
            lowest_points: true,
            yaw: None,
        };
        let a = align((&nv, &[]), (&fo4, &[]), hints).unwrap();
        assert!((a.d[2] + 952.2).abs() < 1e-3, "{a:?}");
        // Already fits: nothing to do. Another size: can't be fixed.
        assert!(al(&nv, &nv, Some(&g), None).is_err());
        assert!(al(&nv, &boxy([-30.0; 3], [30.0; 3]), Some(&g), None).is_err());
    }

    #[test]
    fn turned_replacements_are_turned_back_the_way_they_fit() {
        // An L-shaped footprint: a long bar along X with a foot at +X, +Y.
        let mut orig = boxy([-100.0, -20.0, 0.0], [100.0, 20.0, 50.0]);
        orig.extend(boxy([60.0, 20.0, 0.0], [100.0, 60.0, 50.0]));
        // The replacement is the same thing turned -90 degrees, and set
        // off to one side by 30 units.
        let new: Vec<[f32; 3]> = orig
            .iter()
            .map(|p| {
                let t = turn(*p, -90.0);
                [t[0] + 30.0, t[1], t[2]]
            })
            .collect();
        let a = al(&orig, &new, None, None).unwrap();
        assert_eq!(a.yaw, 90.0, "{a:?}");
        assert!(!a.how.contains("front and back"), "{}", a.how);
        let back: Vec<[f32; 3]> = new
            .iter()
            .map(|p| {
                let t = turn(*p, a.yaw);
                [t[0] + a.d[0], t[1] + a.d[1], t[2] + a.d[2]]
            })
            .collect();
        let (ob, bb) = (bounds(&orig).unwrap(), bounds(&back).unwrap());
        for k in 0..6 {
            assert!((ob[k] - bb[k]).abs() < 1e-3, "{ob:?} {bb:?}");
        }
        // Turned +90 instead: -90 fixes it.
        let new: Vec<[f32; 3]> = orig.iter().map(|p| turn(*p, 90.0)).collect();
        assert_eq!(al(&orig, &new, None, None).unwrap().yaw, -90.0);
        // A plain bar can't tell +90 from -90: said so.
        let bar = boxy([-100.0, -20.0, 0.0], [100.0, 20.0, 50.0]);
        let a = al(
            &bar,
            &boxy([-20.0, -100.0, 0.0], [20.0, 100.0, 50.0]),
            None,
            None,
        )
        .unwrap();
        assert!(a.how.contains("front and back"), "{}", a.how);
        // A car: same outline both ways, but the cabin sits towards the
        // back (-X). Turned +90, the cabin is at -Y; heights tell.
        let mut car = boxy([-100.0, -20.0, 0.0], [100.0, 20.0, 20.0]);
        car.extend(boxy([-80.0, -20.0, 20.0], [0.0, 20.0, 50.0]));
        let new: Vec<[f32; 3]> = car.iter().map(|p| turn(*p, 90.0)).collect();
        let a = al(&car, &new, None, None).unwrap();
        assert_eq!(a.yaw, -90.0, "{a:?}");
        assert!(!a.how.contains("front and back"), "{}", a.how);
        // Floating and facing the wall: turned round as well.
        let lifted: Vec<[f32; 3]> = car
            .iter()
            .map(|p| {
                let t = turn(*p, 180.0);
                [t[0], t[1], t[2] + 40.0]
            })
            .collect();
        let a = al(&car, &lifted, None, None).unwrap();
        assert_eq!((a.yaw, a.d[2]), (180.0, -40.0), "{a:?}");
        // A symmetric box floating: no half turn.
        let up: Vec<[f32; 3]> = bar.iter().map(|p| [p[0], p[1], p[2] + 40.0]).collect();
        assert_eq!(al(&bar, &up, None, None).unwrap().yaw, 0.0);
    }

    #[test]
    fn hand_settled_rows_and_thin_decals() {
        // A desk that fits but faces backwards: turned by hand.
        let desk = boxy([-30.0, -20.0, 0.0], [30.0, 20.0, 40.0]);
        let hints = Hints {
            yaw: Some(180.0),
            ..Default::default()
        };
        let a = align((&desk, &[]), (&desk, &[]), hints).unwrap();
        assert_eq!((a.yaw, a.d), (180.0, [0.0; 3]), "{a:?}");
        assert!(a.how.contains("by hand"), "{}", a.how);
        // A paper decal 1.2 thick around a centre origin against one on
        // its own origin 40 units off: too far for the share, but the
        // same size every way.
        let paper = boxy([-20.0, -20.0, -40.6], [20.0, 20.0, -39.4]);
        let other = boxy([-21.0, -19.0, 0.0], [21.0, 19.0, 1.3]);
        let a = al(&paper, &other, None, None).unwrap();
        assert!((a.d[2] + 40.6).abs() < 1e-3, "{a:?}");
        // A replacement's own ground measured just under its lowest point:
        // it rests on the terrain, not sunk below it.
        let nv = boxy([-300.0, -300.0, -1009.5], [300.0, 300.0, 1009.5]);
        let fo4 = boxy([-280.0, -280.0, -57.3], [280.0, 280.0, 2011.0]);
        let a = al(&nv, &fo4, Some(&at(-718.0)), Some(&at(-90.0))).unwrap();
        assert!((a.d[2] + 718.0 - 57.3).abs() < 1e-3, "{a:?}");
    }

    #[test]
    fn overrides_are_read_from_csv() {
        let dir = tempdir();
        let p = dir.join("o.csv");
        std::fs::write(
            &p,
            "path,action,note\nmeshes/a/Desk01.nif,180,lid slope\nb/trashbin01.nif,keep,wrong object\n",
        )
        .unwrap();
        let o = read_overrides(&p).unwrap();
        assert_eq!(o["meshes/a/desk01.nif"].yaw, Some(180.0));
        assert!(o["meshes/b/trashbin01.nif"].keep);
        std::fs::write(&p, "path,action\nx.nif,sideways\n").unwrap();
        assert!(read_overrides(&p).is_err());
    }

    #[test]
    fn surface_points_cover_large_faces() {
        let v = [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0]];
        let p = surface_points(&v, &[[0, 1, 2]], 10.0);
        // Longest edge 141 at 10 apart: 15 steps, a 16-row triangle grid.
        assert_eq!(p.len(), 3 + 16 * 17 / 2);
        assert!(
            p.iter()
                .all(|q| q[0] >= 0.0 && q[1] >= 0.0 && q[0] + q[1] <= 100.0 + 1e-3)
        );
        assert_eq!(surface_points(&v, &[[0, 1, 2]], 1000.0).len(), 3);
    }

    /// A replacement modelled 20 units up is written lined up: under a new
    /// node, its lowest point where the original's is.
    #[test]
    fn apply_lines_up_a_floating_replacement() {
        let Some(dir) = std::env::var_os("NNV_REAL_SAMPLES") else {
            eprintln!("NNV_REAL_SAMPLES not set: skipped");
            return;
        };
        let orig = std::fs::read(Path::new(&dir).join("tests_tests_FO4_AlarmClock.nif")).unwrap();
        let mut high = nif::Nif::parse(&orig).unwrap();
        let before = collision::placed_vertex_bounds(&high).unwrap();
        collision::shift_children(&mut high, [0.0, 0.0, 20.0]).unwrap();
        let dir = tempdir();
        put(&dir.join("fo34"), "meshes/can01.nif", &orig);
        put(&dir.join("fo4"), "meshes/can01.nif", &high.to_bytes());
        let fo34 = DataSource::open("fo34", &dir.join("fo34"), true).unwrap();
        let fo4 = DataSource::open("fo4", &dir.join("fo4"), true).unwrap();
        let rows = vec![Decision {
            path: "meshes/can01.nif".into(),
            decision: "fo4".into(),
            source: "fo4".into(),
            candidate: "meshes/can01.nif".into(),
        }];
        let src = Sources {
            fo34: Some(&fo34),
            fo4: Some(&fo4),
            fo76_meshes: None,
            fanmade: BTreeMap::new(),
        };
        let kept = run(
            &rows,
            &src,
            &dir.join("out1"),
            &Options {
                fit_check: true,
                ..Default::default()
            },
        );
        assert_eq!(kept[0].status, "skipped", "{:?}", kept[0]);
        let out = dir.join("out2");
        let done = run(
            &rows,
            &src,
            &out,
            &Options {
                fit_check: true,
                align: true,
                ..Default::default()
            },
        );
        assert_eq!(done[0].status, "written", "{:?}", done[0]);
        assert!(
            done[0].warnings.iter().any(|w| w.starts_with("lined up")),
            "{:?}",
            done[0].warnings
        );
        let got = nif::Nif::parse(&std::fs::read(out.join("meshes/can01.nif")).unwrap()).unwrap();
        let b = collision::placed_vertex_bounds(&got).unwrap();
        assert!((b[2] - before[2]).abs() < 1e-3, "{b:?} {before:?}");
        assert!(got.strings.iter().any(|s| s == "NNVAlign"));
    }

    #[test]
    fn refuses_meshes_that_are_not_fo4_format() {
        let dir = tempdir();
        put(&dir, "meshes/a.nif", &fixtures::fnv_mesh());
        let s = DataSource::open("fo4", &dir, true).unwrap();
        let rows = vec![Decision {
            path: "meshes/x.nif".into(),
            decision: "fo4".into(),
            source: "fo4".into(),
            candidate: "meshes/a.nif".into(),
        }];
        let src = Sources {
            fo34: None,
            fo4: Some(&s),
            fo76_meshes: None,
            fanmade: BTreeMap::new(),
        };
        let done = run(
            &rows,
            &src,
            &dir.join("out"),
            &Options {
                fit_check: true,
                ..Default::default()
            },
        );
        assert_eq!(done[0].status, "failed");
        assert!(
            done[0].warnings[0].contains("not FO4 format"),
            "{:?}",
            done[0]
        );
    }

    /// A FO76 port without collision takes the FO34 original's, which is
    /// the same size; one of another size does not.
    #[test]
    fn ports_without_collision_reuse_the_originals() {
        let dir = tempdir();
        let c = collision::Collision {
            flags: 0x80,
            body_id: 0,
            data_type: "bhkPhysicsSystem".into(),
            data: vec![4, 0, 0, 0, 1, 2, 3, 4],
            bsx: Some(0xC2),
        };
        let mut orig = nif::Nif::parse(&fixtures::fo4_mesh()).unwrap();
        collision::give(&mut orig, &c).unwrap();
        put(&dir.join("fo34"), "meshes/can01.nif", &orig.to_bytes());
        put(&dir.join("fo76"), "meshes/can01.nif", &fixtures::fo4_mesh());
        let fo34 = DataSource::open("fo34", &dir.join("fo34"), true).unwrap();
        let fo76 = DataSource::open("fo76", &dir.join("fo76"), true).unwrap();
        let rows = vec![Decision {
            path: "meshes/can01.nif".into(),
            decision: "fo76".into(),
            source: "fo76".into(),
            candidate: "meshes/can01.nif".into(),
        }];
        let src = Sources {
            fo34: Some(&fo34),
            fo4: None,
            fo76_meshes: Some(&fo76),
            fanmade: BTreeMap::new(),
        };
        let out = dir.join("out");
        let done = run(
            &rows,
            &src,
            &out,
            &Options {
                fit_check: true,
                ..Default::default()
            },
        );
        assert_eq!(done[0].status, "written", "{:?}", done[0]);
        assert!(
            done[0]
                .warnings
                .iter()
                .any(|w| w.starts_with("collision copied from the original")),
            "{:?}",
            done[0].warnings
        );
        let got = nif::Nif::parse(&std::fs::read(out.join("meshes/can01.nif")).unwrap()).unwrap();
        assert_eq!(collision::take(&got).unwrap(), Some(c));

        // The same can, modelled 20 units higher above its origin: the
        // original's collision would float below it.
        let mut high = nif::Nif::parse(&fixtures::fo4_mesh()).unwrap();
        high.blocks[1][80..84].copy_from_slice(&30f32.to_le_bytes());
        put(&dir.join("fo76"), "meshes/can01.nif", &high.to_bytes());
        let fo76 = DataSource::open("fo76", &dir.join("fo76"), true).unwrap();
        let src = Sources {
            fo76_meshes: Some(&fo76),
            ..src
        };
        let out = dir.join("out2");
        let done = run(
            &rows,
            &src,
            &out,
            &Options {
                fit_check: true,
                ..Default::default()
            },
        );
        assert!(
            done[0]
                .warnings
                .iter()
                .any(|w| w.contains("sit differently around their origin")),
            "{:?}",
            done[0].warnings
        );
        let got = nif::Nif::parse(&std::fs::read(out.join("meshes/can01.nif")).unwrap()).unwrap();
        assert_eq!(collision::take(&got).unwrap(), None);

        // Same local bounds, but the shape itself is moved 20 units up:
        // compared where it is drawn, it doesn't fit either.
        let mut moved = nif::Nif::parse(&fixtures::fo4_mesh()).unwrap();
        moved.blocks[1][24..28].copy_from_slice(&20f32.to_le_bytes());
        assert_eq!(moved.summary().bounds, orig.summary().bounds);
        put(&dir.join("fo76"), "meshes/can01.nif", &moved.to_bytes());
        let fo76 = DataSource::open("fo76", &dir.join("fo76"), true).unwrap();
        let src = Sources {
            fo76_meshes: Some(&fo76),
            ..src
        };
        let done = run(
            &rows,
            &src,
            &dir.join("out3"),
            &Options {
                fit_check: true,
                ..Default::default()
            },
        );
        assert!(
            done[0]
                .warnings
                .iter()
                .any(|w| w.contains("sit differently around their origin")),
            "{:?}",
            done[0].warnings
        );
    }
}
