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
    let dz = new[2] - orig[2];
    let height = orig[5] - orig[2];
    if dz.abs() > MAX_BOTTOM_OFFSET.max(MAX_BOTTOM_OFFSET_SHARE * height) {
        return Some(format!(
            "replacement's lowest point sits {:.0} units {} than the original's: it would {} \
             (line it up with `nnv nif shift --dz {:.1}` and apply it by hand)",
            dz.abs(),
            if dz > 0.0 { "higher" } else { "lower" },
            if dz > 0.0 { "float" } else { "sink" },
            -dz
        ));
    }
    let long_x = |b: [f32; 6]| {
        let (x, y) = (b[3] - b[0], b[4] - b[1]);
        if x.min(y) <= 0.0 || x.max(y) / x.min(y) < YAW_ASPECT {
            None
        } else {
            Some(x > y)
        }
    };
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

/// Apply every row. `include_skinned` allows skinned meshes through;
/// `fit_check` keeps the original where the replacement would float, sink
/// or be turned (see [`misfit`]).
pub fn run(
    rows: &[Decision],
    src: &Sources,
    out: &Path,
    include_skinned: bool,
    fit_check: bool,
) -> Vec<Applied> {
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
            match apply_one(
                d,
                src,
                out,
                include_skinned,
                fit_check,
                &mut claimed,
                &mut a,
            ) {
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
    include_skinned: bool,
    fit_check: bool,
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
    if s.skinned && !include_skinned {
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
    if fit_check
        && let Some(o) = original.as_ref().and_then(collision::placed_vertex_bounds)
        && let Some(nb) = collision::placed_vertex_bounds(&n)
        && let Some(why) = misfit(o, nb)
    {
        a.warnings.push(format!("kept the original: {why}"));
        return Ok(());
    }
    let mut bytes = bytes;
    if s.has_collision {
        a.warnings
            .push("has collision from the replacement; the original's collision is gone".into());
    } else {
        // FO76 ports come out of Mesh Converter without collision. Reuse the
        // original's when it is the same size.
        let msg = match original.as_ref().map(collision::take) {
            None => "no collision in the replacement".to_string(),
            Some(Ok(None)) => "no collision (the original has none either)".to_string(),
            Some(Err(e)) => {
                format!(
                    "no collision in the replacement; the original's can't be reused: {}",
                    reason(&e)
                )
            }
            // Bounds through the node transforms: shapes under a moved
            // node must be compared where they are drawn.
            Some(Ok(Some(c))) => match original
                .as_ref()
                .and_then(collision::placed_bounds)
                .zip(collision::placed_bounds(&nif::Nif::parse(&bytes)?))
                .and_then(|(o, n)| fit(o, n))
            {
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
        let done = run(&rows, &src, &out, false, true);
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
        let done = run(&rows[..1], &src, &dir.join("mod2"), false, true);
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
        let done = run(&rows, &src, &dir.join("out"), false, true);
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
        let done = run(&rows, &src, &out, false, true);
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
        let done = run(&rows, &src, &out, false, true);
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
        let done = run(&rows, &src, &dir.join("out3"), false, true);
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
