//! Fit convert76's specular and gloss mapping on assets that Fallout 4 and
//! Fallout 76 both ship.
//!
//! Fallout 76 kept many Fallout 4 assets under the same paths (the same
//! geometry and UV layout, re-authored for physically based shading). For
//! each material path present in both games this reads, per texel:
//! - Fallout 76: F0 luminance from `_r` (read as convert76 reads it,
//!   `convert76::f0_image`) and smoothness from `_l`
//!   red x the material's smoothness;
//! - Fallout 4: specular = `_s` red x `specular_mult` and gloss = `_s` green
//!   x `smoothness` (assumed: the BGSM scalars multiply the map channels;
//!   not checked against the shader).
//!
//! Texels are paired by position (both maps resized to one size), so a
//! pair only helps when the two textures share a layout. Each pair's
//! correlation is reported, and only pairs that correlate positively feed
//! the fit. The fit is a monotone table per quantity: binned medians made
//! non-decreasing (pool-adjacent-violators). convert76 reads it with
//! `--calibration`.

use crate::classify;
use crate::profile;
use crate::vfs::DataSource;
use nnv_formats::bgsm::{Bgsm, Material};
use nnv_formats::dds::{self, Image};
use nnv_formats::paths;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Texels per side after resizing both maps.
pub const SIDE: u32 = 64;
/// Bins per table.
pub const BINS: usize = 20;
/// Default for the materials a bin needs before it counts (texel counts
/// alone let one big flat material make a bin).
pub const MIN_MATERIALS_PER_BIN: usize = 3;

/// A monotone lookup table: `x` ascending, `y` non-decreasing.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Table {
    /// Bin centres.
    pub x: Vec<f32>,
    /// Value at each centre.
    pub y: Vec<f32>,
    /// Texels behind each point.
    pub n: Vec<u64>,
}

impl Table {
    /// Linear interpolation, clamped at the ends. `None` when empty.
    pub fn at(&self, v: f32) -> Option<f32> {
        let (x, y) = (&self.x, &self.y);
        if x.is_empty() {
            return None;
        }
        if v <= x[0] {
            return Some(y[0]);
        }
        for i in 1..x.len() {
            if v <= x[i] {
                let t = (v - x[i - 1]) / (x[i] - x[i - 1]).max(1e-9);
                return Some(y[i - 1] + t * (y[i] - y[i - 1]));
            }
        }
        y.last().copied()
    }
}

/// What `calibrate76` writes.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Calibration {
    /// FO4 gloss (0..1) for FO76 smoothness (0..1).
    pub gloss: Table,
    /// FO4 specular level (0..1, may exceed 1 where FO4 uses a multiplier
    /// above 1; convert76 clamps) for FO76 F0 luminance (linear, 0..1).
    pub spec: Table,
    /// Pairs found / used / skipped, and per-pair details.
    pub pairs_found: usize,
    /// Pairs whose texels went into the fit.
    pub pairs_used: usize,
    /// Per-pair rows.
    pub pairs: Vec<PairReport>,
}

/// One material pair.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PairReport {
    /// Material path (same in both games).
    pub material: String,
    /// Material class (classify::material_class).
    pub class: String,
    /// FO4 specular_mult and smoothness.
    pub fo4_spec_mult: f32,
    /// FO4 smoothness scalar.
    pub fo4_smoothness: f32,
    /// FO76 smoothness scalar.
    pub fo76_smoothness: f32,
    /// Pearson correlation of FO76 smoothness vs FO4 gloss.
    pub gloss_corr: Option<f32>,
    /// Pearson correlation of FO76 F0 vs FO4 specular.
    pub spec_corr: Option<f32>,
    /// Medians.
    pub fo76_smooth_median: f32,
    /// Median FO4 gloss.
    pub fo4_gloss_median: f32,
    /// Median FO76 F0 luminance.
    pub fo76_f0_median: f32,
    /// Median FO4 specular.
    pub fo4_spec_median: f32,
    /// Diffuse luminance FO4 / FO76 (medians, linear), when both exist.
    pub diffuse_ratio: Option<f32>,
    /// Whether its gloss texels went into the gloss fit.
    pub gloss_used: bool,
    /// Whether its specular texels went into the specular fit.
    pub spec_used: bool,
    /// Why one quantity of the pair was left out.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// Why the pair was not used, if it wasn't.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
}

/// Texel samples from one pair.
#[derive(Debug, Clone, Default)]
pub struct Samples {
    /// (FO76 smoothness, FO4 gloss).
    pub gloss: Vec<(f32, f32)>,
    /// (FO76 F0 luminance, FO4 specular).
    pub spec: Vec<(f32, f32)>,
}

fn lum(p: [u8; 4], srgb: bool) -> f32 {
    let c = |v: u8| {
        let f = v as f32 / 255.0;
        if srgb { dds::srgb_to_linear(f) } else { f }
    };
    0.2126 * c(p[0]) + 0.7152 * c(p[1]) + 0.0722 * c(p[2])
}

fn pearson(v: &[(f32, f32)]) -> Option<f32> {
    let n = v.len() as f64;
    if n < 16.0 {
        return None;
    }
    let (mx, my) = v.iter().fold((0.0, 0.0), |(a, b), &(x, y)| {
        (a + x as f64 / n, b + y as f64 / n)
    });
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for &(x, y) in v {
        let (dx, dy) = (x as f64 - mx, y as f64 - my);
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    if sxx < 1e-9 || syy < 1e-9 {
        return None;
    }
    Some((sxy / (sxx * syy).sqrt()) as f32)
}

fn median(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

/// Texel pairs from FO76 maps and FO4's `_s`. Inputs are decoded images
/// (any size); `None` maps count as their material defaults (FO76: F0 0.04,
/// smoothness 1; FO4 without `_s`: 1).
pub fn sample_pair(
    fo76_l: Option<&Image>,
    fo76_r: Option<&Image>,
    fo76_smoothness: f32,
    fo4_s: Option<&Image>,
    fo4: &Bgsm,
) -> Samples {
    let rs = |i: Option<&Image>| i.map(|i| i.resize(SIDE, SIDE));
    let (l, r, s) = (rs(fo76_l), rs(fo76_r), rs(fo4_s));
    let mut out = Samples::default();
    for y in 0..SIDE {
        for x in 0..SIDE {
            let sm = l.as_ref().map_or(1.0, |l| l.get(x, y)[0] as f32 / 255.0) * fo76_smoothness;
            let f0 = r.as_ref().map_or(0.04, |r| lum(r.get(x, y), false));
            let (sr, sg) = s.as_ref().map_or((1.0, 1.0), |s| {
                let p = s.get(x, y);
                (p[0] as f32 / 255.0, p[1] as f32 / 255.0)
            });
            let spec = if fo4.specular_enabled {
                sr * fo4.specular_mult
            } else {
                0.0
            };
            // convert76 writes multipliers of 1 and clamps the map to 0..1,
            // so FO4 values above 1 can't be reproduced: clamp them too.
            out.gloss
                .push((sm.clamp(0.0, 1.0), (sg * fo4.smoothness).clamp(0.0, 1.0)));
            out.spec.push((f0.clamp(0.0, 1.0), spec.clamp(0.0, 1.0)));
        }
    }
    out
}

/// Binned medians over 0..1 (gloss) or a square-root scale (F0, which
/// crowds near 0.04), made non-decreasing.
/// Points are (x, y, material id).
pub fn fit(points: &[(f32, f32, u32)], sqrt_scale: bool, min_materials: usize) -> Table {
    let key = |x: f32| if sqrt_scale { x.max(0.0).sqrt() } else { x };
    let mut bins: Vec<Vec<f32>> = vec![Vec::new(); BINS];
    let mut xs: Vec<Vec<f32>> = vec![Vec::new(); BINS];
    let mut mats: Vec<std::collections::BTreeSet<u32>> = vec![Default::default(); BINS];
    for &(x, y, m) in points {
        let b = ((key(x) * BINS as f32) as usize).min(BINS - 1);
        bins[b].push(y);
        xs[b].push(x);
        mats[b].insert(m);
    }
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut n = Vec::new();
    for ((b, xv), m) in bins.into_iter().zip(xs).zip(mats) {
        // Thin bins are noise.
        if b.len() < 64 || m.len() < min_materials {
            continue;
        }
        n.push(b.len() as u64);
        x.push(median(xv));
        y.push(median(b));
    }
    // Pool adjacent violators, weighted by texel count.
    let mut blocks: Vec<(f64, f64, usize)> = Vec::new(); // (sum w*y, sum w, points)
    for (i, &v) in y.iter().enumerate() {
        blocks.push((v as f64 * n[i] as f64, n[i] as f64, 1));
        while blocks.len() > 1 {
            let k = blocks.len();
            let (a, b) = (blocks[k - 2], blocks[k - 1]);
            if a.0 / a.1 <= b.0 / b.1 {
                break;
            }
            blocks.truncate(k - 2);
            blocks.push((a.0 + b.0, a.1 + b.1, a.2 + b.2));
        }
    }
    let mut yy = Vec::with_capacity(y.len());
    for (s, w, c) in blocks {
        for _ in 0..c {
            yy.push((s / w) as f32);
        }
    }
    Table { x, y: yy, n }
}

fn read_bgsm(src: &DataSource, path: &str) -> Option<Bgsm> {
    match Material::parse(&src.read(path).ok()?).ok()? {
        Material::Bgsm(b) => Some(*b),
        _ => None,
    }
}

fn tex(src: &DataSource, path: &str) -> Option<Image> {
    if path.trim().is_empty() {
        return None;
    }
    profile::sample(&src.read(&paths::under_root(path, "textures")).ok()?, 128)
}

fn tex_f0(src: &DataSource, path: &str) -> Option<Image> {
    if path.trim().is_empty() {
        return None;
    }
    let b = src.read(&paths::under_root(path, "textures")).ok()?;
    Some(crate::convert76::f0_image(&b, profile::sample(&b, 128)?))
}

fn diffuse_median(i: &Image) -> f32 {
    let i = i.resize(SIDE, SIDE);
    median(i.pixels().map(|p| lum(*p, true)).collect())
}

/// Run over every BGSM path both sources have. `min_corr` is the
/// correlation a pair needs (on either quantity) to feed that quantity's fit.
pub fn run(
    fo4: &DataSource,
    fo76: &DataSource,
    min_corr: f32,
    limit: usize,
    min_materials: usize,
) -> Calibration {
    let both: Vec<&String> = fo76
        .files
        .keys()
        .filter(|k| k.ends_with(".bgsm") && fo4.contains(k))
        .take(limit)
        .collect();
    let results: Vec<(PairReport, Samples)> = both
        .par_iter()
        .filter_map(|path| {
            let m76 = read_bgsm(fo76, path)?;
            let m4 = read_bgsm(fo4, path)?;
            let mut rep = PairReport {
                material: (*path).clone(),
                class: classify::material_class(path).0.to_string(),
                fo4_spec_mult: m4.specular_mult,
                fo4_smoothness: m4.smoothness,
                fo76_smoothness: m76.smoothness,
                ..Default::default()
            };
            if m76.base.version < 20 || m4.base.version > 2 {
                rep.skipped = Some(format!(
                    "versions {} (fo76) / {} (fo4)",
                    m76.base.version, m4.base.version
                ));
                return Some((rep, Samples::default()));
            }
            let l = tex(fo76, &m76.lighting_texture);
            let r = tex_f0(fo76, &m76.specular_texture);
            // A map the material names but the archives lack would read as
            // the default constant and pass as "flat": leave that quantity
            // out instead.
            if l.is_none() && !m76.lighting_texture.trim().is_empty() {
                rep.notes.push("gloss: fo76 _l missing".into());
            }
            if r.is_none() && !m76.specular_texture.trim().is_empty() {
                rep.notes.push("spec: fo76 _r missing".into());
            }
            if !m4.specular_enabled {
                // A choice to have no specular, not a mapping from F0.
                rep.notes.push("spec: fo4 specular disabled".into());
            }
            let s = tex(fo4, &m4.smooth_spec_texture);
            if s.is_none() && !m4.smooth_spec_texture.trim().is_empty() {
                rep.skipped = Some("fo4 _s unreadable".into());
                return Some((rep, Samples::default()));
            }
            if l.is_none() && r.is_none() {
                rep.skipped = Some("fo76 has neither _l nor _r".into());
                return Some((rep, Samples::default()));
            }
            let smp = sample_pair(l.as_ref(), r.as_ref(), m76.smoothness, s.as_ref(), &m4);
            rep.gloss_corr = pearson(&smp.gloss);
            rep.spec_corr = pearson(&smp.spec);
            rep.fo76_smooth_median = median(smp.gloss.iter().map(|p| p.0).collect());
            rep.fo4_gloss_median = median(smp.gloss.iter().map(|p| p.1).collect());
            rep.fo76_f0_median = median(smp.spec.iter().map(|p| p.0).collect());
            rep.fo4_spec_median = median(smp.spec.iter().map(|p| p.1).collect());
            if let (Some(d4), Some(d76)) = (
                tex(fo4, &m4.diffuse_texture),
                tex(fo76, &m76.diffuse_texture),
            ) {
                let (a, b) = (diffuse_median(&d4), diffuse_median(&d76));
                if b > 1e-4 {
                    rep.diffuse_ratio = Some(a / b);
                }
            }
            Some((rep, smp))
        })
        .collect();
    let mut gloss = Vec::new();
    let mut spec = Vec::new();
    let mut used = 0;
    let mut pairs = Vec::new();
    for (id, (mut rep, smp)) in results.into_iter().enumerate() {
        let id = id as u32;
        if rep.skipped.is_none() {
            let g_ok = rep.gloss_corr.is_some_and(|c| c >= min_corr);
            let s_ok = rep.spec_corr.is_some_and(|c| c >= min_corr);
            // A side that is uniform has no correlation, yet the pair still
            // says what level the other side's values land on (FO4 often
            // pairs a flat gloss map with a scalar). Layout can't be wrong
            // when one side is uniform, so such pairs are used.
            let flat = |v: &[(f32, f32)]| {
                let span = |f: fn(&(f32, f32)) -> f32| {
                    let (lo, hi) = v
                        .iter()
                        .map(f)
                        .fold((f32::MAX, f32::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
                    hi - lo
                };
                span(|p| p.0) < 0.02 || span(|p| p.1) < 0.02
            };
            let vetoed = |q: &str| rep.notes.iter().any(|n| n.starts_with(q));
            let g_use = (g_ok || flat(&smp.gloss)) && !vetoed("gloss:");
            let s_use = (s_ok || flat(&smp.spec)) && !vetoed("spec:");
            rep.gloss_used = g_use;
            rep.spec_used = s_use;
            if g_use {
                gloss.extend(smp.gloss.iter().map(|&(x, y)| (x, y, id)));
            }
            if s_use {
                spec.extend(smp.spec.iter().map(|&(x, y)| (x, y, id)));
            }
            if g_use || s_use {
                used += 1;
            } else if rep.notes.is_empty() {
                rep.skipped = Some("texels don't correlate (different layout?)".into());
            } else {
                rep.skipped = Some(rep.notes.join("; "));
            }
        }
        pairs.push(rep);
    }
    pairs.sort_by(|a, b| a.material.cmp(&b.material));
    Calibration {
        gloss: fit(&gloss, false, min_materials),
        spec: fit(&spec, true, min_materials),
        pairs_found: both.len(),
        pairs_used: used,
        pairs,
    }
}

/// Count classes among used pairs (for the summary line).
pub fn class_counts(c: &Calibration) -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    for p in c.pairs.iter().filter(|p| p.skipped.is_none()) {
        *m.entry(p.class.clone()).or_default() += 1;
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_is_monotone_and_follows_the_data() {
        // y = 0.5 x + noise that would break monotonicity in one bin.
        let mut pts = Vec::new();
        for i in 0..20_000 {
            let x = (i % 1000) as f32 / 1000.0;
            let mut y = 0.5 * x;
            if (0.40..0.45).contains(&x) {
                y = 0.1; // a dip
            }
            pts.push((x, y, (i % 7) as u32));
        }
        let t = fit(&pts, false, 3);
        assert!(t.y.windows(2).all(|w| w[0] <= w[1] + 1e-6), "{:?}", t.y);
        assert!((t.at(0.8).unwrap() - 0.4).abs() < 0.03);
        assert!((t.at(0.1).unwrap() - 0.05).abs() < 0.03);
        // Clamped ends.
        assert_eq!(t.at(-1.0), Some(t.y[0]));
        assert_eq!(t.at(2.0), t.y.last().copied());
        assert_eq!(Table::default().at(0.5), None);
    }

    #[test]
    fn sample_pair_reads_fo4_scalars_times_channels() {
        // FO76: smoothness ramps with x; F0 constant 0.04 (byte 10, stored plain).
        let l = Image::from_fn(SIDE, SIDE, |x, _| [(x * 4) as u8, 0, 0, 255]);
        let r = Image::from_fn(SIDE, SIDE, |_, _| [10, 10, 10, 255]);
        // FO4: gloss channel ramps the same way, spec channel full.
        let s = Image::from_fn(SIDE, SIDE, |x, _| [255, (x * 4) as u8, 0, 255]);
        let mut m4 = Bgsm::new(2);
        m4.specular_enabled = true;
        m4.specular_mult = 0.5;
        m4.smoothness = 0.6;
        let smp = sample_pair(Some(&l), Some(&r), 1.0, Some(&s), &m4);
        assert!(pearson(&smp.gloss).unwrap() > 0.99);
        let (sx, sy) = smp.gloss[(SIDE - 1) as usize];
        assert!((sy - 0.6 * sx).abs() < 0.01, "{sx} {sy}");
        assert!(
            smp.spec
                .iter()
                .all(|&(f0, sp)| (f0 - 0.04).abs() < 0.005 && (sp - 0.5).abs() < 1e-6)
        );
    }

    fn put(root: &std::path::Path, rel: &str, bytes: &[u8]) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    }

    fn dds(img: &Image) -> Vec<u8> {
        use nnv_formats::dds::{Dds, Format, MipFilter};
        Dds::encode(img, Format::Bc5, MipFilter::Linear, true).unwrap()
    }

    /// A shared crate: FO76 smoothness ramps left to right, FO4's gloss
    /// channel follows it at 0.6x. A second pair has a FO4 map laid out
    /// differently (mirrored) and must be left out.
    #[test]
    fn fits_on_materials_both_games_ship() {
        let (d4, d76) = (crate::testutil::tempdir(), crate::testutil::tempdir());
        let ramp = Image::from_fn(128, 128, |x, _| [(x * 2) as u8, (x * 2) as u8, 0, 255]);
        let mirrored = Image::from_fn(128, 128, |x, _| {
            [(254 - x * 2) as u8, (254 - x * 2) as u8, 0, 255]
        });
        for (name, fo4_s) in [("crate", &ramp), ("mirror", &mirrored)] {
            let mut m76 = Bgsm::new(22);
            m76.lighting_texture = format!("setdressing\\{name}_l.dds");
            m76.smoothness = 1.0;
            put(
                &d76,
                &format!("materials/setdressing/{name}.bgsm"),
                &Material::Bgsm(Box::new(m76)).to_bytes(),
            );
            put(
                &d76,
                &format!("textures/setdressing/{name}_l.dds"),
                &dds(&ramp),
            );
            let mut m4 = Bgsm::new(2);
            m4.smooth_spec_texture = format!("setdressing\\{name}_s.dds");
            m4.specular_enabled = true;
            m4.specular_mult = 1.0;
            m4.smoothness = 0.6;
            put(
                &d4,
                &format!("materials/setdressing/{name}.bgsm"),
                &Material::Bgsm(Box::new(m4)).to_bytes(),
            );
            put(
                &d4,
                &format!("textures/setdressing/{name}_s.dds"),
                &dds(fo4_s),
            );
        }
        // Only FO76 has this one.
        put(
            &d76,
            "materials/fo76only.bgsm",
            &Material::Bgsm(Box::new(Bgsm::new(22))).to_bytes(),
        );
        let fo4 = DataSource::open("fo4", &d4, true).unwrap();
        let fo76 = DataSource::open("fo76", &d76, true).unwrap();
        let c = run(&fo4, &fo76, 0.3, usize::MAX, 1);
        assert_eq!(c.pairs_found, 2);
        // Both pairs feed the (flat) specular fit; only the aligned one the
        // gloss fit.
        assert_eq!(c.pairs_used, 2, "{:#?}", c.pairs);
        let mirror = c
            .pairs
            .iter()
            .find(|p| p.material.contains("mirror"))
            .unwrap();
        assert!(mirror.gloss_corr.unwrap() < -0.9);
        assert!(!mirror.gloss_used && mirror.spec_used);
        assert!(
            c.pairs
                .iter()
                .any(|p| p.material.contains("crate") && p.gloss_used)
        );
        // FO4 red ramps 0..1 over one F0 level: the median, 0.5.
        assert!((c.spec.at(0.04).unwrap() - 0.5).abs() < 0.05);
        for s in [0.2f32, 0.5, 0.9] {
            let g = c.gloss.at(s).unwrap();
            assert!((g - 0.6 * s).abs() < 0.03, "s {s} -> {g}");
        }
        // The JSON round-trips for convert76.
        let back: Calibration = serde_json::from_slice(&serde_json::to_vec(&c).unwrap()).unwrap();
        assert_eq!(back.gloss, c.gloss);
    }

    /// FO4 often pairs a uniform gloss map with a scalar. Such a pair has no
    /// correlation but still says where the level lands, so it is used.
    #[test]
    fn a_uniform_fo4_gloss_map_still_feeds_the_fit() {
        let (d4, d76) = (crate::testutil::tempdir(), crate::testutil::tempdir());
        let ramp = Image::from_fn(128, 128, |x, _| [(x * 2) as u8, 0, 0, 255]);
        let flat = Image::filled(128, 128, [255, 255, 0, 255]);
        let mut m76 = Bgsm::new(22);
        m76.lighting_texture = "a_l.dds".into();
        m76.smoothness = 1.0;
        put(
            &d76,
            "materials/a.bgsm",
            &Material::Bgsm(Box::new(m76)).to_bytes(),
        );
        put(&d76, "textures/a_l.dds", &dds(&ramp));
        let mut m4 = Bgsm::new(2);
        m4.smooth_spec_texture = "a_s.dds".into();
        m4.specular_enabled = true;
        m4.smoothness = 0.6;
        put(
            &d4,
            "materials/a.bgsm",
            &Material::Bgsm(Box::new(m4)).to_bytes(),
        );
        put(&d4, "textures/a_s.dds", &dds(&flat));
        let fo4 = DataSource::open("fo4", &d4, true).unwrap();
        let fo76 = DataSource::open("fo76", &d76, true).unwrap();
        let c = run(&fo4, &fo76, 0.3, usize::MAX, 1);
        assert!(c.pairs[0].gloss_used, "{:#?}", c.pairs);
        for s in [0.1f32, 0.5, 0.9] {
            assert!((c.gloss.at(s).unwrap() - 0.6).abs() < 0.02);
        }
    }

    /// A named FO76 map the archives lack, and FO4 specular switched off,
    /// keep that quantity out of the fit instead of passing as "flat".
    #[test]
    fn missing_maps_and_disabled_specular_stay_out() {
        let (d4, d76) = (crate::testutil::tempdir(), crate::testutil::tempdir());
        let mut m76 = Bgsm::new(22);
        m76.lighting_texture = "gone_l.dds".into();
        m76.specular_texture = "here_r.dds".into();
        put(
            &d76,
            "materials/a.bgsm",
            &Material::Bgsm(Box::new(m76)).to_bytes(),
        );
        put(
            &d76,
            "textures/here_r.dds",
            &dds(&Image::filled(64, 64, [10, 10, 0, 255])),
        );
        let mut m4 = Bgsm::new(2);
        m4.specular_enabled = false;
        m4.smoothness = 0.6;
        put(
            &d4,
            "materials/a.bgsm",
            &Material::Bgsm(Box::new(m4)).to_bytes(),
        );
        let fo4 = DataSource::open("fo4", &d4, true).unwrap();
        let fo76 = DataSource::open("fo76", &d76, true).unwrap();
        let c = run(&fo4, &fo76, 0.3, usize::MAX, 1);
        let p = &c.pairs[0];
        assert!(!p.gloss_used && !p.spec_used, "{p:#?}");
        assert_eq!(c.pairs_used, 0);
        assert!(p.skipped.as_deref().unwrap().contains("_l missing"));
        assert!(p.skipped.as_deref().unwrap().contains("specular disabled"));
        assert!(c.gloss.x.is_empty() && c.spec.x.is_empty());
    }

    #[test]
    fn a_bin_needs_several_materials() {
        let one: Vec<_> = (0..10_000)
            .map(|i| ((i % 100) as f32 / 100.0, 0.5, 0))
            .collect();
        assert!(fit(&one, false, 3).x.is_empty());
        assert!(!fit(&one, false, 1).x.is_empty());
    }
}
