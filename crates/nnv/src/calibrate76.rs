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
//! the fit (each table judges its own correlation). Materials with the same
//! maps and scalars feed the fits once. The fit is a monotone table per quantity: binned medians made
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

/// What `calibrate76` writes. Fields missing from files written by older
/// builds read as their defaults.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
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
    /// FO4 specular for FO76 smoothness, on non-metal texels (F0 below
    /// `DIELECTRIC_F0`). Dielectric F0 is nearly constant (0.04), so it says
    /// nothing about where FO4 put its specular detail; FO76 smoothness
    /// does (on the shared crate, FO4's spec map correlates 0.995 with it).
    pub spec_dielectric: Table,
    /// The gloss table did not clearly beat gloss = smoothness on held-out
    /// materials, so it was emptied and convert76 uses the formula.
    pub gloss_table_dropped: bool,
    /// Held-out check of the fit (2-fold by material folder).
    pub eval: Option<Eval>,
    /// Per-pair rows.
    pub pairs: Vec<PairReport>,
}

/// F0 luminance at and above which a texel counts as metal (convert76's
/// default too): the F0 table alone sets its specular.
pub const METAL_F0: f32 = 0.2;
/// F0 luminance below which a texel counts as non-metal: the smoothness
/// table alone sets its specular, and only such texels train it. Between
/// this and `METAL_F0` the two tables are blended, so specular has no jump.
pub const DIELECTRIC_F0: f32 = 0.1;

/// How well one predictor does on held-out materials. Every predictor of
/// one quantity is scored on the same materials and texels.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Score {
    /// Held-out materials scored.
    pub n: usize,
    /// Median over materials of |median prediction - median FO4 value|:
    /// whether the overall level is right.
    pub median_abs_err: f32,
    /// Mean of (median prediction - median FO4 value).
    pub bias: f32,
    /// Median over materials of the texel correlation between prediction
    /// and FO4's map (materials where FO4's map varies; a uniform
    /// prediction counts as 0): whether the detail sits where FO4 has it.
    pub median_corr: Option<f32>,
    /// Materials with a correlation.
    pub n_corr: usize,
}

/// Held-out scores.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Eval {
    /// Gloss = smoothness (convert76 without calibration).
    pub gloss_formula: Score,
    /// The gloss table.
    pub gloss_table: Score,
    /// Spec = sqrt(F0) (convert76 without calibration).
    pub spec_formula: Score,
    /// The F0 table alone.
    pub spec_f0_table: Score,
    /// F0 table on metal texels, smoothness table on the rest (blended
    /// between).
    pub spec_tables: Score,
}

impl Calibration {
    /// FO4 specular for one texel: the smoothness table below
    /// `DIELECTRIC_F0`, the F0 table from `METAL_F0` up, a linear blend
    /// between. A missing table leaves the other one.
    pub fn spec_at(&self, f0: f32, smoothness: f32) -> Option<f32> {
        let d = (f0 < METAL_F0)
            .then(|| self.spec_dielectric.at(smoothness))
            .flatten();
        let m = (f0 >= DIELECTRIC_F0).then(|| self.spec.at(f0)).flatten();
        match (d, m) {
            (Some(d), Some(m)) => {
                let t = (f0 - DIELECTRIC_F0) / (METAL_F0 - DIELECTRIC_F0);
                Some(d + t.clamp(0.0, 1.0) * (m - d))
            }
            (Some(v), None) | (None, Some(v)) => Some(v),
            (None, None) => self.spec.at(f0),
        }
    }
}

/// One material pair.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PairReport {
    /// Material path (same in both games).
    pub material: String,
    /// Material class (classify::material_class).
    pub class: String,
    /// Group of materials with the same maps and scalars (near-duplicates).
    pub group: u32,
    /// What makes the group: the texture paths and scalars.
    #[serde(skip)]
    pub texture_key: String,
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
    /// Pearson correlation of FO76 smoothness vs FO4 specular on
    /// non-metal texels.
    pub spec_d_corr: Option<f32>,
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
    /// Whether its non-metal texels went into the smoothness -> specular
    /// fit.
    pub spec_d_used: bool,
    /// Another material with the same maps and scalars fed the fits
    /// already; this one's texels would only repeat them.
    pub duplicate: bool,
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
    /// (FO76 F0 luminance, FO4 specular), same texel order as `gloss`.
    pub spec: Vec<(f32, f32)>,
}

impl Samples {
    /// (FO76 smoothness, FO4 specular) on non-metal texels.
    pub fn dielectric(&self) -> Vec<(f32, f32)> {
        self.gloss
            .iter()
            .zip(&self.spec)
            .filter(|(_, s)| s.0 < DIELECTRIC_F0)
            .map(|(g, s)| (g.0, s.1))
            .collect()
    }
}

/// Every eighth texel of a pair, for the held-out check:
/// [FO76 smoothness, FO76 F0, FO4 gloss, FO4 spec].
type Texels = Vec<[f32; 4]>;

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

/// Largest FO4 `specular_mult` a pair may have and still feed the
/// specular fits.
pub const MAX_SPEC_MULT: f32 = 2.0;
/// How much better (held-out median level error) the gloss table must do
/// than gloss = smoothness to ship: the error's resampling noise is about
/// 0.002, so without a clear win the simpler formula stays.
pub const DROP_MARGIN: f32 = 0.005;

/// A placeholder FO76 map: a uniform pure white or black image in the
/// first `channels` channels (`_l` uses red only, and single-channel
/// formats may decode green as 0; `_r` uses red and green at least). Names
/// say nothing: Default_r is the standard 0.04 dielectric F0 and
/// Default_noise real roughness detail.
fn placeholder(img: &Image, channels: usize) -> bool {
    let mut it = img.pixels();
    let Some(first) = it.next().copied() else {
        return false;
    };
    let c = &first[..channels];
    let extreme = c.iter().all(|&v| v >= 250) || c.iter().all(|&v| v <= 5);
    extreme
        && it.all(|p| {
            p[..channels]
                .iter()
                .zip(c)
                .all(|(a, b)| a.abs_diff(*b) <= 2)
        })
}

/// Whether either side of the samples is (nearly) uniform.
fn flat(v: &[(f32, f32)]) -> bool {
    let span = |f: fn(&(f32, f32)) -> f32| {
        let (lo, hi) = v
            .iter()
            .map(f)
            .fold((f32::MAX, f32::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
        hi - lo
    };
    span(|p| p.0) < 0.02 || span(|p| p.1) < 0.02
}

/// Binned medians over 0..1 (gloss) or a square-root scale (F0, which
/// crowds near 0.04), made non-decreasing.
/// Points are (x, y, material id).
pub fn fit(points: &[(f32, f32, u32)], sqrt_scale: bool, min_materials: usize) -> Table {
    fit_where(points, sqrt_scale, min_materials, |_| true)
}

/// `fit` over the points whose material id passes `keep`.
pub fn fit_where(
    points: &[(f32, f32, u32)],
    sqrt_scale: bool,
    min_materials: usize,
    keep: impl Fn(u32) -> bool,
) -> Table {
    let key = |x: f32| if sqrt_scale { x.max(0.0).sqrt() } else { x };
    let mut bins: Vec<Vec<f32>> = vec![Vec::new(); BINS];
    let mut xs: Vec<Vec<f32>> = vec![Vec::new(); BINS];
    let mut mats: Vec<std::collections::BTreeSet<u32>> = vec![Default::default(); BINS];
    for &(x, y, m) in points.iter().filter(|p| keep(p.2)) {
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
            rep.texture_key = format!(
                "{}|{}|{}|{}|{}|{}",
                m76.lighting_texture.to_ascii_lowercase(),
                m76.specular_texture.to_ascii_lowercase(),
                m4.smooth_spec_texture.to_ascii_lowercase(),
                m76.smoothness,
                m4.specular_mult,
                m4.smoothness
            );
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
            // Placeholder maps say nothing about the surface.
            if l.as_ref().is_some_and(|i| placeholder(i, 1)) {
                rep.notes.push("gloss: fo76 _l is a placeholder".into());
            }
            if r.as_ref().is_some_and(|i| placeholder(i, 2)) {
                rep.notes.push("spec: fo76 _r is a placeholder".into());
            }
            // convert76 writes multipliers of 1, so FO4 values far above 1
            // are clamped to a level it can't tell from 1.
            if m4.specular_mult > MAX_SPEC_MULT {
                rep.notes.push(format!(
                    "spec: fo4 specular_mult {} above {MAX_SPEC_MULT}",
                    m4.specular_mult
                ));
            }
            if m4.smoothness > 1.0 {
                rep.notes
                    .push(format!("gloss: fo4 smoothness {} above 1", m4.smoothness));
            }
            // FO76 smoothness is the x of the gloss and non-metal tables;
            // clamped from far above 1 (seen: 5, 10) it piles up at 1.
            if m76.smoothness > 1.0 {
                rep.notes
                    .push(format!("gloss: fo76 smoothness {} above 1", m76.smoothness));
            }
            if !m4.specular_enabled {
                // A choice to have no specular; its gloss is then a default,
                // not authored, so the whole pair stays out.
                rep.skipped = Some("fo4 specular disabled".into());
                return Some((rep, Samples::default()));
            }
            if m4.smooth_spec_texture.trim().is_empty() {
                // What the engine uses without a map isn't known; reading it
                // as white would invent values.
                rep.skipped = Some("fo4 has no _s".into());
                return Some((rep, Samples::default()));
            }
            let s = tex(fo4, &m4.smooth_spec_texture);
            let Some(s) = s else {
                rep.skipped = Some("fo4 _s unreadable".into());
                return Some((rep, Samples::default()));
            };
            let s = Some(s);
            if l.is_none() && r.is_none() {
                rep.skipped = Some("fo76 has neither _l nor _r".into());
                return Some((rep, Samples::default()));
            }
            let smp = sample_pair(l.as_ref(), r.as_ref(), m76.smoothness, s.as_ref(), &m4);
            rep.gloss_corr = pearson(&smp.gloss);
            rep.spec_corr = pearson(&smp.spec);
            rep.spec_d_corr = pearson(&smp.dielectric());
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
    let mut spec_d = Vec::new();
    let mut used = 0;
    let mut pairs = Vec::new();
    let mut held: Vec<(usize, Texels)> = Vec::new();
    // Near-duplicate materials (the same maps and scalars under several
    // names) have identical samples: only the first feeds the fits and the
    // check, so 47 copies of one sign weigh as one material, and a group
    // shares a fold.
    let mut groups: BTreeMap<String, u32> = BTreeMap::new();
    let mut fed = std::collections::BTreeSet::new();
    for (mut rep, smp) in results {
        let key = rep.texture_key.clone();
        let n = groups.len() as u32;
        let id = *groups.entry(key).or_insert(n);
        if rep.skipped.is_none() {
            let dielectric = smp.dielectric();
            // A clearly negative correlation means the layouts disagree,
            // even when one side is nearly uniform.
            for (q, c) in [
                ("gloss", rep.gloss_corr),
                ("spec", rep.spec_corr),
                ("spec from smoothness", rep.spec_d_corr),
            ] {
                if c.is_some_and(|c| c < 0.0) {
                    rep.notes.push(format!("{q}: texels correlate negatively"));
                }
            }
            let vetoed = |q: &str| rep.notes.iter().any(|n| n.starts_with(q));
            // A side that is uniform has no correlation, yet the pair still
            // says what level the other side's values land on (FO4 often
            // pairs a flat gloss map with a scalar). Layout can't be wrong
            // when one side is uniform, so such pairs are used.
            let admit = |c: Option<f32>, v: &[(f32, f32)]| {
                !v.is_empty() && (c.is_some_and(|c| c >= min_corr) || flat(v))
            };
            let g_use = admit(rep.gloss_corr, &smp.gloss) && !vetoed("gloss:");
            let s_use = admit(rep.spec_corr, &smp.spec) && !vetoed("spec:");
            // Needs real smoothness (gloss's map) and real F0 (spec's map):
            // a missing map reads as a default constant.
            let d_use = admit(rep.spec_d_corr, &dielectric)
                && !vetoed("spec from smoothness:")
                && !vetoed("spec: fo4")
                && !vetoed("gloss: fo76")
                && !vetoed("spec: fo76 _r");
            rep.gloss_used = g_use;
            rep.spec_used = s_use;
            rep.spec_d_used = d_use;
            if g_use || s_use || d_use {
                used += 1;
                rep.duplicate = !fed.insert(id);
            } else if rep.notes.is_empty() {
                rep.skipped = Some("texels don't line up (weak or negative correlation)".into());
            } else {
                rep.skipped = Some(rep.notes.join("; "));
            }
            if !rep.duplicate {
                if g_use {
                    gloss.extend(smp.gloss.iter().map(|&(x, y)| (x, y, id)));
                }
                if s_use {
                    spec.extend(smp.spec.iter().map(|&(x, y)| (x, y, id)));
                }
                if d_use {
                    spec_d.extend(dielectric.iter().map(|&(x, y)| (x, y, id)));
                }
                if g_use || s_use || d_use {
                    let t: Texels = smp
                        .gloss
                        .iter()
                        .zip(&smp.spec)
                        .step_by(8)
                        .map(|(g, s)| [g.0, s.0, g.1, s.1])
                        .collect();
                    held.push((pairs.len(), t));
                }
            }
        }
        rep.group = id;
        pairs.push(rep);
    }
    let eval = Some(evaluate(
        &pairs,
        &held,
        &gloss,
        &spec,
        &spec_d,
        min_materials,
    ));
    pairs.sort_by(|a, b| a.material.cmp(&b.material));
    let mut gloss_table = fit(&gloss, false, min_materials);
    // Ship the table only where it clearly beats the formula on materials
    // it wasn't fitted on.
    let gloss_table_dropped = eval.as_ref().is_some_and(|e| {
        e.gloss_table.n > 0
            && e.gloss_table.median_abs_err + DROP_MARGIN >= e.gloss_formula.median_abs_err
    });
    if gloss_table_dropped {
        gloss_table = Table::default();
    }
    Calibration {
        gloss: gloss_table,
        gloss_table_dropped,
        spec: fit(&spec, true, min_materials),
        spec_dielectric: fit(&spec_d, false, min_materials),
        pairs_found: both.len(),
        pairs_used: used,
        eval,
        pairs,
    }
}

/// Fold of a material: by its folder, so siblings (logiclabel01/02/...)
/// are never split between training and scoring.
fn fold_of(material: &str) -> u32 {
    let dir = material.rsplit_once('/').map_or("", |(d, _)| d);
    // FNV-1a; any stable hash does.
    let h = dir.bytes().fold(0x811c9dc5u32, |h, b| {
        (h ^ b as u32).wrapping_mul(0x0100_0193)
    });
    h % 2
}

fn flat_span(v: &[f32]) -> f32 {
    let (lo, hi) = v
        .iter()
        .fold((f32::MAX, f32::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
    hi - lo
}

fn pearson_iter(v: impl Iterator<Item = (f32, f32)>) -> Option<f32> {
    pearson(&v.collect::<Vec<_>>())
}

/// 2-fold check by material folder: fit on one half, score the other.
fn evaluate(
    pairs: &[PairReport],
    held: &[(usize, Texels)],
    gloss: &[(f32, f32, u32)],
    spec: &[(f32, f32, u32)],
    spec_d: &[(f32, f32, u32)],
    min_materials: usize,
) -> Eval {
    // Group id -> fold, from the materials' folders.
    let mut fold_of_group: BTreeMap<u32, u32> = BTreeMap::new();
    for p in pairs {
        fold_of_group
            .entry(p.group)
            .or_insert_with(|| fold_of(&p.material));
    }
    type Pred<'a> = Box<dyn Fn(&[f32; 4]) -> Option<f32> + 'a>;
    // (errors of medians, correlations) per predictor.
    let mut acc: Vec<(Vec<f32>, Vec<f32>)> = vec![Default::default(); 5];
    for fold in 0..2u32 {
        let train = |g: u32| fold_of_group.get(&g).copied() != Some(fold);
        let cal = Calibration {
            gloss: fit_where(gloss, false, min_materials, train),
            spec: fit_where(spec, true, min_materials, train),
            spec_dielectric: fit_where(spec_d, false, min_materials, train),
            ..Default::default()
        };
        // Predictors by quantity: (first index in `acc`, column of the FO4
        // value, predictors).
        let quantities: [(usize, usize, Vec<Pred>); 2] = [
            (
                0,
                2,
                vec![Box::new(|t| Some(t[0])), Box::new(|t| cal.gloss.at(t[0]))],
            ),
            (
                2,
                3,
                vec![
                    Box::new(|t| Some(t[1].max(0.0).sqrt().min(1.0))),
                    Box::new(|t| cal.spec.at(t[1])),
                    Box::new(|t| cal.spec_at(t[1], t[0])),
                ],
            ),
        ];
        for (i, texels) in held {
            let p = &pairs[*i];
            if train(p.group) {
                continue;
            }
            for (q, (first, want, preds)) in quantities.iter().enumerate() {
                let eligible = if q == 0 {
                    p.gloss_used
                } else {
                    p.spec_used || p.spec_d_used
                };
                if !eligible {
                    continue;
                }
                // Texels every predictor covers, so all are scored alike.
                let rows: Vec<(Vec<f32>, f32)> = texels
                    .iter()
                    .filter_map(|t| {
                        let v: Option<Vec<f32>> = preds
                            .iter()
                            .map(|f| f(t).map(|x| x.clamp(0.0, 1.0)))
                            .collect();
                        v.map(|v| (v, t[*want]))
                    })
                    .collect();
                if rows.is_empty() {
                    continue;
                }
                let truth: Vec<f32> = rows.iter().map(|r| r.1).collect();
                let varies = flat_span(&truth) >= 1e-3;
                for k in 0..preds.len() {
                    let pred: Vec<f32> = rows.iter().map(|r| r.0[k]).collect();
                    acc[first + k]
                        .0
                        .push(median(pred.clone()) - median(truth.clone()));
                    if varies {
                        let c = pearson_iter(pred.iter().copied().zip(truth.iter().copied()));
                        // A uniform prediction puts no detail anywhere.
                        acc[first + k].1.push(c.unwrap_or(0.0));
                    }
                }
            }
        }
    }
    let score = |(e, c): &(Vec<f32>, Vec<f32>)| Score {
        n: e.len(),
        median_abs_err: median(e.iter().map(|v| v.abs()).collect()),
        bias: if e.is_empty() {
            0.0
        } else {
            e.iter().sum::<f32>() / e.len() as f32
        },
        median_corr: (!c.is_empty()).then(|| median(c.clone())),
        n_corr: c.len(),
    };
    Eval {
        gloss_formula: score(&acc[0]),
        gloss_table: score(&acc[1]),
        spec_formula: score(&acc[2]),
        spec_f0_table: score(&acc[3]),
        spec_tables: score(&acc[4]),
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
    /// keep out of the fit instead of passing as "flat" (specular off: the
    /// whole pair, since its gloss is then a default).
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
        m4.specular_enabled = true;
        m4.smoothness = 0.6;
        m4.smooth_spec_texture = "a_s.dds".into();
        put(
            &d4,
            "textures/a_s.dds",
            &dds(&Image::filled(64, 64, [128, 200, 0, 255])),
        );
        put(
            &d4,
            "materials/a.bgsm",
            &Material::Bgsm(Box::new(m4.clone())).to_bytes(),
        );
        // Same maps, FO4 specular off.
        put(
            &d76,
            "materials/b.bgsm",
            &std::fs::read(d76.join("materials/a.bgsm")).unwrap(),
        );
        m4.specular_enabled = false;
        put(
            &d4,
            "materials/b.bgsm",
            &Material::Bgsm(Box::new(m4)).to_bytes(),
        );
        let fo4 = DataSource::open("fo4", &d4, true).unwrap();
        let fo76 = DataSource::open("fo76", &d76, true).unwrap();
        let c = run(&fo4, &fo76, 0.3, usize::MAX, 1);
        let a = c
            .pairs
            .iter()
            .find(|p| p.material.ends_with("a.bgsm"))
            .unwrap();
        assert!(!a.gloss_used && a.spec_used, "{a:#?}");
        // No real smoothness, so nothing for the smoothness table either.
        assert!(!a.spec_d_used, "{a:#?}");
        assert!(a.notes.iter().any(|n| n.contains("_l missing")));
        let b = c
            .pairs
            .iter()
            .find(|p| p.material.ends_with("b.bgsm"))
            .unwrap();
        assert!(!b.gloss_used && !b.spec_used);
        assert_eq!(b.skipped.as_deref(), Some("fo4 specular disabled"));
        assert_eq!(c.pairs_used, 1);
        assert!(c.gloss.x.is_empty());
    }

    #[test]
    fn a_bin_needs_several_materials() {
        let one: Vec<_> = (0..10_000)
            .map(|i| ((i % 100) as f32 / 100.0, 0.5, 0))
            .collect();
        assert!(fit(&one, false, 3).x.is_empty());
        assert!(!fit(&one, false, 1).x.is_empty());
    }

    /// FO4 crates keep their surface detail in the specular map; FO76 keeps
    /// it in smoothness, with a flat dielectric F0. The smoothness table
    /// for non-metal texels puts the detail back where FO4 has it, which
    /// the F0 table can't, and the held-out check shows it. Materials sit
    /// in separate folders so both folds have data.
    #[test]
    fn non_metal_specular_follows_smoothness() {
        let (d4, d76) = (crate::testutil::tempdir(), crate::testutil::tempdir());
        for i in 0..12u32 {
            let ramp = move |x: u32| ((x * 2 + i * 3) % 256) as u8;
            let l = Image::from_fn(128, 128, |x, _| [ramp(x), 0, 0, 255]);
            let r = Image::filled(128, 128, [10, 10, 10, 255]);
            // FO4: spec = 0.5 x smoothness, gloss flat.
            let sg = Image::from_fn(128, 128, |x, _| [ramp(x) / 2, 153, 0, 255]);
            let name = format!("set{i}/crate{i}");
            let mut m76 = Bgsm::new(22);
            m76.lighting_texture = format!("{name}_l.dds");
            m76.specular_texture = format!("{name}_r.dds");
            m76.smoothness = 1.0;
            put(
                &d76,
                &format!("materials/{name}.bgsm"),
                &Material::Bgsm(Box::new(m76)).to_bytes(),
            );
            put(&d76, &format!("textures/{name}_l.dds"), &dds(&l));
            put(&d76, &format!("textures/{name}_r.dds"), &dds(&r));
            let mut m4 = Bgsm::new(2);
            m4.smooth_spec_texture = format!("{name}_s.dds");
            m4.specular_enabled = true;
            m4.specular_mult = 1.0;
            m4.smoothness = 1.0;
            put(
                &d4,
                &format!("materials/{name}.bgsm"),
                &Material::Bgsm(Box::new(m4)).to_bytes(),
            );
            put(&d4, &format!("textures/{name}_s.dds"), &dds(&sg));
        }
        let fo4 = DataSource::open("fo4", &d4, true).unwrap();
        let fo76 = DataSource::open("fo76", &d76, true).unwrap();
        let c = run(&fo4, &fo76, 0.3, usize::MAX, 3);
        assert_eq!(c.pairs_used, 12, "{:#?}", c.pairs);
        for sm in [0.2f32, 0.6] {
            let v = c.spec_at(0.04, sm).unwrap();
            assert!((v - 0.5 * sm).abs() < 0.03, "{sm} -> {v}");
        }
        // Metal texels still use the F0 table.
        assert_eq!(c.spec_at(0.5, 0.2), c.spec.at(0.5));
        let e = c.eval.as_ref().unwrap();
        assert!(e.spec_tables.n > 0 && e.spec_tables.n_corr > 0, "{e:?}");
        assert!(e.spec_tables.median_corr.unwrap() > 0.9, "{e:?}");
        // Same materials for every spec predictor; flat F0 gives no detail.
        assert_eq!(e.spec_f0_table.n_corr, e.spec_tables.n_corr, "{e:?}");
        assert_eq!(e.spec_f0_table.median_corr, Some(0.0), "{e:?}");
        assert!(
            e.spec_tables.median_abs_err < e.spec_formula.median_abs_err,
            "{e:?}"
        );
    }

    #[test]
    fn specular_has_no_jump_between_the_tables() {
        let c = Calibration {
            spec: Table {
                x: vec![0.0, 1.0],
                y: vec![0.4, 0.9],
                n: vec![100, 100],
            },
            spec_dielectric: Table {
                x: vec![0.0, 1.0],
                y: vec![0.0, 0.3],
                n: vec![100, 100],
            },
            ..Default::default()
        };
        let sm = 0.5;
        let mut prev = c.spec_at(0.0, sm).unwrap();
        assert_eq!(prev, 0.15);
        for i in 1..=400 {
            let f0 = i as f32 / 1000.0;
            let v = c.spec_at(f0, sm).unwrap();
            assert!((v - prev).abs() < 0.01, "f0 {f0}: {prev} -> {v}");
            prev = v;
        }
        assert_eq!(c.spec_at(METAL_F0, sm), c.spec.at(METAL_F0));
        assert_eq!(c.spec_at(0.05, sm), Some(0.15));
        // Without a smoothness table the F0 table covers everything.
        let f0_only = Calibration {
            spec: c.spec.clone(),
            ..Default::default()
        };
        assert_eq!(f0_only.spec_at(0.04, sm), c.spec.at(0.04));
    }

    /// Files from older builds lack newer fields; they still load.
    #[test]
    fn older_calibration_files_load() {
        let old = r#"{"gloss":{"x":[0.5],"y":[0.4],"n":[100]},
            "spec":{"x":[0.04],"y":[0.2],"n":[100]},
            "pairs_found":1,"pairs_used":1,
            "eval":{"gloss_formula":{"n":1,"median_abs_err":0.1,"bias":0.0}},
            "pairs":[{"material":"a.bgsm","class":"metal","fo4_spec_mult":1.0,
              "fo4_smoothness":1.0,"fo76_smoothness":1.0,"gloss_corr":null,
              "spec_corr":null,"fo76_smooth_median":0.5,"fo4_gloss_median":0.5,
              "fo76_f0_median":0.04,"fo4_spec_median":0.2,"diffuse_ratio":null,
              "gloss_used":true,"spec_used":true}]}"#;
        let c: Calibration = serde_json::from_str(old).unwrap();
        assert_eq!(c.gloss.at(0.5), Some(0.4));
        assert!(c.spec_dielectric.x.is_empty() && !c.pairs[0].spec_d_used);
    }

    /// The same maps under many names feed the fits once.
    #[test]
    fn duplicates_feed_the_fits_once() {
        let (d4, d76) = (crate::testutil::tempdir(), crate::testutil::tempdir());
        let ramp = Image::from_fn(128, 128, |x, _| [(x * 2) as u8, (x * 2) as u8, 0, 255]);
        put(&d76, "textures/a_l.dds", &dds(&ramp));
        put(&d4, "textures/a_s.dds", &dds(&ramp));
        for i in 0..5 {
            let mut m76 = Bgsm::new(22);
            m76.lighting_texture = "a_l.dds".into();
            m76.smoothness = 1.0;
            put(
                &d76,
                &format!("materials/sign{i}.bgsm"),
                &Material::Bgsm(Box::new(m76)).to_bytes(),
            );
            let mut m4 = Bgsm::new(2);
            m4.smooth_spec_texture = "a_s.dds".into();
            m4.specular_enabled = true;
            m4.smoothness = 1.0;
            put(
                &d4,
                &format!("materials/sign{i}.bgsm"),
                &Material::Bgsm(Box::new(m4)).to_bytes(),
            );
        }
        let fo4 = DataSource::open("fo4", &d4, true).unwrap();
        let fo76 = DataSource::open("fo76", &d76, true).unwrap();
        let c = run(&fo4, &fo76, 0.3, usize::MAX, 1);
        assert_eq!(c.pairs_used, 5, "{:#?}", c.pairs);
        assert_eq!(c.pairs.iter().filter(|p| p.duplicate).count(), 4);
        let texels: u64 = c.gloss.n.iter().sum();
        assert_eq!(texels, (SIDE * SIDE) as u64);
    }

    /// Placeholder maps, a FO4 material without `_s`, and runaway scalars
    /// stay out of the fits they would distort.
    #[test]
    fn placeholders_and_runaway_scalars_stay_out() {
        let white = Image::filled(64, 64, [255, 255, 255, 255]);
        let ramp = Image::from_fn(64, 64, |x, _| [(x * 4) as u8, (x * 4) as u8, 0, 255]);
        assert!(placeholder(&white, 2));
        assert!(!placeholder(&ramp, 1));
        // The standard dielectric F0 (Default_r) is data.
        assert!(!placeholder(&Image::filled(64, 64, [10, 10, 10, 255]), 2));
        // A single-channel white _l decoded as (255, 0, 0).
        assert!(placeholder(&Image::filled(64, 64, [255, 0, 0, 255]), 1));
        assert!(!placeholder(&Image::filled(64, 64, [255, 0, 0, 255]), 2));

        let (d4, d76) = (crate::testutil::tempdir(), crate::testutil::tempdir());
        put(&d76, "textures/ramp_l.dds", &dds(&ramp));
        put(&d76, "textures/white_r.dds", &dds(&white));
        put(&d4, "textures/ramp_s.dds", &dds(&ramp));
        // (name, FO76 _r, FO4 _s, FO4 specular_mult, FO76 smoothness)
        for (name, r, s, mult, sm) in [
            ("banner", "white_r.dds", "ramp_s.dds", 1.0, 1.0),
            ("nos", "", "", 1.0, 1.0),
            ("hot", "", "ramp_s.dds", 10.0, 1.0),
            ("slick", "", "ramp_s.dds", 1.0, 10.0),
        ] {
            let mut m76 = Bgsm::new(22);
            m76.lighting_texture = "ramp_l.dds".into();
            m76.specular_texture = r.into();
            m76.smoothness = sm;
            put(
                &d76,
                &format!("materials/{name}.bgsm"),
                &Material::Bgsm(Box::new(m76)).to_bytes(),
            );
            let mut m4 = Bgsm::new(2);
            m4.smooth_spec_texture = s.into();
            m4.specular_enabled = true;
            m4.specular_mult = mult;
            m4.smoothness = 1.0;
            put(
                &d4,
                &format!("materials/{name}.bgsm"),
                &Material::Bgsm(Box::new(m4)).to_bytes(),
            );
        }
        let fo4 = DataSource::open("fo4", &d4, true).unwrap();
        let fo76 = DataSource::open("fo76", &d76, true).unwrap();
        let c = run(&fo4, &fo76, 0.3, usize::MAX, 1);
        let get = |n: &str| c.pairs.iter().find(|p| p.material.contains(n)).unwrap();
        let banner = get("banner");
        assert!(
            banner.gloss_used && !banner.spec_used && !banner.spec_d_used,
            "{banner:#?}"
        );
        assert_eq!(get("nos").skipped.as_deref(), Some("fo4 has no _s"));
        let hot = get("hot");
        assert!(
            hot.gloss_used && !hot.spec_used && !hot.spec_d_used,
            "{hot:#?}"
        );
        // A clamped FO76 smoothness says nothing about gloss or the
        // smoothness table; its F0 still feeds the F0 table.
        let slick = get("slick");
        assert!(
            !slick.gloss_used && slick.spec_used && !slick.spec_d_used,
            "{slick:#?}"
        );
        assert!(c.spec_dielectric.x.is_empty());
    }

    #[test]
    fn folds_keep_a_folder_together() {
        assert_eq!(
            fold_of("materials/a/x1.bgsm"),
            fold_of("materials/a/x2.bgsm")
        );
        let folds: std::collections::BTreeSet<u32> = (0..20)
            .map(|i| fold_of(&format!("materials/f{i}/x.bgsm")))
            .collect();
        assert_eq!(folds.len(), 2);
    }
}
