//! Fallout 4 reference profile: how bright, shiny and glossy each class of
//! surface is in the base game. Ported and converted materials are corrected
//! against it (see `lightfix`), so a FO76 rusty barrel ends up as shiny as a
//! FO4 rusty barrel instead of as shiny as a naive formula says.
//!
//! Measured per material class (from `classify::material_class`):
//! - diffuse luminance, linear, mean over opaque texels;
//! - effective specular level: mean `_s` red x `specular_mult`;
//! - effective gloss: mean `_s` green x `smoothness`;
//! - how often environment mapping is on, and the usual cubemap.
//!
//! Textures are sampled at a small mip level (64 px by default), so a full
//! Fallout 4 profile reads only the tail of each texture's mip chain.

use crate::classify::{self, Kind};
use crate::vfs::DataSource;
use nnv_formats::bgsm::{Bgsm, Material};
use nnv_formats::dds::{self, Dds, Image};
use nnv_formats::paths;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Summary statistics of one measurement.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Stat {
    /// Samples.
    pub n: usize,
    /// Mean.
    pub mean: f32,
    /// 10th percentile.
    pub p10: f32,
    /// Median.
    pub p50: f32,
    /// 90th percentile.
    pub p90: f32,
}

impl Stat {
    /// Statistics of a sample list (empty gives all zeros).
    pub fn of(mut v: Vec<f32>) -> Stat {
        v.retain(|x| x.is_finite());
        if v.is_empty() {
            return Stat::default();
        }
        v.sort_by(f32::total_cmp);
        let q = |p: f32| v[((v.len() - 1) as f32 * p).round() as usize];
        Stat {
            n: v.len(),
            mean: v.iter().sum::<f32>() / v.len() as f32,
            p10: q(0.1),
            p50: q(0.5),
            p90: q(0.9),
        }
    }

    /// Whether `x` lies in the p10..p90 band, widened by `slack` (0.1 = 10%).
    pub fn contains(&self, x: f32, slack: f32) -> bool {
        x >= self.p10 * (1.0 - slack) && x <= self.p90 * (1.0 + slack)
    }
}

/// Reference values for one material class.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClassProfile {
    /// Materials measured.
    pub materials: usize,
    /// Linear diffuse luminance.
    pub diffuse_luma: Stat,
    /// `_s` red mean x specular_mult.
    pub spec_level: Stat,
    /// `_s` green mean x smoothness.
    pub gloss: Stat,
    /// The material scalar alone.
    pub specular_mult: Stat,
    /// The material scalar alone.
    pub smoothness: Stat,
    /// Fraction of materials with environment mapping on.
    pub envmap_fraction: f32,
    /// Most used cubemaps (path relative to `textures\`), with counts.
    pub envmaps: Vec<(String, usize)>,
    /// Environment-map mask scale of the materials that have one on
    /// (absent in profiles made before it was measured).
    #[serde(default)]
    pub envmap_mask_scale: Stat,
    /// Fraction of materials that receive shadows (absent in profiles made
    /// before it was measured).
    #[serde(default)]
    pub receive_shadows_fraction: Option<f32>,
}

/// A reference profile.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Profile {
    /// Label of the measured source.
    pub source: String,
    /// Per class.
    pub classes: BTreeMap<String, ClassProfile>,
}

impl Profile {
    /// The profile for a class when it has at least `min` materials.
    pub fn class(&self, class: &str, min: usize) -> Option<&ClassProfile> {
        self.classes.get(class).filter(|c| c.materials >= min)
    }
}

/// Settings for building a profile.
#[derive(Debug, Clone)]
pub struct ProfileOptions {
    /// Largest mip edge to decode.
    pub sample_size: u32,
    /// Materials per class at most (evenly spaced by path, so runs repeat).
    pub max_per_class: usize,
    /// Ignore material paths whose class guess is below this confidence.
    pub min_confidence: f32,
}

impl Default for ProfileOptions {
    fn default() -> Self {
        ProfileOptions {
            sample_size: 64,
            max_per_class: 400,
            min_confidence: 0.5,
        }
    }
}

/// Decode the first mip level no larger than `max_edge` (or the smallest
/// level). Returns None for cubemaps, volumes and unreadable data.
pub fn sample(bytes: &[u8], max_edge: u32) -> Option<Image> {
    let d = Dds::parse(bytes).ok()?;
    if d.info.cubemap || d.info.depth > 1 {
        return None;
    }
    let mut level = 0;
    while level + 1 < d.info.mip_count.max(1) {
        let (w, h) = d.info.level_dims(level);
        if w.max(h) <= max_edge {
            break;
        }
        level += 1;
    }
    d.decode(0, level).ok()
}

/// Channel means of an image, in 0..1. Texels with alpha below 0.5 are
/// skipped when `opaque_only` and any texel is opaque.
pub fn channel_means(img: &Image, opaque_only: bool) -> [f32; 4] {
    let mut sum = [0f64; 4];
    let mut n = 0u64;
    let any_opaque = img.pixels().any(|p| p[3] >= 128);
    for p in img.pixels() {
        if opaque_only && any_opaque && p[3] < 128 {
            continue;
        }
        for c in 0..4 {
            sum[c] += p[c] as f64;
        }
        n += 1;
    }
    let n = n.max(1) as f64 * 255.0;
    [
        (sum[0] / n) as f32,
        (sum[1] / n) as f32,
        (sum[2] / n) as f32,
        (sum[3] / n) as f32,
    ]
}

/// Mean linear luminance of an sRGB-encoded colour image over opaque texels.
pub fn linear_luma(img: &Image) -> f32 {
    let any_opaque = img.pixels().any(|p| p[3] >= 128);
    let mut sum = 0f64;
    let mut n = 0u64;
    for p in img.pixels() {
        if any_opaque && p[3] < 128 {
            continue;
        }
        let l = |c: u8| dds::srgb_to_linear(c as f32 / 255.0);
        sum += (0.2126 * l(p[0]) + 0.7152 * l(p[1]) + 0.0722 * l(p[2])) as f64;
        n += 1;
    }
    (sum / n.max(1) as f64) as f32
}

/// Measurements of one material and its textures.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Measured {
    /// Linear diffuse luminance, when the diffuse texture was readable.
    pub diffuse_luma: Option<f32>,
    /// Mean `_s` red, when readable.
    pub spec_map: Option<f32>,
    /// Mean `_s` green, when readable.
    pub gloss_map: Option<f32>,
    /// `spec_map x specular_mult`.
    pub spec_level: Option<f32>,
    /// `gloss_map x smoothness`.
    pub gloss: Option<f32>,
}

/// Measure a FO4-style material from already decoded textures.
pub fn measure(m: &Bgsm, diffuse: Option<&Image>, smooth_spec: Option<&Image>) -> Measured {
    let diffuse_luma = diffuse.map(linear_luma);
    let s = smooth_spec.map(|i| channel_means(i, false));
    let spec_map = s.map(|c| c[0]);
    let gloss_map = s.map(|c| c[1]);
    let spec_on = if m.specular_enabled { 1.0 } else { 0.0 };
    Measured {
        diffuse_luma,
        spec_map,
        gloss_map,
        spec_level: spec_map.map(|r| r * m.specular_mult * spec_on),
        gloss: gloss_map.map(|g| g * m.smoothness),
    }
}

/// Read a texture named in a material, relative to `textures\`.
pub fn read_texture(source: &DataSource, material_path: &str, max_edge: u32) -> Option<Image> {
    if material_path.trim().is_empty() {
        return None;
    }
    let p = paths::under_root(material_path, "textures");
    sample(&source.read(&p).ok()?, max_edge)
}

struct Sample {
    class: &'static str,
    m: Measured,
    specular_mult: f32,
    smoothness: f32,
    receive_shadows: bool,
    envmap: Option<String>,
    envmap_mask_scale: f32,
}

/// Measure every `.bgsm` of a (Fallout 4) source.
pub fn build(source: &DataSource, opts: &ProfileOptions) -> Profile {
    let mut by_class: BTreeMap<&'static str, Vec<&String>> = BTreeMap::new();
    for p in source.files.keys() {
        if classify::kind(p) != Kind::Material || !p.ends_with(".bgsm") {
            continue;
        }
        let (class, conf) = classify::material_class(p);
        if conf >= opts.min_confidence {
            by_class.entry(class).or_default().push(p);
        }
    }
    let mut picked: Vec<(&'static str, &String)> = Vec::new();
    for (class, list) in &by_class {
        let step = (list.len() as f32 / opts.max_per_class.max(1) as f32).max(1.0);
        let mut i = 0.0f32;
        while (i as usize) < list.len() {
            picked.push((class, list[i as usize]));
            i += step;
        }
    }
    let samples: Vec<Sample> = picked
        .par_iter()
        .filter_map(|(class, path)| {
            let m = match Material::parse(&source.read(path).ok()?).ok()? {
                Material::Bgsm(b) => *b,
                Material::Bgem(_) => return None,
            };
            let d = read_texture(source, &m.diffuse_texture, opts.sample_size);
            let s = read_texture(source, &m.smooth_spec_texture, opts.sample_size);
            Some(Sample {
                class,
                m: measure(&m, d.as_ref(), s.as_ref()),
                specular_mult: m.specular_mult,
                smoothness: m.smoothness,
                receive_shadows: m.receive_shadows,
                envmap: m
                    .base
                    .environment_mapping
                    .then(|| paths::under_root(&m.envmap_texture, "textures")),
                envmap_mask_scale: m.base.environment_mapping_mask_scale,
            })
        })
        .collect();
    let mut grouped: BTreeMap<&'static str, Vec<&Sample>> = BTreeMap::new();
    for s in &samples {
        grouped.entry(s.class).or_default().push(s);
    }
    let classes = grouped
        .into_iter()
        .map(|(class, list)| {
            let col = |f: &dyn Fn(&Sample) -> Option<f32>| {
                Stat::of(list.iter().filter_map(|s| f(s)).collect())
            };
            let mut env: HashMap<&str, usize> = HashMap::new();
            for s in &list {
                if let Some(e) = &s.envmap {
                    *env.entry(e.as_str()).or_insert(0) += 1;
                }
            }
            let with_env: usize = env.values().sum();
            let mut envmaps: Vec<(String, usize)> =
                env.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
            envmaps.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            envmaps.truncate(3);
            (
                class.to_string(),
                ClassProfile {
                    materials: list.len(),
                    diffuse_luma: col(&|s| s.m.diffuse_luma),
                    spec_level: col(&|s| s.m.spec_level),
                    gloss: col(&|s| s.m.gloss),
                    specular_mult: col(&|s| Some(s.specular_mult)),
                    smoothness: col(&|s| Some(s.smoothness)),
                    envmap_fraction: with_env as f32 / list.len().max(1) as f32,
                    envmaps,
                    envmap_mask_scale: col(&|s| s.envmap.is_some().then_some(s.envmap_mask_scale)),
                    receive_shadows_fraction: Some(
                        list.iter().filter(|s| s.receive_shadows).count() as f32
                            / list.len().max(1) as f32,
                    ),
                },
            )
        })
        .collect();
    Profile {
        source: source.label.clone(),
        classes,
    }
}

/// Markdown table of a profile.
pub fn report_markdown(p: &Profile) -> String {
    let mut s = format!(
        "# Reference profile: {}\n\n| class | materials | diffuse luma p10/p50/p90 | spec level p10/p50/p90 | gloss p10/p50/p90 | envmap on | envmap mask p50 | usual cubemap |\n|---|---|---|---|---|---|---|---|\n",
        p.source
    );
    let t = |st: &Stat| format!("{:.3} / {:.3} / {:.3}", st.p10, st.p50, st.p90);
    for (k, c) in &p.classes {
        s.push_str(&format!(
            "| {k} | {} | {} | {} | {} | {:.0}% | {:.2} | {} |\n",
            c.materials,
            t(&c.diffuse_luma),
            t(&c.spec_level),
            t(&c.gloss),
            c.envmap_fraction * 100.0,
            c.envmap_mask_scale.p50,
            c.envmaps.first().map(|e| e.0.as_str()).unwrap_or("-")
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::tempdir;
    use nnv_formats::dds::{Format, MipFilter};

    fn put(root: &std::path::Path, rel: &str, bytes: &[u8]) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    }

    #[test]
    fn stat_quantiles() {
        let s = Stat::of((1..=11).map(|x| x as f32).collect());
        assert_eq!((s.n, s.p10, s.p50, s.p90), (11, 2.0, 6.0, 10.0));
        assert!((s.mean - 6.0).abs() < 1e-6);
        assert!(s.contains(10.5, 0.1) && !s.contains(1.0, 0.1));
    }

    #[test]
    fn profiles_metal_materials_from_their_textures() {
        let dir = tempdir();
        for (i, (spec, gloss)) in [(200u8, 150u8), (180, 120), (220, 170)].iter().enumerate() {
            let mut m = Bgsm::new(2);
            m.diffuse_texture = format!("SetDressing\\Metal{i}_d.dds");
            m.smooth_spec_texture = format!("SetDressing\\Metal{i}_s.dds");
            m.specular_mult = 1.0;
            m.smoothness = 1.0;
            m.base.environment_mapping = true;
            m.base.environment_mapping_mask_scale = 0.25 * (i + 1) as f32;
            m.envmap_texture = "Shared\\Cubemaps\\TestCube.dds".into();
            put(
                &dir,
                &format!("Materials/SetDressing/Metal{i}.bgsm"),
                &Material::Bgsm(Box::new(m)).to_bytes(),
            );
            let d = Image::filled(128, 128, [128, 128, 128, 255]);
            put(
                &dir,
                &format!("Textures/SetDressing/Metal{i}_d.dds"),
                &Dds::encode(&d, Format::Bc1, MipFilter::Srgb, true).unwrap(),
            );
            let s = Image::filled(128, 128, [*spec, *gloss, 0, 255]);
            put(
                &dir,
                &format!("Textures/SetDressing/Metal{i}_s.dds"),
                &Dds::encode(&s, Format::Bc5, MipFilter::Linear, true).unwrap(),
            );
        }
        let src = DataSource::open("fo4", &dir, true).unwrap();
        let p = build(&src, &ProfileOptions::default());
        let metal = &p.classes["metal"];
        assert_eq!(metal.materials, 3);
        // sRGB 128 is about 0.216 linear.
        assert!(
            (metal.diffuse_luma.p50 - 0.216).abs() < 0.01,
            "{:?}",
            metal.diffuse_luma
        );
        assert!(
            (metal.spec_level.p50 - 200.0 / 255.0).abs() < 0.02,
            "{:?}",
            metal.spec_level
        );
        assert!(
            (metal.gloss.p50 - 150.0 / 255.0).abs() < 0.02,
            "{:?}",
            metal.gloss
        );
        assert_eq!(metal.envmap_fraction, 1.0);
        assert_eq!(metal.envmap_mask_scale.p50, 0.5);
        assert_eq!(metal.envmaps[0].0, "textures/shared/cubemaps/testcube.dds");
        assert!(report_markdown(&p).contains("| metal | 3 |"));
    }
}
