//! Fallout 76 to Fallout 4 material and texture converter.
//!
//! Fallout 76 materials (BGSM/BGEM versions 20-22) are physically based:
//! `_l` holds smoothness (red) and ambient occlusion (green), `_r` holds the
//! reflectance F0 as plain values (mostly BC4; see `f0_image`). Fallout 4 (BGSM/BGEM version 2) uses a
//! Phong-style model with one `_s` map: specular level in red, gloss in green.
//!
//! What this does per material:
//! - `_s` red = sqrt(luminance of linear F0): 0.2 for a 0.04 dielectric, about
//!   0.9 for bright metal. A starting point; `lightfix` then scales the
//!   material's `specular_mult` into the FO4 class band.
//! - `_s` green = smoothness x material smoothness, either unchanged
//!   (default) or through a GGX-to-Phong curve (`--gloss-curve ggx`).
//! - With `--calibration` (from `nnv calibrate76`), both channels come from
//!   tables fitted on assets Fallout 4 and Fallout 76 both ship instead:
//!   gloss from smoothness; specular from smoothness on non-metal texels
//!   and from F0 on metal ones.
//! - Diffuse x (1 - F0 luminance), in linear light. Fallout 76 lerps diffuse
//!   toward the reflection by Fresnel(F0), so metal albedo barely shows there;
//!   kept at full strength under FO4's model, metals glow like plastic.
//! - Optional AO bake into diffuse (`ao_strength`), since FO4 has no AO slot.
//! - Specular colour = mean F0 hue of the metal texels (white when few).
//! - Normal, glow and other maps are copied unchanged.
//!
//! Everything is written under a prefix folder (`materials\NNV76\...`,
//! `textures\NNV76\...`) so nothing can overwrite a Fallout 4 file with the
//! same path. Meshes must point at the new paths: convert them with a NIF
//! 155-to-130 tool first, then run `nnv nif retarget`.

use crate::classify;
use crate::lightfix::{self, FixOptions};
use crate::profile::Profile;
use crate::vfs::DataSource;
use anyhow::{Result, bail};
use nnv_formats::bgsm::{Bgem, Bgsm, Material};
use nnv_formats::dds::{self, Dds, Format, Image, MipFilter};
use nnv_formats::paths;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// How FO76 smoothness becomes FO4 gloss.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlossCurve {
    /// Gloss = smoothness.
    Linear,
    /// Match the highlight width: GGX roughness (1 - s)^2 gives a Blinn-Phong
    /// exponent 2/a^2 - 2, and FO4's exponent is taken as 2^(9 x gloss) (the
    /// approximation fo76utils uses). Unverified against the FO4 shader.
    GgxToPhong,
}

/// Settings.
#[derive(Debug, Clone)]
pub struct ConvertOptions {
    /// Folder inserted after `materials\` and `textures\`.
    pub prefix: String,
    /// Smoothness to gloss mapping.
    pub gloss_curve: GlossCurve,
    /// 0 = no AO bake, 1 = multiply diffuse by AO fully.
    pub ao_strength: f32,
    /// Linear F0 luminance at and above which a texel counts as metal.
    pub metal_f0: f32,
    /// Lighting correction against a FO4 profile, when given.
    pub fix: FixOptions,
    /// Tables fitted by `nnv calibrate76` on assets both games ship. When
    /// set, they replace `spec_from_f0` and the gloss curve.
    pub calibration: Option<std::sync::Arc<crate::calibrate76::Calibration>>,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        ConvertOptions {
            prefix: "NNV76".into(),
            gloss_curve: GlossCurve::Linear,
            ao_strength: 0.0,
            metal_f0: crate::calibrate76::METAL_F0,
            fix: FixOptions::default(),
            calibration: None,
        }
    }
}

/// FO4 gloss for a FO76 smoothness.
pub fn gloss_from_smoothness(s: f32, curve: GlossCurve) -> f32 {
    let s = s.clamp(0.0, 1.0);
    match curve {
        GlossCurve::Linear => s,
        GlossCurve::GgxToPhong => {
            let r = 1.0 - s;
            if r <= 1e-4 {
                return 1.0;
            }
            let a = r * r;
            let n = 2.0 / (a * a) - 2.0;
            (n.max(1.0).log2() / 9.0).clamp(0.0, 1.0)
        }
    }
}

/// FO4 specular level for a linear F0 luminance.
pub fn spec_from_f0(f0: f32) -> f32 {
    f0.max(0.0).sqrt().min(1.0)
}

fn lum(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn f0_at(r: Option<&Image>, x: u32, y: u32) -> [f32; 3] {
    match r {
        Some(r) => {
            let p = r.get(x, y);
            let c = |v: u8| v as f32 / 255.0;
            [c(p[0]), c(p[1]), c(p[2])]
        }
        None => [0.04; 3],
    }
}

/// A decoded FO76 `_r` map as linear F0 x 255. Most `_r` maps are BC4,
/// which has no sRGB form, and store F0 as plain values: the common
/// dielectric byte is 10, 10/255 = 0.039, the textbook 0.04. Only a map
/// whose format is labelled sRGB is linearised. `calibrate76` and
/// `convert76` both read F0 through this, so its tables line up.
pub fn f0_image(bytes: &[u8], img: Image) -> Image {
    let srgb = dds::parse_header(bytes).is_ok_and(|h| h.format.is_srgb());
    if !srgb {
        return img;
    }
    let mut out = img;
    for p in out.pixels_mut() {
        for c in p.iter_mut().take(3) {
            *c = (dds::srgb_to_linear(*c as f32 / 255.0) * 255.0).round() as u8;
        }
    }
    out
}

/// Converted texture data for one material.
#[derive(Debug, Clone)]
pub struct Textures {
    /// Diffuse after metal darkening and AO, when there was one.
    pub diffuse: Option<Image>,
    /// True when the diffuse differs from the input (else copy the original).
    pub diffuse_changed: bool,
    /// The FO4 `_s` map.
    pub smooth_spec: Image,
    /// Share of `_s` texels counted as metal.
    pub metal_fraction: f32,
    /// Specular colour for the material, sRGB 0..1.
    pub spec_color: [f32; 3],
}

/// Build FO4 maps from FO76 ones. `smoothness_scale` is the FO76 material's
/// smoothness scalar, baked into the map.
pub fn convert_textures(
    diffuse: Option<&Image>,
    lighting: Option<&Image>,
    reflect: Option<&Image>,
    smoothness_scale: f32,
    opts: &ConvertOptions,
) -> Textures {
    let (w, h) = lighting
        .or(reflect)
        .map(|i| (i.width, i.height))
        .unwrap_or((64, 64));
    let l = lighting.map(|i| i.resize(w, h));
    let r = reflect.map(|i| i.resize(w, h));
    let mut metal = 0u64;
    let mut metal_f0 = [0f64; 3];
    let smooth_spec = Image::from_fn(w, h, |x, y| {
        let f0 = f0_at(r.as_ref(), x, y);
        let fl = lum(f0);
        if fl >= opts.metal_f0 {
            metal += 1;
            for c in 0..3 {
                metal_f0[c] += f0[c] as f64;
            }
        }
        let s = l.as_ref().map_or(1.0, |l| l.get(x, y)[0] as f32 / 255.0) * smoothness_scale;
        let cal = opts.calibration.as_deref();
        let s = s.clamp(0.0, 1.0);
        let g = cal
            .and_then(|c| c.gloss.at(s))
            .unwrap_or_else(|| gloss_from_smoothness(s, opts.gloss_curve));
        let sp = cal
            .and_then(|c| c.spec_at(fl, s))
            .unwrap_or_else(|| spec_from_f0(fl));
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        [q(sp), q(g), 0, 255]
    });
    let metal_fraction = metal as f32 / (w as u64 * h as u64).max(1) as f32;
    let spec_color = if metal_fraction >= 0.05 {
        let m = metal_f0.map(|v| (v / metal as f64) as f32);
        let mx = m.iter().copied().fold(1e-6, f32::max);
        m.map(|v| dds::linear_to_srgb(v / mx))
    } else {
        [1.0; 3]
    };

    let mut diffuse_changed = false;
    let diffuse = diffuse.map(|d| {
        let r = reflect.map(|i| i.resize(d.width, d.height));
        let l = (opts.ao_strength > 0.0)
            .then(|| lighting.map(|i| i.resize(d.width, d.height)))
            .flatten();
        let mut out = d.clone();
        for y in 0..d.height {
            for x in 0..d.width {
                let mut factor = 1.0 - lum(f0_at(r.as_ref(), x, y));
                if r.is_none() {
                    factor = 1.0;
                }
                if let Some(l) = &l {
                    let ao = l.get(x, y)[1] as f32 / 255.0;
                    factor *= 1.0 - opts.ao_strength * (1.0 - ao);
                }
                let mut p = d.get(x, y);
                for c in p.iter_mut().take(3) {
                    let v = dds::srgb_to_linear(*c as f32 / 255.0) * factor;
                    let n = (dds::linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8;
                    if n.abs_diff(*c) > 1 {
                        diffuse_changed = true;
                    }
                    *c = n;
                }
                out.set(x, y, p);
            }
        }
        out
    });
    Textures {
        diffuse,
        diffuse_changed,
        smooth_spec,
        metal_fraction,
        spec_color,
    }
}

/// `textures/x/y.dds` to `textures/<prefix>/x/y.dds` (canonical, lowercase).
pub fn retarget(prefix: &str, canonical: &str) -> String {
    let prefix = prefix.to_ascii_lowercase();
    match canonical.split_once('/') {
        Some((root, rest)) if rest.starts_with(&format!("{prefix}/")) => format!("{root}/{rest}"),
        Some((root, rest)) => format!("{root}/{prefix}/{rest}"),
        None => canonical.to_string(),
    }
}

/// A canonical `textures/...` path as a material stores it (no `textures\`).
pub fn material_string(canonical: &str) -> String {
    paths::to_game(canonical.strip_prefix("textures/").unwrap_or(canonical))
}

/// Copy the fields both versions share and list what FO4 cannot express.
pub fn convert_bgsm(m: &Bgsm) -> (Bgsm, Vec<String>) {
    let mut o = Bgsm::new(2);
    let mut notes = Vec::new();
    o.base = m.base.clone();
    o.base.version = 2;
    o.diffuse_texture = m.diffuse_texture.clone();
    o.normal_texture = m.normal_texture.clone();
    o.greyscale_texture = m.greyscale_texture.clone();
    o.glow_texture = m.glow_texture.clone();
    o.wrinkles_texture = m.wrinkles_texture.clone();
    o.enable_editor_alpha_ref = m.enable_editor_alpha_ref;
    o.specular_enabled = true;
    o.specular_mult = 1.0;
    o.smoothness = 1.0;
    o.fresnel_power = m.fresnel_power;
    o.wetness_spec_scale = m.wetness_spec_scale;
    o.wetness_spec_power_scale = m.wetness_spec_power_scale;
    o.wetness_spec_minvar = m.wetness_spec_minvar;
    o.wetness_fresnel_power = m.wetness_fresnel_power;
    o.wetness_metalness = m.wetness_metalness;
    o.aniso_lighting = m.aniso_lighting;
    o.emit_enabled = m.emit_enabled;
    o.emittance_color = m.emittance_color;
    o.emittance_mult = m.emittance_mult;
    o.model_space_normals = m.model_space_normals;
    o.external_emittance = m.external_emittance;
    o.receive_shadows = m.receive_shadows;
    o.hide_secret = m.hide_secret;
    o.cast_shadows = m.cast_shadows;
    o.dissolve_fade = m.dissolve_fade;
    o.assume_shadowmask = m.assume_shadowmask;
    o.glowmap = m.glowmap;
    o.hair = m.hair;
    o.hair_tint_color = m.hair_tint_color;
    o.tree = m.tree;
    o.facegen = m.facegen;
    o.skin_tint = m.skin_tint;
    o.grayscale_to_palette_scale = m.grayscale_to_palette_scale;
    o.skew_specular_alpha = m.skew_specular_alpha;
    let mut drop = |cond: bool, what: &str| {
        if cond {
            notes.push(format!("dropped:{what}"));
        }
    };
    drop(!m.flow_texture.is_empty(), "flow_texture");
    drop(
        !m.distance_field_alpha_texture.is_empty(),
        "distance_field_alpha_texture",
    );
    drop(
        m.translucency,
        "translucency (FO4 v2 has only rim/back/subsurface lighting)",
    );
    drop(m.tessellate, "tessellation");
    drop(m.use_adaptive_emissive, "adaptive_emissive");
    drop(m.terrain, "terrain");
    drop(!m.root_material_path.is_empty(), "root_material_path");
    (o, notes)
}

/// BGEM v20-22 to v2.
pub fn convert_bgem(m: &Bgem) -> (Bgem, Vec<String>) {
    let mut o = Bgem::new(2);
    let mut notes = Vec::new();
    o.base = m.base.clone();
    o.base.version = 2;
    // Version 2 keeps the env-map switch in Base.
    o.base.environment_mapping = m.environment_mapping;
    o.base.environment_mapping_mask_scale = m.environment_mapping_mask_scale;
    o.base_texture = m.base_texture.clone();
    o.grayscale_texture = m.grayscale_texture.clone();
    o.envmap_texture = m.envmap_texture.clone();
    o.normal_texture = m.normal_texture.clone();
    o.envmap_mask_texture = m.envmap_mask_texture.clone();
    o.blood_enabled = m.blood_enabled;
    o.effect_lighting_enabled = m.effect_lighting_enabled;
    o.falloff_enabled = m.falloff_enabled;
    o.falloff_color_enabled = m.falloff_color_enabled;
    o.grayscale_to_palette_alpha = m.grayscale_to_palette_alpha;
    o.soft_enabled = m.soft_enabled;
    o.base_color = m.base_color;
    o.base_color_scale = m.base_color_scale;
    o.falloff_start_angle = m.falloff_start_angle;
    o.falloff_stop_angle = m.falloff_stop_angle;
    o.falloff_start_opacity = m.falloff_start_opacity;
    o.falloff_stop_opacity = m.falloff_stop_opacity;
    o.lighting_influence = m.lighting_influence;
    o.envmap_min_lod = m.envmap_min_lod;
    o.soft_depth = m.soft_depth;
    for (cond, what) in [
        (!m.specular_texture.is_empty(), "specular_texture"),
        (!m.lighting_texture.is_empty(), "lighting_texture"),
        (
            !m.glow_texture.is_empty(),
            "glow_texture (v2 BGEM has no slot)",
        ),
        (m.glass_enabled, "glass"),
        (m.effect_pbr_specular, "effect_pbr_specular"),
    ] {
        if cond {
            notes.push(format!("dropped:{what}"));
        }
    }
    (o, notes)
}

/// One converted material.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Row {
    /// Fallout 76 material path.
    pub material: String,
    /// Written material path.
    pub output: String,
    /// `bgsm` or `bgem`.
    pub kind: String,
    /// Class guess used for lighting correction.
    pub class: String,
    /// Share of texels treated as metal.
    pub metal_fraction: f32,
    /// Files written, canonical paths.
    pub written: Vec<String>,
    /// Fields that could not be carried over.
    pub notes: Vec<String>,
    /// Lighting check findings.
    pub findings: Vec<String>,
    /// Lighting fix applied.
    pub fix: lightfix::Fix,
    /// Set when the material failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn write_file(out_root: &Path, canonical: &str, bytes: &[u8]) -> Result<()> {
    crate::vfs::write_atomic(out_root, canonical, bytes)
}

fn load(src: &DataSource, material_tex: &str) -> Option<(String, Vec<u8>)> {
    if material_tex.trim().is_empty() {
        return None;
    }
    let p = paths::under_root(material_tex, "textures");
    let b = src.read(&p).ok()?;
    Some((p, b))
}

fn decode(bytes: &[u8]) -> Result<Image> {
    let d = Dds::parse(bytes)?;
    Ok(d.decode(0, 0)?)
}

/// Copy a texture under the prefix unchanged; returns the material string.
/// A Fallout 76 texture made readable the way Fallout 4 reads textures.
///
/// - Signed BC4/BC5 (nearly every FO76 normal map is BC5_SNORM) becomes
///   unsigned: no FO4 texture is signed, and FO4's shaders unpack normals
///   as `2x - 1` from unsigned values, so a signed map comes out tilted.
///   Mips are rebuilt from the top level.
/// - sRGB formats are relabelled plain with the same bits: FO4 ships no
///   sRGB textures, so its shaders expect gamma-space values, and an sRGB
///   label would make the GPU hand them linear ones (darker).
///
/// Anything else, or a file that doesn't parse, comes back unchanged.
pub fn fo4_texture(bytes: &[u8]) -> (Vec<u8>, Option<String>) {
    let Ok(dds) = Dds::parse(bytes) else {
        return (bytes.to_vec(), None);
    };
    let f = dds.info.format;
    let unsigned = match f {
        Format::Bc5Snorm => Some(Format::Bc5),
        Format::Bc4Snorm => Some(Format::Bc4),
        _ => None,
    };
    if let Some(to) = unsigned {
        if dds.info.cubemap || dds.info.depth > 1 {
            return (bytes.to_vec(), Some(format!("left_signed:{}", f.name())));
        }
        let rebuilt = dds
            .decode(0, 0)
            .and_then(|img| Dds::encode(&img, to, MipFilter::Linear, dds.info.mip_count > 1));
        return match rebuilt {
            Ok(b) => (b, Some(format!("unsigned:{}->{}", f.name(), to.name()))),
            Err(e) => (
                bytes.to_vec(),
                Some(format!("left_signed:{}:{e}", f.name())),
            ),
        };
    }
    if f.is_srgb() {
        let mut d = dds;
        d.info.format = f.with_srgb(false);
        if let Ok(b) = d.to_bytes() {
            return (
                b,
                Some(format!("plain:{}->{}", f.name(), d.info.format.name())),
            );
        }
    }
    (bytes.to_vec(), None)
}

fn copy_tex(src: &DataSource, out_root: &Path, tex: &str, prefix: &str, row: &mut Row) -> String {
    match load(src, tex) {
        Some((p, b)) => {
            let to = retarget(prefix, &p);
            let (b, note) = fo4_texture(&b);
            if let Some(n) = note {
                row.notes.push(format!("{n}:{to}"));
            }
            match write_file(out_root, &to, &b) {
                Ok(()) => row.written.push(to.clone()),
                Err(e) => row.notes.push(format!("write_failed:{to}:{e}")),
            }
            material_string(&to)
        }
        None => {
            if !tex.trim().is_empty() {
                row.notes.push(format!(
                    "missing_input:{}",
                    paths::under_root(tex, "textures")
                ));
            }
            tex.to_string()
        }
    }
}

/// A material's path without `materials/` and `.bgsm` (`a/b`).
fn material_rel(material: &str) -> String {
    let p = paths::normalize(material);
    let p = p.strip_prefix("materials/").unwrap_or(&p);
    p.strip_suffix(".bgsm").unwrap_or(p).to_string()
}

/// A tag for textures that must be told apart per material: the material's
/// name and a hash of its whole path (`materials/a/b.bgsm` -> `b_1c2d3e4f`),
/// so materials of the same name in other folders never share it.
fn material_tag(material: &str) -> String {
    let rel = material_rel(material);
    let name = rel.rsplit('/').next().unwrap_or(&rel);
    // FNV-1a, 32 bit: stable across runs and platforms.
    let h = rel.bytes().fold(0x811c_9dc5u32, |h, b| {
        (h ^ b as u32).wrapping_mul(0x0100_0193)
    });
    format!("{name}_{h:08x}")
}

/// `dir/x_d.dds` with `suffix` "_d" and tag `t` -> `dir/x_t_d.dds`.
fn tagged(path: &str, suffix: &str, tag: &str) -> String {
    let stem = path.strip_suffix(".dds").unwrap_or(path);
    let stem = stem.strip_suffix(suffix).unwrap_or(stem);
    format!("{stem}_{tag}{suffix}.dds")
}

fn s_name_for(material: &str, m: &Bgsm) -> String {
    let base = if !m.lighting_texture.trim().is_empty() {
        &m.lighting_texture
    } else if !m.diffuse_texture.trim().is_empty() {
        &m.diffuse_texture
    } else {
        // No texture to name it after: name it after the material.
        return format!("textures/{}_s.dds", material_rel(material));
    };
    let p = paths::under_root(base, "textures");
    let stem = p.trim_end_matches(".dds");
    let stem = ["_l", "_d", "_r"]
        .iter()
        .find_map(|s| stem.strip_suffix(s))
        .unwrap_or(stem);
    format!("{stem}_s.dds")
}

fn convert_one(
    src: &DataSource,
    material: &str,
    out_root: &Path,
    prof: Option<&Profile>,
    shared: &Shared,
    opts: &ConvertOptions,
) -> Result<Row> {
    let mut row = Row {
        material: material.to_string(),
        output: retarget(&opts.prefix, material),
        class: classify::material_class(material).0.to_string(),
        ..Default::default()
    };
    let parsed = Material::parse(&src.read(material)?)?;
    if parsed.version() < 20 {
        bail!("version {} is not a Fallout 76 material", parsed.version());
    }
    let out_bytes = match parsed {
        Material::Bgem(m) => {
            row.kind = "bgem".into();
            let (mut o, notes) = convert_bgem(&m);
            row.notes = notes;
            for t in [
                &mut o.base_texture,
                &mut o.grayscale_texture,
                &mut o.envmap_texture,
                &mut o.normal_texture,
                &mut o.envmap_mask_texture,
            ] {
                *t = copy_tex(src, out_root, &t.clone(), &opts.prefix, &mut row);
            }
            Material::Bgem(Box::new(o)).to_bytes()
        }
        Material::Bgsm(m) => {
            row.kind = "bgsm".into();
            let (mut o, notes) = convert_bgsm(&m);
            row.notes = notes;
            let d_in = load(src, &m.diffuse_texture);
            let l_in = load(src, &m.lighting_texture);
            let r_in = load(src, &m.specular_texture);
            let n_in = load(src, &m.normal_texture);
            let d_img = d_in.as_ref().map(|(_, b)| decode(b)).transpose()?;
            let l_img = l_in.as_ref().map(|(_, b)| decode(b)).transpose()?;
            let r_img = r_in
                .as_ref()
                .map(|(_, b)| decode(b).map(|i| f0_image(b, i)))
                .transpose()?;
            let n_img = n_in.as_ref().and_then(|(_, b)| profile_sample(b));
            for (t, label) in [(&l_in, "lighting (_l)"), (&r_in, "reflectance (_r)")] {
                if t.is_none() {
                    row.notes.push(format!("no_input:{label}"));
                }
            }
            let mut tex = convert_textures(
                d_img.as_ref(),
                l_img.as_ref(),
                r_img.as_ref(),
                m.smoothness,
                opts,
            );
            row.metal_fraction = tex.metal_fraction;
            o.specular_color = tex.spec_color;
            let s_name = s_name_for(material, &m);
            let mut s_path = retarget(&opts.prefix, &s_name);
            if shared.smooth_spec.contains(&s_name) {
                // Other materials build this map from other inputs.
                s_path = tagged(&s_path, "_s", &material_tag(material));
            }
            o.smooth_spec_texture = material_string(&s_path);

            if let Some(p) = prof {
                let a = lightfix::assess(
                    &o,
                    tex.diffuse.as_ref(),
                    Some(&tex.smooth_spec),
                    n_img.as_ref(),
                    &row.class,
                    p,
                    &opts.fix,
                );
                lightfix::apply(&mut o, &a.fix);
                if let (Some(scale), Some(d)) = (a.fix.diffuse_scale, tex.diffuse.as_mut()) {
                    lightfix::scale_diffuse(d, scale);
                    tex.diffuse_changed = true;
                }
                // Missing-file findings refer to the not-yet-written outputs.
                row.findings = a
                    .findings
                    .into_iter()
                    .filter(|f| !f.ends_with("_file"))
                    .collect();
                row.fix = a.fix;
            }

            // Diffuse: re-encode only when the pixels changed.
            if let Some((d_path, d_bytes)) = &d_in {
                let mut to = retarget(&opts.prefix, d_path);
                if tex.diffuse_changed && shared.diffuse.contains(d_path) {
                    // Another material darkens the same diffuse differently.
                    to = tagged(&to, "_d", &material_tag(material));
                }
                let bytes = match (&tex.diffuse, tex.diffuse_changed) {
                    (Some(img), true) => {
                        let alpha = img.pixels().any(|p| p[3] < 255);
                        let f = if alpha { Format::Bc3 } else { Format::Bc1 };
                        Dds::encode(img, f, MipFilter::Srgb, true)?
                    }
                    _ => {
                        let (b, note) = fo4_texture(d_bytes);
                        if let Some(n) = note {
                            row.notes.push(format!("{n}:{to}"));
                        }
                        b
                    }
                };
                write_file(out_root, &to, &bytes)?;
                row.written.push(to.clone());
                o.diffuse_texture = material_string(&to);
            } else if !m.diffuse_texture.trim().is_empty() {
                row.notes.push("missing_input:diffuse".into());
            }
            write_file(
                out_root,
                &s_path,
                &Dds::encode(&tex.smooth_spec, Format::Bc5, MipFilter::Linear, true)?,
            )?;
            row.written.push(s_path);
            for t in [
                &mut o.normal_texture,
                &mut o.greyscale_texture,
                &mut o.glow_texture,
                &mut o.wrinkles_texture,
            ] {
                *t = copy_tex(src, out_root, &t.clone(), &opts.prefix, &mut row);
            }
            if let Some(cube) = row.fix.envmap.as_ref() {
                row.notes.push(format!("envmap_from_fo4_profile:{cube}"));
            }
            Material::Bgsm(Box::new(o)).to_bytes()
        }
    };
    write_file(out_root, &row.output, &out_bytes)?;
    row.written.push(row.output.clone());
    Ok(row)
}

fn profile_sample(bytes: &[u8]) -> Option<Image> {
    crate::profile::sample(bytes, 256)
}

/// Convert a list of Fallout 76 material paths (canonical). Files go under
/// `out_root` with their canonical (lowercase) paths.
pub fn run(
    src: &DataSource,
    materials: &[String],
    out_root: &Path,
    prof: Option<&Profile>,
    opts: &ConvertOptions,
) -> Vec<Row> {
    // Output textures that several materials would build from different
    // inputs: a diffuse darkened by other _l/_r maps or another class's
    // lighting fix, a _s map from other textures or smoothness. Those get a
    // name per material, so no material shows another's result.
    let mut d_users: BTreeMap<String, BTreeSet<(String, String, String, u32)>> = BTreeMap::new();
    let mut s_users: BTreeMap<String, BTreeSet<(String, String, String, u32)>> = BTreeMap::new();
    for m in materials {
        if let Ok(Material::Bgsm(b)) = src.read(m).and_then(|b| Ok(Material::parse(&b)?)) {
            let (d, l, r) = (
                paths::under_root(&b.diffuse_texture, "textures"),
                normalize(&b.lighting_texture),
                normalize(&b.specular_texture),
            );
            // The class only changes the diffuse when lighting is fixed.
            let class = match prof {
                Some(_) => classify::material_class(m).0.to_string(),
                None => String::new(),
            };
            d_users.entry(d.clone()).or_default().insert((
                l.clone(),
                r.clone(),
                class,
                b.smoothness.to_bits(),
            ));
            s_users
                .entry(s_name_for(m, &b))
                .or_default()
                .insert((d, l, r, b.smoothness.to_bits()));
        }
    }
    let shared = Shared {
        diffuse: many(d_users),
        smooth_spec: many(s_users),
    };
    let mut rows: Vec<Row> = materials
        .par_iter()
        .map(|m| {
            convert_one(src, m, out_root, prof, &shared, opts).unwrap_or_else(|e| Row {
                material: m.clone(),
                error: Some(format!("{e:#}")),
                ..Default::default()
            })
        })
        .collect();
    rows.sort_by(|a, b| a.material.cmp(&b.material));
    rows
}

fn normalize(p: &str) -> String {
    paths::normalize(p)
}

/// Keys used with more than one distinct value.
fn many<T>(m: BTreeMap<String, BTreeSet<T>>) -> BTreeSet<String> {
    m.into_iter()
        .filter(|(_, v)| v.len() > 1)
        .map(|(k, _)| k)
        .collect()
}

/// Output texture paths more than one material would write differently.
#[derive(Debug, Default)]
pub struct Shared {
    /// Diffuse maps (input paths).
    pub diffuse: BTreeSet<String>,
    /// `_s` maps (names before the prefix is applied).
    pub smooth_spec: BTreeSet<String>,
}

/// Materials used by a list of Fallout 76 meshes (canonical paths), read
/// from their shader properties.
pub fn materials_of_meshes(src: &DataSource, meshes: &[String]) -> (Vec<String>, Vec<String>) {
    let mut out = BTreeSet::new();
    let mut errors = Vec::new();
    for m in meshes {
        match src
            .read(m)
            .and_then(|b| Ok(nnv_formats::nif::Nif::parse(&b)?))
        {
            Ok(n) => {
                for mat in n.summary().materials {
                    out.insert(paths::under_root(&mat, "materials"));
                }
            }
            Err(e) => errors.push(format!("{m}: {e:#}")),
        }
    }
    (out.into_iter().collect(), errors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_normal_maps_become_unsigned_and_srgb_is_relabelled() {
        // A signed BC5 file: any BC5 payload relabelled BC5_SNORM.
        let mut img = Image::filled(16, 16, [0, 0, 0, 255]);
        for (i, p) in img.pixels_mut().enumerate() {
            p[0] = (i * 7 % 256) as u8;
            p[1] = (i * 13 % 256) as u8;
        }
        let mut d =
            Dds::parse(&Dds::encode(&img, Format::Bc5, MipFilter::Linear, true).unwrap()).unwrap();
        d.info.format = Format::Bc5Snorm;
        let signed = d.to_bytes().unwrap();
        let want = Dds::parse(&signed).unwrap().decode(0, 0).unwrap();
        let (out, note) = fo4_texture(&signed);
        let o = Dds::parse(&out).unwrap();
        assert_eq!(o.info.format, Format::Bc5);
        assert_eq!(o.info.mip_count, 5);
        assert!(note.unwrap().starts_with("unsigned:BC5_SNORM"));
        let got = o.decode(0, 0).unwrap();
        for (a, b) in got.pixels().zip(want.pixels()) {
            for c in 0..2 {
                assert!((a[c] as i32 - b[c] as i32).abs() <= 2, "{a:?} {b:?}");
            }
        }

        let srgb = Dds::encode(&img, Format::Bc1Srgb, MipFilter::Srgb, true).unwrap();
        let (out, note) = fo4_texture(&srgb);
        let (a, b) = (Dds::parse(&out).unwrap(), Dds::parse(&srgb).unwrap());
        assert_eq!(a.info.format, Format::Bc1);
        assert_eq!(a.data, b.data);
        assert!(note.unwrap().starts_with("plain:"));

        let plain = Dds::encode(&img, Format::Bc1, MipFilter::Srgb, true).unwrap();
        assert_eq!(fo4_texture(&plain), (plain.clone(), None));
        assert_eq!(fo4_texture(b"not a dds"), (b"not a dds".to_vec(), None));
    }
    use crate::profile::{ClassProfile, Stat};
    use crate::testutil::tempdir;

    fn put(root: &Path, rel: &str, bytes: &[u8]) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    }

    #[test]
    fn calibration_tables_replace_the_formulas() {
        use crate::calibrate76::{Calibration, Table};
        let l = Image::from_fn(4, 1, |x, _| [(x * 80) as u8, 255, 0, 255]);
        let cal = Calibration {
            gloss: Table {
                x: vec![0.0, 1.0],
                y: vec![0.0, 0.6],
                n: vec![100, 100],
            },
            spec: Table {
                x: vec![0.0, 1.0],
                y: vec![0.5, 0.5],
                n: vec![100, 100],
            },
            ..Default::default()
        };
        let opts = ConvertOptions {
            calibration: Some(std::sync::Arc::new(cal)),
            ..Default::default()
        };
        let t = convert_textures(None, Some(&l), None, 1.0, &opts);
        for x in 0..4 {
            let p = t.smooth_spec.get(x, 0);
            assert_eq!(p[0], 128, "spec from the table");
            let want = (x as f32 * 80.0 / 255.0 * 0.6 * 255.0).round() as i32;
            assert!((p[1] as i32 - want).abs() <= 1, "{p:?} want {want}");
        }
        // Without it, the formulas.
        let t = convert_textures(None, Some(&l), None, 1.0, &ConvertOptions::default());
        assert_eq!(t.smooth_spec.get(3, 0)[1], 240);
        assert_eq!(t.smooth_spec.get(3, 0)[0], 51);
    }

    /// Non-metal texels take the smoothness table, metal ones the F0
    /// table, and texels between a blend.
    #[test]
    fn non_metal_texels_take_the_smoothness_table() {
        use crate::calibrate76::{Calibration, Table};
        let flat = |v: f32| Table {
            x: vec![0.0, 1.0],
            y: vec![v, v],
            n: vec![100, 100],
        };
        let cal = Calibration {
            spec: flat(0.8),
            spec_dielectric: Table {
                x: vec![0.0, 1.0],
                y: vec![0.0, 0.4],
                n: vec![100, 100],
            },
            ..Default::default()
        };
        let opts = ConvertOptions {
            calibration: Some(std::sync::Arc::new(cal)),
            ..Default::default()
        };
        let l = Image::filled(3, 1, [255, 0, 0, 255]);
        // F0 0.04, 0.15 (between), 0.5 (metal), stored plain.
        let r = Image::from_fn(3, 1, |x, _| {
            let v = [10u8, 38, 128][x as usize];
            [v, v, v, 255]
        });
        let t = convert_textures(None, Some(&l), Some(&r), 1.0, &opts);
        let sp = |x| t.smooth_spec.get(x, 0)[0];
        assert_eq!(sp(0), 102, "0.4 from smoothness 1");
        assert_eq!(sp(2), 204, "0.8 from F0");
        assert!(
            sp(0) < sp(1) && sp(1) < sp(2),
            "{} {} {}",
            sp(0),
            sp(1),
            sp(2)
        );
    }

    #[test]
    fn f0_is_read_plain_unless_the_map_is_labelled_srgb() {
        let img = Image::filled(8, 8, [10, 10, 10, 255]);
        let plain = Dds::encode(&img, Format::Bc1, MipFilter::Linear, false).unwrap();
        assert_eq!(f0_image(&plain, img.clone()).get(0, 0)[0], 10);
        let srgb = Dds::encode(&img, Format::Bc1Srgb, MipFilter::Linear, false).unwrap();
        // sRGB 10/255 is 0.003 linear: byte 1.
        assert_eq!(f0_image(&srgb, img).get(0, 0)[0], 1);
    }

    #[test]
    fn gloss_curves() {
        assert_eq!(gloss_from_smoothness(0.3, GlossCurve::Linear), 0.3);
        let g = |s| gloss_from_smoothness(s, GlossCurve::GgxToPhong);
        assert_eq!(g(0.0), 0.0);
        assert!((g(0.5) - (30f32).log2() / 9.0).abs() < 1e-4);
        assert_eq!(g(0.95), 1.0);
        assert!(g(0.2) < g(0.4) && g(0.4) < g(0.6));
        assert!((spec_from_f0(0.04) - 0.2).abs() < 1e-6);
    }

    #[test]
    fn paths_are_moved_under_the_prefix() {
        assert_eq!(
            retarget("NNV76", "textures/setdressing/a_d.dds"),
            "textures/nnv76/setdressing/a_d.dds"
        );
        assert_eq!(
            retarget("NNV76", "textures/nnv76/a_d.dds"),
            "textures/nnv76/a_d.dds"
        );
        assert_eq!(
            material_string("textures/nnv76/setdressing/a_d.dds"),
            "nnv76\\setdressing\\a_d.dds"
        );
    }

    /// FO76 metal barrel: left half painted (dielectric), right half bare
    /// metal. Checks every output file and the lighting correction.
    #[test]
    fn converts_a_fo76_material_and_its_maps() {
        let dir = tempdir();
        let src_root = dir.join("fo76");
        let out = dir.join("out");
        let mut m = Bgsm::new(20);
        m.diffuse_texture = "SetDressing\\Barrels\\MetalBarrel_d.dds".into();
        m.normal_texture = "SetDressing\\Barrels\\MetalBarrel_n.dds".into();
        m.lighting_texture = "SetDressing\\Barrels\\MetalBarrel_l.dds".into();
        m.specular_texture = "SetDressing\\Barrels\\MetalBarrel_r.dds".into();
        m.smoothness = 1.0;
        m.translucency = true;
        put(
            &src_root,
            "Materials/SetDressing/Barrels/MetalBarrel.bgsm",
            &Material::Bgsm(Box::new(m)).to_bytes(),
        );
        let d = Image::filled(64, 64, [180, 180, 180, 255]);
        put(
            &src_root,
            "Textures/SetDressing/Barrels/MetalBarrel_d.dds",
            &Dds::encode(&d, Format::Rgba8, MipFilter::Srgb, true).unwrap(),
        );
        let n = Image::filled(64, 64, [128, 128, 255, 255]);
        let n_bytes = Dds::encode(&n, Format::Bc5, MipFilter::Normal, true).unwrap();
        put(
            &src_root,
            "Textures/SetDressing/Barrels/MetalBarrel_n.dds",
            &n_bytes,
        );
        let l = Image::filled(64, 64, [200, 255, 0, 255]);
        put(
            &src_root,
            "Textures/SetDressing/Barrels/MetalBarrel_l.dds",
            &Dds::encode(&l, Format::Rgba8, MipFilter::Linear, true).unwrap(),
        );
        let r = Image::from_fn(64, 64, |x, _| {
            if x < 32 {
                [10, 10, 10, 255]
            } else {
                [240, 220, 190, 255]
            }
        });
        put(
            &src_root,
            "Textures/SetDressing/Barrels/MetalBarrel_r.dds",
            &Dds::encode(&r, Format::Rgba8, MipFilter::Linear, true).unwrap(),
        );

        let src = DataSource::open("fo76", &src_root, true).unwrap();
        let mut prof = Profile::default();
        prof.classes.insert(
            "metal".into(),
            ClassProfile {
                materials: 20,
                diffuse_luma: Stat {
                    n: 20,
                    mean: 0.3,
                    p10: 0.05,
                    p50: 0.3,
                    p90: 0.6,
                },
                spec_level: Stat {
                    n: 20,
                    mean: 0.3,
                    p10: 0.2,
                    p50: 0.3,
                    p90: 0.4,
                },
                gloss: Stat {
                    n: 20,
                    mean: 0.5,
                    p10: 0.3,
                    p50: 0.5,
                    p90: 0.7,
                },
                envmap_fraction: 0.9,
                envmaps: vec![("textures/shared/cubemaps/testcube.dds".into(), 18)],
                ..Default::default()
            },
        );
        let rows = run(
            &src,
            &["materials/setdressing/barrels/metalbarrel.bgsm".into()],
            &out,
            Some(&prof),
            &ConvertOptions::default(),
        );
        let row = &rows[0];
        assert!(row.error.is_none(), "{:?}", row.error);
        assert_eq!(
            row.output,
            "materials/nnv76/setdressing/barrels/metalbarrel.bgsm"
        );
        assert!(
            row.notes
                .iter()
                .any(|n| n.starts_with("dropped:translucency"))
        );
        assert!(
            (row.metal_fraction - 0.5).abs() < 0.05,
            "{}",
            row.metal_fraction
        );

        let Material::Bgsm(o) =
            Material::parse(&std::fs::read(out.join(&row.output)).unwrap()).unwrap()
        else {
            panic!()
        };
        assert_eq!(o.base.version, 2);
        assert_eq!(
            o.smooth_spec_texture,
            "nnv76\\setdressing\\barrels\\metalbarrel_s.dds"
        );
        assert_eq!(
            o.diffuse_texture,
            "nnv76\\setdressing\\barrels\\metalbarrel_d.dds"
        );
        assert_eq!(
            o.normal_texture,
            "nnv76\\setdressing\\barrels\\metalbarrel_n.dds"
        );
        // Warm metal tint, normalized to the brightest channel.
        assert!(
            o.specular_color[0] >= o.specular_color[1] && o.specular_color[1] > o.specular_color[2]
        );
        assert!((o.specular_color[0] - 1.0).abs() < 1e-4);
        // Mean spec ~ (0.2 + 0.85)/2 ~ 0.53, above the 0.4 band edge: pulled down.
        let sm = row.fix.specular_mult.expect("spec corrected");
        assert!(sm < 0.85 && sm > 0.6, "{sm}");
        assert!(o.base.environment_mapping);
        assert_eq!(o.envmap_texture, "shared\\cubemaps\\testcube.dds");

        // _s: spec ~0.2 on paint, high on metal; gloss = 200/255 everywhere.
        let s = Dds::parse(
            &std::fs::read(out.join("textures/nnv76/setdressing/barrels/metalbarrel_s.dds"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(s.info.format, Format::Bc5);
        let s = s.decode(0, 0).unwrap();
        assert!((s.get(8, 8)[0] as i32 - 51).abs() <= 3, "{:?}", s.get(8, 8));
        assert!(s.get(56, 8)[0] > 200, "{:?}", s.get(56, 8));
        assert!((s.get(8, 8)[1] as i32 - 200).abs() <= 3);

        // Diffuse darker on the metal half.
        let d = Dds::parse(
            &std::fs::read(out.join("textures/nnv76/setdressing/barrels/metalbarrel_d.dds"))
                .unwrap(),
        )
        .unwrap()
        .decode(0, 0)
        .unwrap();
        assert!(
            d.get(56, 8)[0] + 60 < d.get(8, 8)[0],
            "{:?} vs {:?}",
            d.get(56, 8),
            d.get(8, 8)
        );

        // Normal map copied byte for byte.
        assert_eq!(
            std::fs::read(out.join("textures/nnv76/setdressing/barrels/metalbarrel_n.dds"))
                .unwrap(),
            n_bytes
        );
    }

    /// Two materials in different folders with the same name share a diffuse
    /// and a lighting map but differ in reflectance and smoothness; a third
    /// has no textures at all. No output may be written by two materials.
    #[test]
    fn materials_sharing_inputs_get_their_own_outputs() {
        let dir = tempdir();
        let src_root = dir.join("fo76");
        let out = dir.join("out");
        let tex = |img: &Image| Dds::encode(img, Format::Rgba8, MipFilter::Linear, true).unwrap();
        put(
            &src_root,
            "textures/shared/barrel_d.dds",
            &tex(&Image::filled(16, 16, [180, 180, 180, 255])),
        );
        put(
            &src_root,
            "textures/shared/barrel_l.dds",
            &tex(&Image::filled(16, 16, [200, 255, 0, 255])),
        );
        put(
            &src_root,
            "textures/shared/barrel_r1.dds",
            &tex(&Image::filled(16, 16, [240, 220, 190, 255])),
        );
        put(
            &src_root,
            "textures/shared/barrel_r2.dds",
            &tex(&Image::filled(16, 16, [10, 10, 10, 255])),
        );
        for (folder, r, smooth) in [("a", "barrel_r1", 1.0), ("b", "barrel_r2", 0.5)] {
            let mut m = Bgsm::new(20);
            m.diffuse_texture = "shared\\barrel_d.dds".into();
            m.lighting_texture = "shared\\barrel_l.dds".into();
            m.specular_texture = format!("shared\\{r}.dds");
            m.smoothness = smooth;
            put(
                &src_root,
                &format!("materials/{folder}/barrel.bgsm"),
                &Material::Bgsm(Box::new(m)).to_bytes(),
            );
        }
        put(
            &src_root,
            "materials/c/plain.bgsm",
            &Material::Bgsm(Box::new(Bgsm::new(20))).to_bytes(),
        );
        let src = DataSource::open("fo76", &src_root, true).unwrap();
        let rows = run(
            &src,
            &[
                "materials/a/barrel.bgsm".into(),
                "materials/b/barrel.bgsm".into(),
                "materials/c/plain.bgsm".into(),
            ],
            &out,
            None,
            &ConvertOptions::default(),
        );
        for r in &rows {
            assert!(r.error.is_none(), "{}: {:?}", r.material, r.error);
        }
        let mut seen = BTreeSet::new();
        for r in &rows {
            for w in &r.written {
                assert!(seen.insert(w.clone()), "{w} written twice");
            }
        }
        let written = |i: usize| rows[i].written.clone();
        let (ta, tb) = (
            material_tag("materials/a/barrel.bgsm"),
            material_tag("materials/b/barrel.bgsm"),
        );
        assert!(ta.starts_with("barrel_") && ta != tb, "{ta} {tb}");
        assert!(
            written(0).contains(&format!("textures/nnv76/shared/barrel_{ta}_s.dds")),
            "{:?}",
            written(0)
        );
        assert!(
            written(1).contains(&format!("textures/nnv76/shared/barrel_{tb}_s.dds")),
            "{:?}",
            written(1)
        );
        // The metal one darkens the diffuse, under a name of its own.
        assert!(
            written(0).contains(&format!("textures/nnv76/shared/barrel_{ta}_d.dds")),
            "{:?}",
            written(0)
        );
        // Folder separators can't make two tags equal.
        assert_ne!(
            material_tag("materials/a/b_c.bgsm"),
            material_tag("materials/a_b/c.bgsm")
        );
        assert!(
            written(2).contains(&"textures/nnv76/c/plain_s.dds".to_string()),
            "{:?}",
            written(2)
        );
    }

    #[test]
    fn rejects_fo4_materials_and_converts_bgem() {
        let dir = tempdir();
        put(
            &dir,
            "Materials/A.bgsm",
            &Material::Bgsm(Box::new(Bgsm::new(2))).to_bytes(),
        );
        let mut e = Bgem::new(21);
        e.base_texture = "Effects\\Glow.dds".into();
        e.glass_enabled = true;
        e.environment_mapping = true;
        put(
            &dir,
            "Materials/B.bgem",
            &Material::Bgem(Box::new(e)).to_bytes(),
        );
        put(
            &dir,
            "Textures/Effects/Glow.dds",
            &Dds::encode(
                &Image::filled(4, 4, [255; 4]),
                Format::Rgba8,
                MipFilter::Linear,
                false,
            )
            .unwrap(),
        );
        let src = DataSource::open("fo76", &dir, true).unwrap();
        let out = dir.join("out");
        let rows = run(
            &src,
            &["materials/a.bgsm".into(), "materials/b.bgem".into()],
            &out,
            None,
            &ConvertOptions::default(),
        );
        assert!(
            rows[0]
                .error
                .as_deref()
                .unwrap()
                .contains("not a Fallout 76")
        );
        assert!(rows[1].error.is_none(), "{:?}", rows[1].error);
        assert!(rows[1].notes.contains(&"dropped:glass".to_string()));
        let Material::Bgem(o) =
            Material::parse(&std::fs::read(out.join("materials/nnv76/b.bgem")).unwrap()).unwrap()
        else {
            panic!()
        };
        assert_eq!(o.base.version, 2);
        assert!(o.base.environment_mapping);
        assert_eq!(o.base_texture, "nnv76\\effects\\glow.dds");
    }
}
