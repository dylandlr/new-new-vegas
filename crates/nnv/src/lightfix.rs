//! Lighting checks and fixes for ported or converted materials, measured
//! against a Fallout 4 reference profile (see `profile`).
//!
//! Fixes go into the material scalars (`specular_mult`, `smoothness`, the
//! environment-map switch and cubemap) so no texture is rewritten unless the
//! caller asks for it. A FO4 mesh whose shader names a `.bgsm` takes its
//! lighting from that file, so a material fix is enough for those meshes.
//! Diffuse brightness has no material scalar in BGSM v2: it is reported as a
//! scale factor that `convert76` (or `--rewrite-textures`) applies to pixels.

use crate::profile::{self, ClassProfile, Measured, Profile};
use nnv_formats::bgsm::Bgsm;
use nnv_formats::dds::Image;
use nnv_formats::shader::{self, Fo4LightingShader};
use serde::Serialize;

/// Settings.
#[derive(Debug, Clone)]
pub struct FixOptions {
    /// Classes measured from fewer materials than this are not used.
    pub min_class_materials: usize,
    /// Tolerance around the class p10..p90 band before a value is "off".
    pub slack: f32,
    /// Normal maps whose mean red or green is further than this from 0.5 are flagged.
    pub normal_bias: f32,
}

impl Default for FixOptions {
    fn default() -> Self {
        FixOptions {
            min_class_materials: 5,
            slack: 0.1,
            normal_bias: 0.12,
        }
    }
}

/// What to change.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Fix {
    /// New `specular_mult`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub specular_mult: Option<f32>,
    /// New `smoothness`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub smoothness: Option<f32>,
    /// Turn environment mapping on with this cubemap (path under `textures\`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub envmap: Option<String>,
    /// Environment-map mask scale to use with `envmap`: the median of the
    /// class's FO4 materials that have one (a fabric's is far below a
    /// metal's). `None`: keep the material's, or 1 if it has none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub envmap_mask_scale: Option<f32>,
    /// Turn shadow receiving on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub receive_shadows: Option<bool>,
    /// Multiply diffuse texels (linear light) by this. Texture rewrite only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diffuse_scale: Option<f32>,
}

impl Fix {
    /// True when nothing would change.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn is_empty(&self) -> bool {
        *self == Fix::default()
    }

    /// True when the material file itself would change.
    pub fn changes_material(&self) -> bool {
        self.specular_mult.is_some()
            || self.smoothness.is_some()
            || self.envmap.is_some()
            || self.receive_shadows.is_some()
    }
}

/// Result of checking one material.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Assessment {
    /// Material class used.
    pub class: String,
    /// Measured values before the fix.
    pub measured: Measured,
    /// Problems found, as short codes with detail after a colon.
    pub findings: Vec<String>,
    /// Proposed change.
    pub fix: Fix,
}

/// Check a FO4-style material against the class profile.
pub fn assess(
    m: &Bgsm,
    diffuse: Option<&Image>,
    smooth_spec: Option<&Image>,
    normal: Option<&Image>,
    class: &str,
    prof: &Profile,
    opts: &FixOptions,
) -> Assessment {
    let measured = profile::measure(m, diffuse, smooth_spec);
    let mut a = Assessment {
        class: class.to_string(),
        measured: measured.clone(),
        ..Default::default()
    };
    if m.diffuse_texture.trim().is_empty() {
        a.findings.push("missing:diffuse_path".into());
    } else if diffuse.is_none() {
        a.findings.push("missing:diffuse_file".into());
    }
    if m.normal_texture.trim().is_empty() {
        a.findings.push("missing:normal_path".into());
    } else if normal.is_none() {
        a.findings.push("missing:normal_file".into());
    }
    if m.smooth_spec_texture.trim().is_empty() {
        a.findings.push("missing:smooth_spec_path".into());
    } else if smooth_spec.is_none() {
        a.findings.push("missing:smooth_spec_file".into());
    }
    if let Some(n) = normal {
        let c = profile::channel_means(n, false);
        if (c[0] - 0.5).abs() > opts.normal_bias || (c[1] - 0.5).abs() > opts.normal_bias {
            a.findings.push(format!(
                "normal_bias:r={:.2},g={:.2} (flat is 0.5; wrong channel layout or object-space map?)",
                c[0], c[1]
            ));
        }
    }
    let Some(cp) = prof.class(class, opts.min_class_materials) else {
        a.findings.push(format!("no_profile:{class}"));
        return a;
    };
    check_spec(m, &measured, cp, opts, &mut a);
    check_gloss(m, &measured, cp, opts, &mut a);
    if let Some(l) = measured.diffuse_luma
        && cp.diffuse_luma.n > 0
        && !cp.diffuse_luma.contains(l, opts.slack)
        && l > 1e-4
    {
        let target = l.clamp(cp.diffuse_luma.p10, cp.diffuse_luma.p90);
        a.findings.push(format!(
            "diffuse_luma:{l:.3} outside {:.3}..{:.3}",
            cp.diffuse_luma.p10, cp.diffuse_luma.p90
        ));
        a.fix.diffuse_scale = Some(target / l);
    }
    // Turned on only for classes where most Fallout 4 materials have it on.
    // Sampled on dyl's PC, no FO4 (44), FO76 (254) or Fallout 34 (239)
    // `.bgsm` has it on, so the flag is off in vanilla too and this rarely
    // fires.
    if !m.receive_shadows
        && let Some(f) = cp.receive_shadows_fraction
        && f >= 0.5
    {
        a.findings.push(format!(
            "no_shadows:{:.0}% of FO4 {class} materials receive shadows",
            f * 100.0
        ));
        a.fix.receive_shadows = Some(true);
    }
    if cp.envmap_fraction >= 0.5
        && !m.base.environment_mapping
        && let Some((cube, _)) = cp.envmaps.first()
    {
        a.findings.push(format!(
            "envmap_off:{:.0}% of FO4 {class} materials use one",
            cp.envmap_fraction * 100.0
        ));
        a.fix.envmap = Some(cube.clone());
        if cp.envmap_mask_scale.n > 0 {
            a.fix.envmap_mask_scale = Some(cp.envmap_mask_scale.p50);
        }
    }
    a
}

fn check_spec(m: &Bgsm, me: &Measured, cp: &ClassProfile, opts: &FixOptions, a: &mut Assessment) {
    let (Some(level), Some(map)) = (me.spec_level, me.spec_map) else {
        return;
    };
    if cp.spec_level.n == 0 || cp.spec_level.contains(level, opts.slack) {
        return;
    }
    if !m.specular_enabled {
        a.findings.push("specular_disabled".into());
        return;
    }
    if map < 1e-3 {
        a.findings.push("spec_map_black".into());
        return;
    }
    // Move to the nearest edge of the band, not the median: keep the
    // asset's own character where it is merely on the bright or dull side.
    let target = level.clamp(cp.spec_level.p10, cp.spec_level.p90);
    a.findings.push(format!(
        "spec_level:{level:.3} outside {:.3}..{:.3}",
        cp.spec_level.p10, cp.spec_level.p90
    ));
    a.fix.specular_mult = Some((target / map).clamp(0.05, 10.0));
}

fn check_gloss(m: &Bgsm, me: &Measured, cp: &ClassProfile, opts: &FixOptions, a: &mut Assessment) {
    let (Some(gloss), Some(map)) = (me.gloss, me.gloss_map) else {
        return;
    };
    if cp.gloss.n == 0 || cp.gloss.contains(gloss, opts.slack) {
        return;
    }
    let target = gloss.clamp(cp.gloss.p10, cp.gloss.p90);
    a.findings.push(format!(
        "gloss:{gloss:.3} outside {:.3}..{:.3}",
        cp.gloss.p10, cp.gloss.p90
    ));
    if map < 1e-3 {
        a.findings.push("gloss_map_black".into());
        return;
    }
    let s = target / map;
    if s > 1.0 {
        a.findings.push(format!(
            "gloss_map_too_dark:needs smoothness {s:.2} > 1, rewrite the _s green channel"
        ));
    }
    let s = s.clamp(0.0, 1.0);
    if (s - m.smoothness).abs() > 1e-3 {
        a.fix.smoothness = Some(s);
    }
}

/// Apply the material part of a fix.
pub fn apply(m: &mut Bgsm, fix: &Fix) {
    if let Some(v) = fix.receive_shadows {
        m.receive_shadows = v;
    }
    if let Some(v) = fix.specular_mult {
        m.specular_mult = v;
    }
    if let Some(v) = fix.smoothness {
        m.smoothness = v;
    }
    if let Some(cube) = &fix.envmap {
        m.base.environment_mapping = true;
        if let Some(v) = fix.envmap_mask_scale {
            m.base.environment_mapping_mask_scale = v;
        } else if m.base.environment_mapping_mask_scale <= 0.0 {
            m.base.environment_mapping_mask_scale = 1.0;
        }
        m.envmap_texture =
            nnv_formats::paths::to_game(cube.strip_prefix("textures/").unwrap_or(cube));
    }
}

/// View an inline mesh shader as a material so the same checks apply.
/// `maps` are the diffuse, normal and smooth/spec paths of its texture set.
pub fn shader_as_material(
    s: &Fo4LightingShader,
    maps: (Option<&str>, Option<&str>, Option<&str>),
) -> Bgsm {
    let mut m = Bgsm::new(2);
    m.diffuse_texture = maps.0.unwrap_or("").to_string();
    m.normal_texture = maps.1.unwrap_or("").to_string();
    m.smooth_spec_texture = maps.2.unwrap_or("").to_string();
    m.specular_enabled = s.specular_on();
    m.specular_mult = s.specular_strength;
    m.specular_color = s.specular_color;
    m.smoothness = s.smoothness;
    m.base.environment_mapping =
        s.shader_type == 1 || s.flags1 & shader::flags1::ENVIRONMENT_MAPPING != 0;
    m
}

/// The in-place part of a fix for an inline shader. Turning on environment
/// mapping needs a different shader type and a longer block, so it is
/// reported, not patched; so is a diffuse rescale.
pub fn fix_to_patch(fix: &Fix) -> (shader::Patch, Vec<String>) {
    let mut notes = Vec::new();
    if fix.envmap.is_some() {
        notes.push(
            "envmap not patched: needs shader type 1; set it in NifSkope or use a .bgsm".into(),
        );
    }
    if fix.diffuse_scale.is_some() {
        notes.push("diffuse brightness is in the texture; use --rewrite-textures".into());
    }
    (
        shader::Patch {
            smoothness: fix.smoothness,
            specular_strength: fix.specular_mult,
            specular_color: None,
            specular_on: false,
        },
        notes,
    )
}

/// Scale the colour of an sRGB image in linear light, keeping alpha.
pub fn scale_diffuse(img: &mut Image, scale: f32) {
    use nnv_formats::dds::{linear_to_srgb, srgb_to_linear};
    let lut: Vec<u8> = (0..=255u8)
        .map(|v| {
            let l = srgb_to_linear(v as f32 / 255.0) * scale;
            (linear_to_srgb(l.clamp(0.0, 1.0)) * 255.0).round() as u8
        })
        .collect();
    for p in img.pixels_mut() {
        for c in p.iter_mut().take(3) {
            *c = lut[*c as usize];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::Stat;

    fn metal_profile() -> Profile {
        let mut p = Profile::default();
        p.classes.insert(
            "metal".into(),
            ClassProfile {
                materials: 50,
                diffuse_luma: Stat {
                    n: 50,
                    mean: 0.12,
                    p10: 0.05,
                    p50: 0.12,
                    p90: 0.20,
                },
                spec_level: Stat {
                    n: 50,
                    mean: 0.6,
                    p10: 0.4,
                    p50: 0.6,
                    p90: 0.8,
                },
                gloss: Stat {
                    n: 50,
                    mean: 0.5,
                    p10: 0.3,
                    p50: 0.5,
                    p90: 0.7,
                },
                specular_mult: Stat::default(),
                smoothness: Stat::default(),
                envmap_fraction: 0.8,
                envmaps: vec![("textures/shared/cubemaps/testcube.dds".into(), 40)],
                envmap_mask_scale: Stat {
                    n: 40,
                    mean: 0.4,
                    p10: 0.2,
                    p50: 0.4,
                    p90: 0.8,
                },
                receive_shadows_fraction: Some(0.9),
            },
        );
        p
    }

    fn mat() -> Bgsm {
        let mut m = Bgsm::new(2);
        m.diffuse_texture = "a_d.dds".into();
        m.normal_texture = "a_n.dds".into();
        m.smooth_spec_texture = "a_s.dds".into();
        m.specular_enabled = true;
        m.specular_mult = 1.0;
        m.smoothness = 1.0;
        m
    }

    #[test]
    fn dull_bright_metal_gets_spec_gloss_envmap_and_darker_diffuse() {
        let m = mat();
        let d = Image::filled(8, 8, [250, 250, 250, 255]); // linear ~0.96
        let s = Image::filled(8, 8, [51, 51, 0, 255]); // 0.2 spec, 0.2 gloss
        let n = Image::filled(8, 8, [128, 128, 255, 255]);
        let a = assess(
            &m,
            Some(&d),
            Some(&s),
            Some(&n),
            "metal",
            &metal_profile(),
            &FixOptions::default(),
        );
        assert!((a.fix.specular_mult.unwrap() - 2.0).abs() < 0.02, "{:?}", a);
        // Smoothness is already at its 1.0 ceiling: the map itself is too dark.
        assert_eq!(a.fix.smoothness, None);
        assert!(
            a.findings
                .iter()
                .any(|f| f.starts_with("gloss_map_too_dark"))
        );
        assert_eq!(
            a.fix.envmap.as_deref(),
            Some("textures/shared/cubemaps/testcube.dds")
        );
        let ds = a.fix.diffuse_scale.unwrap();
        assert!((ds - 0.20 / 0.955).abs() < 0.01, "{ds}");
        assert!(!a.findings.iter().any(|f| f.starts_with("normal_bias")));

        let mut fixed = m.clone();
        apply(&mut fixed, &a.fix);
        assert!(fixed.base.environment_mapping);
        assert_eq!(fixed.envmap_texture, "shared\\cubemaps\\testcube.dds");
        // The class's own mask scale, not full strength.
        assert_eq!(fixed.base.environment_mapping_mask_scale, 0.4);
        let mut d2 = d.clone();
        scale_diffuse(&mut d2, ds);
        assert!((profile::linear_luma(&d2) - 0.20).abs() < 0.01);

        // A second pass over the fixed material and texture (what running
        // lightfix --apply again reads from the mod folder) changes nothing.
        let again = assess(
            &fixed,
            Some(&d2),
            Some(&s),
            Some(&n),
            "metal",
            &metal_profile(),
            &FixOptions::default(),
        );
        assert!(!again.fix.changes_material(), "{:?}", again.fix);
        assert_eq!(again.fix.diffuse_scale, None, "{:?}", again.findings);
    }

    #[test]
    fn shadow_receiving_comes_back_where_fo4_has_it() {
        let mut m = mat();
        m.receive_shadows = false;
        let run =
            |prof: &Profile| assess(&m, None, None, None, "metal", prof, &FixOptions::default());
        let a = run(&metal_profile());
        assert_eq!(a.fix.receive_shadows, Some(true), "{a:?}");
        assert!(a.fix.changes_material());
        let mut fixed = m.clone();
        apply(&mut fixed, &a.fix);
        assert!(fixed.receive_shadows);
        // A profile made before the fraction was measured changes nothing,
        // and neither does one where Fallout 4 mostly has it off.
        let mut old = metal_profile();
        old.classes
            .get_mut("metal")
            .unwrap()
            .receive_shadows_fraction = None;
        assert_eq!(run(&old).fix.receive_shadows, None);
        let mut off = metal_profile();
        off.classes
            .get_mut("metal")
            .unwrap()
            .receive_shadows_fraction = Some(0.2);
        assert_eq!(run(&off).fix.receive_shadows, None);
    }

    #[test]
    fn inline_shader_fix_patches_the_mesh() {
        let mut nif = nnv_formats::nif::Nif::parse(&nnv_formats::fixtures::fo4_mesh()).unwrap();
        let sh = shader::parse_fo4(&nif, 2).unwrap();
        let ts = shader::texture_set(&nif, sh.texture_set).unwrap();
        let m = shader_as_material(&sh, shader::main_maps(&ts));
        assert_eq!(m.diffuse_texture, "textures\\clutter\\can01_d.dds");
        assert_eq!(m.smoothness, 0.8);
        let d = Image::filled(8, 8, [100, 100, 100, 255]);
        let s = Image::filled(8, 8, [51, 255, 0, 255]); // spec 0.2: too dull for the band
        let a = assess(
            &m,
            Some(&d),
            Some(&s),
            None,
            "metal",
            &metal_profile(),
            &FixOptions::default(),
        );
        let (patch, notes) = fix_to_patch(&a.fix);
        assert!(notes.iter().any(|n| n.starts_with("envmap not patched")));
        assert!(
            (patch.specular_strength.unwrap() - 2.0).abs() < 0.02,
            "{a:?}"
        );
        shader::patch_fo4(&mut nif, 2, &patch).unwrap();
        let after =
            shader::parse_fo4(&nnv_formats::nif::Nif::parse(&nif.to_bytes()).unwrap(), 2).unwrap();
        assert!((after.specular_strength - 2.0).abs() < 0.02);

        // Checking the patched mesh again (a second lightfix --meshes run
        // reads it back from the mod folder) patches nothing more.
        let m2 = shader_as_material(&after, shader::main_maps(&ts));
        let again = assess(
            &m2,
            Some(&d),
            Some(&s),
            None,
            "metal",
            &metal_profile(),
            &FixOptions::default(),
        );
        let (patch2, _) = fix_to_patch(&again.fix);
        assert_eq!(patch2, shader::Patch::default(), "{:?}", again.findings);
    }

    #[test]
    fn values_inside_the_band_are_left_alone_and_odd_normals_flagged() {
        let mut m = mat();
        m.base.environment_mapping = true;
        let d = Image::filled(8, 8, [100, 100, 100, 255]); // ~0.127
        let s = Image::filled(8, 8, [153, 128, 0, 255]); // 0.6, 0.5
        let n = Image::filled(8, 8, [200, 60, 255, 255]);
        let a = assess(
            &m,
            Some(&d),
            Some(&s),
            Some(&n),
            "metal",
            &metal_profile(),
            &FixOptions::default(),
        );
        assert!(a.fix.is_empty(), "{:?}", a.fix);
        assert!(a.findings.iter().any(|f| f.starts_with("normal_bias")));
        let a = assess(
            &m,
            None,
            None,
            None,
            "wood",
            &metal_profile(),
            &FixOptions::default(),
        );
        assert!(a.findings.contains(&"missing:diffuse_file".to_string()));
        assert!(a.findings.contains(&"no_profile:wood".to_string()));
    }
}
