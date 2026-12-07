//! Fallout 4 / Fallout 76 material files: `.bgsm` (lit surfaces) and `.bgem`
//! (effects), every version from 1 to 22.
//!
//! Field order and version gates follow ousnius' Material Editor
//! (`MaterialLib/BaseMaterialFile.cs`, `BGSM.cs`, `BGEM.cs`). Fallout 4 writes
//! version 2; Fallout 76 writes 20 to 22. Texture slot meanings for Fallout 76
//! (`SpecularTexture` = `_r` reflectance, `LightingTexture` = `_l` smoothness in
//! red and ambient occlusion in green) follow fo76utils' `bgsmfile.hpp`.
//!
//! Colours are kept as three floats exactly as stored, so parsing and writing a
//! file gives back the same bytes.

use crate::error::{Error, Result};
use crate::reader::{Reader, Writer};
use serde::{Deserialize, Serialize};

const SIG_BGSM: u32 = u32::from_le_bytes(*b"BGSM");
const SIG_BGEM: u32 = u32::from_le_bytes(*b"BGEM");
const MAX_STR: usize = 4096;

/// Fields shared by both material kinds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Base {
    /// File version (2 = Fallout 4, 20-22 = Fallout 76).
    pub version: u32,
    /// Tile flags: bit 1 = tile U, bit 0 = tile V.
    pub tile_flags: u32,
    /// UV offset.
    pub uv_offset: [f32; 2],
    /// UV scale.
    pub uv_scale: [f32; 2],
    /// Opacity.
    pub alpha: f32,
    /// Raw alpha blend mode triple (enabled byte, source, destination). See [`Base::blend_mode`].
    pub alpha_blend: (u8, u32, u32),
    /// Alpha test threshold.
    pub alpha_test_ref: u8,
    /// Alpha test enabled.
    pub alpha_test: bool,
    /// Z write.
    pub z_buffer_write: bool,
    /// Z test.
    pub z_buffer_test: bool,
    /// Screen space reflections.
    pub screen_space_reflections: bool,
    /// Wetness control: SSR.
    pub wetness_ssr: bool,
    /// Decal.
    pub decal: bool,
    /// Two sided.
    pub two_sided: bool,
    /// Decal without fade.
    pub decal_no_fade: bool,
    /// Non occluder.
    pub non_occluder: bool,
    /// Refraction.
    pub refraction: bool,
    /// Refraction falloff.
    pub refraction_falloff: bool,
    /// Refraction power.
    pub refraction_power: f32,
    /// Version < 10: environment mapping enabled.
    pub environment_mapping: bool,
    /// Version < 10: environment map mask scale.
    pub environment_mapping_mask_scale: f32,
    /// Version >= 10: depth bias.
    pub depth_bias: bool,
    /// Greyscale-to-palette colour.
    pub grayscale_to_palette_color: bool,
    /// Version >= 6: mask write flags.
    pub mask_writes: u8,
}

/// Named alpha blend modes, as Material Editor maps the raw triple.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlendMode {
    /// (0, 6, 7)
    Unknown,
    /// (0, 0, 0)
    None,
    /// (1, 6, 7)
    Standard,
    /// (1, 6, 0)
    Additive,
    /// (1, 4, 1)
    Multiplicative,
    /// Any other combination.
    Custom,
}

impl Base {
    fn defaults(version: u32) -> Base {
        Base {
            version,
            tile_flags: 3,
            uv_offset: [0.0, 0.0],
            uv_scale: [1.0, 1.0],
            alpha: 1.0,
            alpha_blend: (0, 0, 0),
            alpha_test_ref: 128,
            alpha_test: false,
            z_buffer_write: true,
            z_buffer_test: true,
            screen_space_reflections: false,
            wetness_ssr: false,
            decal: false,
            two_sided: false,
            decal_no_fade: false,
            non_occluder: false,
            refraction: false,
            refraction_falloff: false,
            refraction_power: 0.0,
            environment_mapping: false,
            environment_mapping_mask_scale: 1.0,
            depth_bias: false,
            grayscale_to_palette_color: false,
            mask_writes: 63,
        }
    }

    /// Named blend mode.
    pub fn blend_mode(&self) -> BlendMode {
        match self.alpha_blend {
            (0, 6, 7) => BlendMode::Unknown,
            (0, 0, 0) => BlendMode::None,
            (1, 6, 7) => BlendMode::Standard,
            (1, 6, 0) => BlendMode::Additive,
            (1, 4, 1) => BlendMode::Multiplicative,
            _ => BlendMode::Custom,
        }
    }

    fn read(r: &mut Reader) -> Result<Base> {
        let version = r.u32()?;
        if version > 64 {
            return Err(Error::unsupported(format!("material version {version}")));
        }
        let mut b = Base::defaults(version);
        b.tile_flags = r.u32()?;
        b.uv_offset = [r.f32()?, r.f32()?];
        b.uv_scale = [r.f32()?, r.f32()?];
        b.alpha = r.f32()?;
        b.alpha_blend = (r.u8()?, r.u32()?, r.u32()?);
        b.alpha_test_ref = r.u8()?;
        b.alpha_test = r.bool8()?;
        b.z_buffer_write = r.bool8()?;
        b.z_buffer_test = r.bool8()?;
        b.screen_space_reflections = r.bool8()?;
        b.wetness_ssr = r.bool8()?;
        b.decal = r.bool8()?;
        b.two_sided = r.bool8()?;
        b.decal_no_fade = r.bool8()?;
        b.non_occluder = r.bool8()?;
        b.refraction = r.bool8()?;
        b.refraction_falloff = r.bool8()?;
        b.refraction_power = r.f32()?;
        if version < 10 {
            b.environment_mapping = r.bool8()?;
            b.environment_mapping_mask_scale = r.f32()?;
        } else {
            b.depth_bias = r.bool8()?;
        }
        b.grayscale_to_palette_color = r.bool8()?;
        if version >= 6 {
            b.mask_writes = r.u8()?;
        }
        Ok(b)
    }

    fn write(&self, w: &mut Writer) {
        let v = self.version;
        w.u32(v).u32(self.tile_flags);
        w.f32(self.uv_offset[0])
            .f32(self.uv_offset[1])
            .f32(self.uv_scale[0])
            .f32(self.uv_scale[1]);
        w.f32(self.alpha);
        w.u8(self.alpha_blend.0)
            .u32(self.alpha_blend.1)
            .u32(self.alpha_blend.2);
        w.u8(self.alpha_test_ref).bool8(self.alpha_test);
        w.bool8(self.z_buffer_write).bool8(self.z_buffer_test);
        w.bool8(self.screen_space_reflections)
            .bool8(self.wetness_ssr);
        w.bool8(self.decal)
            .bool8(self.two_sided)
            .bool8(self.decal_no_fade)
            .bool8(self.non_occluder);
        w.bool8(self.refraction)
            .bool8(self.refraction_falloff)
            .f32(self.refraction_power);
        if v < 10 {
            w.bool8(self.environment_mapping)
                .f32(self.environment_mapping_mask_scale);
        } else {
            w.bool8(self.depth_bias);
        }
        w.bool8(self.grayscale_to_palette_color);
        if v >= 6 {
            w.u8(self.mask_writes);
        }
    }
}

/// Lit surface material (`.bgsm`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(missing_docs)]
pub struct Bgsm {
    pub base: Base,
    pub diffuse_texture: String,
    pub normal_texture: String,
    /// Fallout 4 `_s`: specular in red, smoothness (gloss) in green.
    pub smooth_spec_texture: String,
    pub greyscale_texture: String,
    /// Version <= 2 only.
    pub envmap_texture: String,
    pub glow_texture: String,
    /// Version <= 2 only.
    pub inner_layer_texture: String,
    pub wrinkles_texture: String,
    /// Version <= 2 only.
    pub displacement_texture: String,
    /// Version > 2 only. Fallout 76 `_r` reflectance (F0 colour).
    pub specular_texture: String,
    /// Version > 2 only. Fallout 76 `_l`: smoothness in red, AO in green.
    pub lighting_texture: String,
    /// Version > 2 only.
    pub flow_texture: String,
    /// Version >= 17 only.
    pub distance_field_alpha_texture: String,
    pub enable_editor_alpha_ref: bool,
    // version >= 8
    pub translucency: bool,
    pub translucency_thick_object: bool,
    pub translucency_mix_albedo_with_subsurface_color: bool,
    pub translucency_subsurface_color: [f32; 3],
    pub translucency_transmissive_scale: f32,
    pub translucency_turbulence: f32,
    // version < 8
    pub rim_lighting: bool,
    pub rim_power: f32,
    pub back_light_power: f32,
    pub subsurface_lighting: bool,
    pub subsurface_lighting_rolloff: f32,
    pub specular_enabled: bool,
    pub specular_color: [f32; 3],
    pub specular_mult: f32,
    /// Multiplies the smoothness map. Fallout 4 gloss = this x `_s` green.
    pub smoothness: f32,
    pub fresnel_power: f32,
    pub wetness_spec_scale: f32,
    pub wetness_spec_power_scale: f32,
    pub wetness_spec_minvar: f32,
    /// Version < 10 only.
    pub wetness_env_map_scale: f32,
    pub wetness_fresnel_power: f32,
    pub wetness_metalness: f32,
    /// Version > 2 only.
    pub pbr: bool,
    /// Version >= 9 only.
    pub custom_porosity: bool,
    pub porosity_value: f32,
    pub root_material_path: String,
    pub aniso_lighting: bool,
    pub emit_enabled: bool,
    /// Only stored when `emit_enabled`.
    pub emittance_color: [f32; 3],
    pub emittance_mult: f32,
    pub model_space_normals: bool,
    pub external_emittance: bool,
    /// Version >= 12.
    pub lum_emittance: f32,
    /// Version >= 13.
    pub use_adaptive_emissive: bool,
    pub adaptive_emissive_exposure: [f32; 3],
    /// Version < 8.
    pub back_lighting: bool,
    pub receive_shadows: bool,
    pub hide_secret: bool,
    pub cast_shadows: bool,
    pub dissolve_fade: bool,
    pub assume_shadowmask: bool,
    pub glowmap: bool,
    /// Version < 7.
    pub environment_mapping_window: bool,
    /// Version < 7.
    pub environment_mapping_eye: bool,
    pub hair: bool,
    pub hair_tint_color: [f32; 3],
    pub tree: bool,
    pub facegen: bool,
    pub skin_tint: bool,
    pub tessellate: bool,
    /// Version < 3: bias, scale, PN scale, base factor, fade distance.
    pub displacement_params: [f32; 5],
    pub grayscale_to_palette_scale: f32,
    /// Version >= 1.
    pub skew_specular_alpha: bool,
    /// Version >= 3.
    pub terrain: bool,
    /// Version == 3 and terrain.
    pub terrain_unknown: u32,
    pub terrain_params: [f32; 3],
}

impl Bgsm {
    /// A material with Material Editor's defaults for the given version.
    pub fn new(version: u32) -> Bgsm {
        Bgsm {
            base: Base::defaults(version),
            diffuse_texture: String::new(),
            normal_texture: String::new(),
            smooth_spec_texture: String::new(),
            greyscale_texture: String::new(),
            envmap_texture: String::new(),
            glow_texture: String::new(),
            inner_layer_texture: String::new(),
            wrinkles_texture: String::new(),
            displacement_texture: String::new(),
            specular_texture: String::new(),
            lighting_texture: String::new(),
            flow_texture: String::new(),
            distance_field_alpha_texture: String::new(),
            enable_editor_alpha_ref: false,
            translucency: false,
            translucency_thick_object: false,
            translucency_mix_albedo_with_subsurface_color: false,
            translucency_subsurface_color: [1.0, 1.0, 1.0],
            translucency_transmissive_scale: 0.0,
            translucency_turbulence: 0.0,
            rim_lighting: false,
            rim_power: 2.0,
            back_light_power: 0.0,
            subsurface_lighting: false,
            subsurface_lighting_rolloff: 0.3,
            specular_enabled: true,
            specular_color: [1.0, 1.0, 1.0],
            specular_mult: 1.0,
            smoothness: 1.0,
            fresnel_power: 5.0,
            wetness_spec_scale: -1.0,
            wetness_spec_power_scale: -1.0,
            wetness_spec_minvar: -1.0,
            wetness_env_map_scale: -1.0,
            wetness_fresnel_power: -1.0,
            wetness_metalness: -1.0,
            pbr: false,
            custom_porosity: false,
            porosity_value: 0.0,
            root_material_path: String::new(),
            aniso_lighting: false,
            emit_enabled: false,
            emittance_color: [1.0, 1.0, 1.0],
            emittance_mult: 1.0,
            model_space_normals: false,
            external_emittance: false,
            lum_emittance: 0.0,
            use_adaptive_emissive: false,
            adaptive_emissive_exposure: [0.0, 0.0, 0.0],
            back_lighting: false,
            receive_shadows: true,
            hide_secret: false,
            cast_shadows: true,
            dissolve_fade: false,
            assume_shadowmask: false,
            glowmap: false,
            environment_mapping_window: false,
            environment_mapping_eye: false,
            hair: false,
            hair_tint_color: [0.5, 0.5, 0.5],
            tree: false,
            facegen: false,
            skin_tint: false,
            tessellate: false,
            displacement_params: [-0.5, 10.0, 1.0, 1.0, 0.0],
            grayscale_to_palette_scale: 1.0,
            skew_specular_alpha: false,
            terrain: false,
            terrain_unknown: 0,
            terrain_params: [0.0, 0.0, 0.0],
        }
    }

    fn read_body(base: Base, r: &mut Reader) -> Result<Bgsm> {
        let v = base.version;
        let mut m = Bgsm::new(v);
        m.base = base;
        let s = |r: &mut Reader| r.sized_string_u32(MAX_STR);
        m.diffuse_texture = s(r)?;
        m.normal_texture = s(r)?;
        m.smooth_spec_texture = s(r)?;
        m.greyscale_texture = s(r)?;
        if v > 2 {
            m.glow_texture = s(r)?;
            m.wrinkles_texture = s(r)?;
            m.specular_texture = s(r)?;
            m.lighting_texture = s(r)?;
            m.flow_texture = s(r)?;
            if v >= 17 {
                m.distance_field_alpha_texture = s(r)?;
            }
        } else {
            m.envmap_texture = s(r)?;
            m.glow_texture = s(r)?;
            m.inner_layer_texture = s(r)?;
            m.wrinkles_texture = s(r)?;
            m.displacement_texture = s(r)?;
        }
        m.enable_editor_alpha_ref = r.bool8()?;
        if v >= 8 {
            m.translucency = r.bool8()?;
            m.translucency_thick_object = r.bool8()?;
            m.translucency_mix_albedo_with_subsurface_color = r.bool8()?;
            m.translucency_subsurface_color = r.vec3()?;
            m.translucency_transmissive_scale = r.f32()?;
            m.translucency_turbulence = r.f32()?;
        } else {
            m.rim_lighting = r.bool8()?;
            m.rim_power = r.f32()?;
            m.back_light_power = r.f32()?;
            m.subsurface_lighting = r.bool8()?;
            m.subsurface_lighting_rolloff = r.f32()?;
        }
        m.specular_enabled = r.bool8()?;
        m.specular_color = r.vec3()?;
        m.specular_mult = r.f32()?;
        m.smoothness = r.f32()?;
        m.fresnel_power = r.f32()?;
        m.wetness_spec_scale = r.f32()?;
        m.wetness_spec_power_scale = r.f32()?;
        m.wetness_spec_minvar = r.f32()?;
        if v < 10 {
            m.wetness_env_map_scale = r.f32()?;
        }
        m.wetness_fresnel_power = r.f32()?;
        m.wetness_metalness = r.f32()?;
        if v > 2 {
            m.pbr = r.bool8()?;
            if v >= 9 {
                m.custom_porosity = r.bool8()?;
                m.porosity_value = r.f32()?;
            }
        }
        m.root_material_path = s(r)?;
        m.aniso_lighting = r.bool8()?;
        m.emit_enabled = r.bool8()?;
        if m.emit_enabled {
            m.emittance_color = r.vec3()?;
        }
        m.emittance_mult = r.f32()?;
        m.model_space_normals = r.bool8()?;
        m.external_emittance = r.bool8()?;
        if v >= 12 {
            m.lum_emittance = r.f32()?;
        }
        if v >= 13 {
            m.use_adaptive_emissive = r.bool8()?;
            m.adaptive_emissive_exposure = r.vec3()?;
        }
        if v < 8 {
            m.back_lighting = r.bool8()?;
        }
        m.receive_shadows = r.bool8()?;
        m.hide_secret = r.bool8()?;
        m.cast_shadows = r.bool8()?;
        m.dissolve_fade = r.bool8()?;
        m.assume_shadowmask = r.bool8()?;
        m.glowmap = r.bool8()?;
        if v < 7 {
            m.environment_mapping_window = r.bool8()?;
            m.environment_mapping_eye = r.bool8()?;
        }
        m.hair = r.bool8()?;
        m.hair_tint_color = r.vec3()?;
        m.tree = r.bool8()?;
        m.facegen = r.bool8()?;
        m.skin_tint = r.bool8()?;
        m.tessellate = r.bool8()?;
        if v < 3 {
            for slot in m.displacement_params.iter_mut() {
                *slot = r.f32()?;
            }
        }
        m.grayscale_to_palette_scale = r.f32()?;
        if v >= 1 {
            m.skew_specular_alpha = r.bool8()?;
        }
        if v >= 3 {
            m.terrain = r.bool8()?;
            if m.terrain {
                if v == 3 {
                    m.terrain_unknown = r.u32()?;
                }
                m.terrain_params = r.vec3()?;
            }
        }
        Ok(m)
    }

    fn write_body(&self, w: &mut Writer) {
        let v = self.base.version;
        let s = |w: &mut Writer, t: &str| {
            w.sized_string_u32(t, true);
        };
        s(w, &self.diffuse_texture);
        s(w, &self.normal_texture);
        s(w, &self.smooth_spec_texture);
        s(w, &self.greyscale_texture);
        if v > 2 {
            s(w, &self.glow_texture);
            s(w, &self.wrinkles_texture);
            s(w, &self.specular_texture);
            s(w, &self.lighting_texture);
            s(w, &self.flow_texture);
            if v >= 17 {
                s(w, &self.distance_field_alpha_texture);
            }
        } else {
            s(w, &self.envmap_texture);
            s(w, &self.glow_texture);
            s(w, &self.inner_layer_texture);
            s(w, &self.wrinkles_texture);
            s(w, &self.displacement_texture);
        }
        w.bool8(self.enable_editor_alpha_ref);
        if v >= 8 {
            w.bool8(self.translucency)
                .bool8(self.translucency_thick_object);
            w.bool8(self.translucency_mix_albedo_with_subsurface_color);
            w.vec3(self.translucency_subsurface_color);
            w.f32(self.translucency_transmissive_scale)
                .f32(self.translucency_turbulence);
        } else {
            w.bool8(self.rim_lighting)
                .f32(self.rim_power)
                .f32(self.back_light_power);
            w.bool8(self.subsurface_lighting)
                .f32(self.subsurface_lighting_rolloff);
        }
        w.bool8(self.specular_enabled).vec3(self.specular_color);
        w.f32(self.specular_mult)
            .f32(self.smoothness)
            .f32(self.fresnel_power);
        w.f32(self.wetness_spec_scale)
            .f32(self.wetness_spec_power_scale)
            .f32(self.wetness_spec_minvar);
        if v < 10 {
            w.f32(self.wetness_env_map_scale);
        }
        w.f32(self.wetness_fresnel_power)
            .f32(self.wetness_metalness);
        if v > 2 {
            w.bool8(self.pbr);
            if v >= 9 {
                w.bool8(self.custom_porosity).f32(self.porosity_value);
            }
        }
        s(w, &self.root_material_path);
        w.bool8(self.aniso_lighting).bool8(self.emit_enabled);
        if self.emit_enabled {
            w.vec3(self.emittance_color);
        }
        w.f32(self.emittance_mult)
            .bool8(self.model_space_normals)
            .bool8(self.external_emittance);
        if v >= 12 {
            w.f32(self.lum_emittance);
        }
        if v >= 13 {
            w.bool8(self.use_adaptive_emissive)
                .vec3(self.adaptive_emissive_exposure);
        }
        if v < 8 {
            w.bool8(self.back_lighting);
        }
        w.bool8(self.receive_shadows)
            .bool8(self.hide_secret)
            .bool8(self.cast_shadows);
        w.bool8(self.dissolve_fade)
            .bool8(self.assume_shadowmask)
            .bool8(self.glowmap);
        if v < 7 {
            w.bool8(self.environment_mapping_window)
                .bool8(self.environment_mapping_eye);
        }
        w.bool8(self.hair).vec3(self.hair_tint_color);
        w.bool8(self.tree)
            .bool8(self.facegen)
            .bool8(self.skin_tint)
            .bool8(self.tessellate);
        if v < 3 {
            for f in self.displacement_params {
                w.f32(f);
            }
        }
        w.f32(self.grayscale_to_palette_scale);
        if v >= 1 {
            w.bool8(self.skew_specular_alpha);
        }
        if v >= 3 {
            w.bool8(self.terrain);
            if self.terrain {
                if v == 3 {
                    w.u32(self.terrain_unknown);
                }
                w.vec3(self.terrain_params);
            }
        }
    }

    /// Every non-empty texture path with its slot name.
    pub fn textures(&self) -> Vec<(&'static str, &str)> {
        let all: [(&'static str, &String); 13] = [
            ("diffuse", &self.diffuse_texture),
            ("normal", &self.normal_texture),
            ("smooth_spec", &self.smooth_spec_texture),
            ("greyscale", &self.greyscale_texture),
            ("envmap", &self.envmap_texture),
            ("glow", &self.glow_texture),
            ("inner_layer", &self.inner_layer_texture),
            ("wrinkles", &self.wrinkles_texture),
            ("displacement", &self.displacement_texture),
            ("specular", &self.specular_texture),
            ("lighting", &self.lighting_texture),
            ("flow", &self.flow_texture),
            ("distance_field_alpha", &self.distance_field_alpha_texture),
        ];
        all.into_iter()
            .filter(|(_, p)| !p.is_empty())
            .map(|(n, p)| (n, p.as_str()))
            .collect()
    }
}

/// Effect material (`.bgem`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(missing_docs)]
pub struct Bgem {
    pub base: Base,
    pub base_texture: String,
    pub grayscale_texture: String,
    pub envmap_texture: String,
    pub normal_texture: String,
    pub envmap_mask_texture: String,
    /// Version >= 11.
    pub specular_texture: String,
    pub lighting_texture: String,
    pub glow_texture: String,
    /// Version >= 21.
    pub glass_roughness_scratch: String,
    pub glass_dirt_overlay: String,
    pub glass_enabled: bool,
    pub glass_fresnel_color: [f32; 3],
    pub glass_blur_scale_base: f32,
    /// Version >= 22.
    pub glass_blur_scale_factor: f32,
    pub glass_refraction_scale_base: f32,
    /// Version >= 10 (older versions keep these in [`Base`]).
    pub environment_mapping: bool,
    pub environment_mapping_mask_scale: f32,
    pub blood_enabled: bool,
    pub effect_lighting_enabled: bool,
    pub falloff_enabled: bool,
    pub falloff_color_enabled: bool,
    pub grayscale_to_palette_alpha: bool,
    pub soft_enabled: bool,
    pub base_color: [f32; 3],
    pub base_color_scale: f32,
    pub falloff_start_angle: f32,
    pub falloff_stop_angle: f32,
    pub falloff_start_opacity: f32,
    pub falloff_stop_opacity: f32,
    pub lighting_influence: f32,
    pub envmap_min_lod: u8,
    pub soft_depth: f32,
    /// Version >= 11.
    pub emittance_color: [f32; 3],
    /// Version >= 15.
    pub adaptive_emissive_exposure: [f32; 3],
    /// Version >= 16.
    pub glowmap: bool,
    /// Version >= 20.
    pub effect_pbr_specular: bool,
}

impl Bgem {
    /// A material with Material Editor's defaults for the given version.
    pub fn new(version: u32) -> Bgem {
        Bgem {
            base: Base::defaults(version),
            base_texture: String::new(),
            grayscale_texture: String::new(),
            envmap_texture: String::new(),
            normal_texture: String::new(),
            envmap_mask_texture: String::new(),
            specular_texture: String::new(),
            lighting_texture: String::new(),
            glow_texture: String::new(),
            glass_roughness_scratch: String::new(),
            glass_dirt_overlay: String::new(),
            glass_enabled: false,
            glass_fresnel_color: [1.0, 1.0, 1.0],
            glass_blur_scale_base: 0.0,
            glass_blur_scale_factor: 0.0,
            glass_refraction_scale_base: 0.0,
            environment_mapping: false,
            environment_mapping_mask_scale: 1.0,
            blood_enabled: false,
            effect_lighting_enabled: false,
            falloff_enabled: false,
            falloff_color_enabled: false,
            grayscale_to_palette_alpha: false,
            soft_enabled: false,
            base_color: [1.0, 1.0, 1.0],
            base_color_scale: 1.0,
            falloff_start_angle: 1.0,
            falloff_stop_angle: 1.0,
            falloff_start_opacity: 0.0,
            falloff_stop_opacity: 0.0,
            lighting_influence: 1.0,
            envmap_min_lod: 0,
            soft_depth: 100.0,
            emittance_color: [1.0, 1.0, 1.0],
            adaptive_emissive_exposure: [0.0, 0.0, 0.0],
            glowmap: false,
            effect_pbr_specular: false,
        }
    }

    fn read_body(base: Base, r: &mut Reader) -> Result<Bgem> {
        let v = base.version;
        let mut m = Bgem::new(v);
        m.base = base;
        let s = |r: &mut Reader| r.sized_string_u32(MAX_STR);
        m.base_texture = s(r)?;
        m.grayscale_texture = s(r)?;
        m.envmap_texture = s(r)?;
        m.normal_texture = s(r)?;
        m.envmap_mask_texture = s(r)?;
        if v >= 11 {
            m.specular_texture = s(r)?;
            m.lighting_texture = s(r)?;
            m.glow_texture = s(r)?;
        }
        if v >= 21 {
            m.glass_roughness_scratch = s(r)?;
            m.glass_dirt_overlay = s(r)?;
            m.glass_enabled = r.bool8()?;
            if m.glass_enabled {
                m.glass_fresnel_color = r.vec3()?;
                m.glass_blur_scale_base = r.f32()?;
                if v >= 22 {
                    m.glass_blur_scale_factor = r.f32()?;
                }
                m.glass_refraction_scale_base = r.f32()?;
            }
        }
        if v >= 10 {
            m.environment_mapping = r.bool8()?;
            m.environment_mapping_mask_scale = r.f32()?;
        }
        m.blood_enabled = r.bool8()?;
        m.effect_lighting_enabled = r.bool8()?;
        m.falloff_enabled = r.bool8()?;
        m.falloff_color_enabled = r.bool8()?;
        m.grayscale_to_palette_alpha = r.bool8()?;
        m.soft_enabled = r.bool8()?;
        m.base_color = r.vec3()?;
        m.base_color_scale = r.f32()?;
        m.falloff_start_angle = r.f32()?;
        m.falloff_stop_angle = r.f32()?;
        m.falloff_start_opacity = r.f32()?;
        m.falloff_stop_opacity = r.f32()?;
        m.lighting_influence = r.f32()?;
        m.envmap_min_lod = r.u8()?;
        m.soft_depth = r.f32()?;
        if v >= 11 {
            m.emittance_color = r.vec3()?;
        }
        if v >= 15 {
            m.adaptive_emissive_exposure = r.vec3()?;
        }
        if v >= 16 {
            m.glowmap = r.bool8()?;
        }
        if v >= 20 {
            m.effect_pbr_specular = r.bool8()?;
        }
        Ok(m)
    }

    fn write_body(&self, w: &mut Writer) {
        let v = self.base.version;
        let s = |w: &mut Writer, t: &str| {
            w.sized_string_u32(t, true);
        };
        s(w, &self.base_texture);
        s(w, &self.grayscale_texture);
        s(w, &self.envmap_texture);
        s(w, &self.normal_texture);
        s(w, &self.envmap_mask_texture);
        if v >= 11 {
            s(w, &self.specular_texture);
            s(w, &self.lighting_texture);
            s(w, &self.glow_texture);
        }
        if v >= 21 {
            s(w, &self.glass_roughness_scratch);
            s(w, &self.glass_dirt_overlay);
            w.bool8(self.glass_enabled);
            if self.glass_enabled {
                w.vec3(self.glass_fresnel_color)
                    .f32(self.glass_blur_scale_base);
                if v >= 22 {
                    w.f32(self.glass_blur_scale_factor);
                }
                w.f32(self.glass_refraction_scale_base);
            }
        }
        if v >= 10 {
            w.bool8(self.environment_mapping)
                .f32(self.environment_mapping_mask_scale);
        }
        w.bool8(self.blood_enabled)
            .bool8(self.effect_lighting_enabled);
        w.bool8(self.falloff_enabled)
            .bool8(self.falloff_color_enabled);
        w.bool8(self.grayscale_to_palette_alpha)
            .bool8(self.soft_enabled);
        w.vec3(self.base_color).f32(self.base_color_scale);
        w.f32(self.falloff_start_angle).f32(self.falloff_stop_angle);
        w.f32(self.falloff_start_opacity)
            .f32(self.falloff_stop_opacity);
        w.f32(self.lighting_influence)
            .u8(self.envmap_min_lod)
            .f32(self.soft_depth);
        if v >= 11 {
            w.vec3(self.emittance_color);
        }
        if v >= 15 {
            w.vec3(self.adaptive_emissive_exposure);
        }
        if v >= 16 {
            w.bool8(self.glowmap);
        }
        if v >= 20 {
            w.bool8(self.effect_pbr_specular);
        }
    }

    /// Every non-empty texture path with its slot name.
    pub fn textures(&self) -> Vec<(&'static str, &str)> {
        let all: [(&'static str, &String); 10] = [
            ("base", &self.base_texture),
            ("grayscale", &self.grayscale_texture),
            ("envmap", &self.envmap_texture),
            ("normal", &self.normal_texture),
            ("envmap_mask", &self.envmap_mask_texture),
            ("specular", &self.specular_texture),
            ("lighting", &self.lighting_texture),
            ("glow", &self.glow_texture),
            ("glass_roughness_scratch", &self.glass_roughness_scratch),
            ("glass_dirt_overlay", &self.glass_dirt_overlay),
        ];
        all.into_iter()
            .filter(|(_, p)| !p.is_empty())
            .map(|(n, p)| (n, p.as_str()))
            .collect()
    }
}

/// Either kind of material file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Material {
    /// `.bgsm`
    Bgsm(Box<Bgsm>),
    /// `.bgem`
    Bgem(Box<Bgem>),
}

impl Material {
    /// Parse a material file. Trailing bytes after the last known field are an error,
    /// since they mean the version gates above are wrong for this file.
    ///
    /// JSON text (what Fallout 34 writes) is read too, as a version 2
    /// material: see [`crate::material_json`].
    pub fn parse(bytes: &[u8]) -> Result<Material> {
        if crate::material_json::is_json(bytes) {
            return crate::material_json::parse(bytes);
        }
        let mut r = Reader::new(bytes);
        let sig = r.u32()?;
        if sig != SIG_BGSM && sig != SIG_BGEM {
            return Err(Error::BadMagic {
                expected: "BGSM or BGEM",
                found: crate::reader::lossy(&sig.to_le_bytes()),
            });
        }
        let base = Base::read(&mut r)?;
        let m = if sig == SIG_BGSM {
            Material::Bgsm(Box::new(Bgsm::read_body(base, &mut r)?))
        } else {
            Material::Bgem(Box::new(Bgem::read_body(base, &mut r)?))
        };
        if r.remaining() != 0 {
            return Err(Error::invalid(format!(
                "{} trailing byte(s) after version {} material",
                r.remaining(),
                m.version()
            )));
        }
        Ok(m)
    }

    /// Serialize to bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new();
        match self {
            Material::Bgsm(m) => {
                w.u32(SIG_BGSM);
                m.base.write(&mut w);
                m.write_body(&mut w);
            }
            Material::Bgem(m) => {
                w.u32(SIG_BGEM);
                m.base.write(&mut w);
                m.write_body(&mut w);
            }
        }
        w.into_inner()
    }

    /// Serialize in the same form as `original`: JSON text when it was JSON,
    /// binary otherwise. Tools that rewrite an existing material use this so
    /// the game treats the new file the way it treated the old one.
    pub fn to_bytes_like(&self, original: &[u8]) -> Result<Vec<u8>> {
        if crate::material_json::is_json(original) {
            crate::material_json::write(self)
        } else {
            Ok(self.to_bytes())
        }
    }

    /// File version.
    pub fn version(&self) -> u32 {
        match self {
            Material::Bgsm(m) => m.base.version,
            Material::Bgem(m) => m.base.version,
        }
    }

    /// Every non-empty texture path with its slot name.
    pub fn textures(&self) -> Vec<(&'static str, &str)> {
        match self {
            Material::Bgsm(m) => m.textures(),
            Material::Bgem(m) => m.textures(),
        }
    }

    /// Which game wrote this file, judged by version.
    pub fn game(&self) -> &'static str {
        match self.version() {
            0..=2 => "fo4",
            3..=19 => "fo76-dev",
            _ => "fo76",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bgsm(version: u32) -> Bgsm {
        let mut m = Bgsm::new(version);
        m.diffuse_texture = "Architecture\\Buildings\\BrickRed01_d.dds".into();
        m.normal_texture = "Architecture\\Buildings\\BrickRed01_n.dds".into();
        m.smooth_spec_texture = "Architecture\\Buildings\\BrickRed01_s.dds".into();
        m.specular_texture = "x_r.dds".into();
        m.lighting_texture = "x_l.dds".into();
        m.envmap_texture = "Shared\\Cubemaps\\x_e.dds".into();
        m.emit_enabled = true;
        m.emittance_color = [0.25, 0.5, 0.75];
        m.terrain = version >= 3;
        m.terrain_params = [1.0, 2.0, 3.0];
        m.smoothness = 0.65;
        m
    }

    #[test]
    fn bgsm_round_trips_every_version() {
        for v in [1, 2, 3, 6, 7, 8, 9, 10, 12, 13, 17, 20, 21, 22] {
            let mut m = sample_bgsm(v);
            // Fields the version cannot store must be at defaults for equality.
            let d = Bgsm::new(v);
            if v > 2 {
                m.envmap_texture.clear();
            } else {
                m.specular_texture.clear();
                m.lighting_texture.clear();
                m.terrain = false;
                m.terrain_params = d.terrain_params;
            }
            let mat = Material::Bgsm(Box::new(m.clone()));
            let bytes = mat.to_bytes();
            let back = Material::parse(&bytes).unwrap_or_else(|e| panic!("v{v}: {e}"));
            assert_eq!(back, mat, "v{v}");
            assert_eq!(back.to_bytes(), bytes, "v{v} bytes");
        }
    }

    #[test]
    fn bgem_round_trips_every_version() {
        for v in [2, 10, 11, 15, 16, 20, 21, 22] {
            let mut m = Bgem::new(v);
            m.base_texture = "Effects\\Glow_d.dds".into();
            m.envmap_texture = "Shared\\Cubemaps\\a_e.dds".into();
            m.glass_enabled = v >= 21;
            m.glass_blur_scale_base = if v >= 21 { 0.05 } else { 0.0 };
            m.glass_blur_scale_factor = if v >= 22 { 1.0 } else { 0.0 };
            m.environment_mapping = v >= 10;
            if v >= 11 {
                m.glow_texture = "a_g.dds".into();
            }
            let mat = Material::Bgem(Box::new(m));
            let bytes = mat.to_bytes();
            let back = Material::parse(&bytes).unwrap();
            assert_eq!(back, mat, "v{v}");
        }
    }

    #[test]
    fn fo4_v2_layout_has_expected_size() {
        // An all-empty-strings v2 BGSM: hand-computed size from the field list.
        // base: sig4 + ver4 + tile4 + uv16 + alpha4 + blend9 + ref1 + test1 + 8 bools
        //       + refr 2 bools + pow4 + envmap bool+f32 (v<10) + gs2p1 = 63
        // (no mask_writes before v6)
        let base = 4 + 4 + 4 + 16 + 4 + 9 + 1 + 1 + 8 + 2 + 4 + 5 + 1;
        assert_eq!(base, 63);
        let strings = 9 * 5; // nine textures, each u32 len 1 + NUL
        let body = strings
            + 1 // editor alpha ref
            + 1 + 4 + 4 + 1 + 4 // rim/backlight/subsurface (v<8)
            + 1 + 12 + 4 + 4 + 4 // spec enabled, colour, mult, smoothness, fresnel
            + 4 * 4 + 4 + 4 // wetness incl. env map scale (v<10)
            + 5 // root material
            + 1 + 1 // aniso, emit (disabled: no colour)
            + 4 + 1 + 1 // emit mult, model space normals, external emittance
            + 1 // back lighting (v<8)
            + 6 // receive shadows .. glowmap
            + 2 // env window, env eye (v<7)
            + 1 + 12 // hair, tint
            + 4 // tree, facegen, skin tint, tessellate
            + 20 // displacement params (v<3)
            + 4 // grayscale to palette scale
            + 1; // skew specular alpha
        let m = Material::Bgsm(Box::new(Bgsm::new(2)));
        assert_eq!(m.to_bytes().len(), base + body);
    }

    #[test]
    fn rejects_trailing_bytes_and_bad_signature() {
        let mut bytes = Material::Bgsm(Box::new(Bgsm::new(2))).to_bytes();
        bytes.push(0);
        assert!(matches!(Material::parse(&bytes), Err(Error::Invalid(_))));
        assert!(matches!(
            Material::parse(b"NOPE\x02\0\0\0"),
            Err(Error::BadMagic { .. })
        ));
    }

    #[test]
    fn texture_listing_skips_empty_slots() {
        let m = Material::Bgsm(Box::new(sample_bgsm(22)));
        let names: Vec<_> = m.textures().into_iter().map(|(n, _)| n).collect();
        assert!(names.contains(&"specular") && names.contains(&"lighting"));
        assert!(!names.contains(&"glow"));
        assert_eq!(m.game(), "fo76");
    }

    /// Validates against real Fallout 4 material files when
    /// `NNV_REAL_SAMPLES` points at a folder of them. Game files are never
    /// committed; this test is skipped when the variable is unset.
    #[test]
    fn real_samples_round_trip_if_present() {
        let Ok(dir) = std::env::var("NNV_REAL_SAMPLES") else {
            return;
        };
        let mut seen = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let p = entry.unwrap().path();
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext != "bgsm" && ext != "bgem" {
                continue;
            }
            let bytes = std::fs::read(&p).unwrap();
            let m = Material::parse(&bytes).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            assert_eq!(m.to_bytes(), bytes, "{} did not round-trip", p.display());
            seen += 1;
        }
        eprintln!("round-tripped {seen} real material file(s)");
    }
}
