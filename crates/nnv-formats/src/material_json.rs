//! Material files saved as JSON text instead of binary.
//!
//! Fallout 34 writes almost all its `.bgsm`/`.bgem` files this way. The keys
//! (`bTileU`, `fAlphaTestRef`, `eAlphaBlendMode`, `cSpecularColor`, ...) are
//! the `DataMember` names of ousnius' Material Editor (`MaterialLib`), and this
//! module reads them the way Material Editor's JSON loader does:
//!
//! - a missing key keeps Material Editor's default;
//! - colours are `#rrggbb` (or `#rgb`) and become `byte / 255` floats;
//! - `eAlphaBlendMode` is matched without case to Unknown, None, Standard,
//!   Additive or Multiplicative; anything else, `""` included, means None;
//! - the file carries no version, so it is read as version 2 (Fallout 4);
//! - unknown keys (Fallout 34 adds `bCastShadows` to `.bgem` files) are ignored.
//!
//! One deliberate difference: Material Editor's `bWriteMask*` setters set their
//! flag whatever the value, so it always reads all six as on. Here `false`
//! clears the flag. Version 2 files don't store the mask, so Fallout 4
//! materials come out the same either way.
//!
//! Fallout 4 (1.11.240) appears to load these files itself: its executable
//! holds the key names (`sDiffuseTexture`, `eAlphaBlendMode`,
//! `bReceiveShadows`, ...) in one block next to its material code. Not yet
//! seen in game.

use crate::bgsm::{Base, Bgem, Bgsm, Material};
use crate::error::{Error, Result};
use serde_json::{Map, Number, Value};

/// True when the bytes look like a JSON material rather than a binary one.
pub fn is_json(bytes: &[u8]) -> bool {
    let b = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    b.iter()
        .find(|c| !c.is_ascii_whitespace())
        .is_some_and(|&c| c == b'{')
}

enum Slot<'a> {
    Bool(&'a mut bool),
    Float(&'a mut f32),
    Text(&'a mut String),
    Color(&'a mut [f32; 3]),
    Byte(&'a mut u8),
    U32(&'a mut u32),
}

/// Keys shared by both kinds, except the computed ones (tiling, blend mode,
/// write masks, environment mapping).
fn base_slots(b: &mut Base) -> Vec<(&'static str, Slot<'_>)> {
    let [uo, vo] = &mut b.uv_offset;
    let [us, vs] = &mut b.uv_scale;
    vec![
        ("fUOffset", Slot::Float(uo)),
        ("fVOffset", Slot::Float(vo)),
        ("fUScale", Slot::Float(us)),
        ("fVScale", Slot::Float(vs)),
        ("fAlpha", Slot::Float(&mut b.alpha)),
        ("fAlphaTestRef", Slot::Byte(&mut b.alpha_test_ref)),
        ("bAlphaTest", Slot::Bool(&mut b.alpha_test)),
        ("bZBufferWrite", Slot::Bool(&mut b.z_buffer_write)),
        ("bZBufferTest", Slot::Bool(&mut b.z_buffer_test)),
        (
            "bScreenSpaceReflections",
            Slot::Bool(&mut b.screen_space_reflections),
        ),
        (
            "bWetnessControl_ScreenSpaceReflections",
            Slot::Bool(&mut b.wetness_ssr),
        ),
        ("bDecal", Slot::Bool(&mut b.decal)),
        ("bTwoSided", Slot::Bool(&mut b.two_sided)),
        ("bDecalNoFade", Slot::Bool(&mut b.decal_no_fade)),
        ("bNonOccluder", Slot::Bool(&mut b.non_occluder)),
        ("bRefraction", Slot::Bool(&mut b.refraction)),
        // A bool in Material Editor despite the `f` prefix.
        ("fRefractionFalloff", Slot::Bool(&mut b.refraction_falloff)),
        ("fRefractionPower", Slot::Float(&mut b.refraction_power)),
        ("bDepthBias", Slot::Bool(&mut b.depth_bias)),
        (
            "bGrayscaleToPaletteColor",
            Slot::Bool(&mut b.grayscale_to_palette_color),
        ),
    ]
}

fn bgsm_slots(m: &mut Bgsm) -> Vec<(&'static str, Slot<'_>)> {
    let [ae_offset, ae_min, ae_max] = &mut m.adaptive_emissive_exposure;
    let [d_bias, d_scale, t_pn, t_base, t_fade] = &mut m.displacement_params;
    let [tr_falloff, tr_tiling, tr_rotation] = &mut m.terrain_params;
    let mut v = base_slots(&mut m.base);
    v.extend([
        ("sDiffuseTexture", Slot::Text(&mut m.diffuse_texture)),
        ("sNormalTexture", Slot::Text(&mut m.normal_texture)),
        ("sSmoothSpecTexture", Slot::Text(&mut m.smooth_spec_texture)),
        ("sGreyscaleTexture", Slot::Text(&mut m.greyscale_texture)),
        ("sEnvmapTexture", Slot::Text(&mut m.envmap_texture)),
        ("sGlowTexture", Slot::Text(&mut m.glow_texture)),
        ("sInnerLayerTexture", Slot::Text(&mut m.inner_layer_texture)),
        ("sWrinklesTexture", Slot::Text(&mut m.wrinkles_texture)),
        (
            "sDisplacementTexture",
            Slot::Text(&mut m.displacement_texture),
        ),
        ("sSpecularTexture", Slot::Text(&mut m.specular_texture)),
        ("sLightingTexture", Slot::Text(&mut m.lighting_texture)),
        ("sFlowTexture", Slot::Text(&mut m.flow_texture)),
        (
            "sDistanceFieldAlphaTexture",
            Slot::Text(&mut m.distance_field_alpha_texture),
        ),
        (
            "bEnableEditorAlphaRef",
            Slot::Bool(&mut m.enable_editor_alpha_ref),
        ),
        ("bTranslucency", Slot::Bool(&mut m.translucency)),
        (
            "bTranslucencyThickObject",
            Slot::Bool(&mut m.translucency_thick_object),
        ),
        (
            "bTranslucencyMixAlbedoWithSubsurfaceColor",
            Slot::Bool(&mut m.translucency_mix_albedo_with_subsurface_color),
        ),
        (
            "cTranslucencySubsurfaceColor",
            Slot::Color(&mut m.translucency_subsurface_color),
        ),
        (
            "fTranslucencyTransmissiveScale",
            Slot::Float(&mut m.translucency_transmissive_scale),
        ),
        (
            "fTranslucencyTurbulence",
            Slot::Float(&mut m.translucency_turbulence),
        ),
        ("bRimLighting", Slot::Bool(&mut m.rim_lighting)),
        ("fRimPower", Slot::Float(&mut m.rim_power)),
        ("fBackLightPower", Slot::Float(&mut m.back_light_power)),
        (
            "bSubsurfaceLighting",
            Slot::Bool(&mut m.subsurface_lighting),
        ),
        (
            "fSubsurfaceLightingRolloff",
            Slot::Float(&mut m.subsurface_lighting_rolloff),
        ),
        ("bSpecularEnabled", Slot::Bool(&mut m.specular_enabled)),
        ("cSpecularColor", Slot::Color(&mut m.specular_color)),
        ("fSpecularMult", Slot::Float(&mut m.specular_mult)),
        ("fSmoothness", Slot::Float(&mut m.smoothness)),
        ("fFresnelPower", Slot::Float(&mut m.fresnel_power)),
        (
            "fWetnessControl_SpecScale",
            Slot::Float(&mut m.wetness_spec_scale),
        ),
        (
            "fWetnessControl_SpecPowerScale",
            Slot::Float(&mut m.wetness_spec_power_scale),
        ),
        (
            "fWetnessControl_SpecMinvar",
            Slot::Float(&mut m.wetness_spec_minvar),
        ),
        (
            "fWetnessControl_EnvMapScale",
            Slot::Float(&mut m.wetness_env_map_scale),
        ),
        (
            "fWetnessControl_FresnelPower",
            Slot::Float(&mut m.wetness_fresnel_power),
        ),
        (
            "fWetnessControl_Metalness",
            Slot::Float(&mut m.wetness_metalness),
        ),
        ("bPBR", Slot::Bool(&mut m.pbr)),
        ("bCustomPorosity", Slot::Bool(&mut m.custom_porosity)),
        ("fPorosityValue", Slot::Float(&mut m.porosity_value)),
        ("sRootMaterialPath", Slot::Text(&mut m.root_material_path)),
        ("bAnisoLighting", Slot::Bool(&mut m.aniso_lighting)),
        ("bEmitEnabled", Slot::Bool(&mut m.emit_enabled)),
        ("cEmittanceColor", Slot::Color(&mut m.emittance_color)),
        ("fEmittanceMult", Slot::Float(&mut m.emittance_mult)),
        ("bModelSpaceNormals", Slot::Bool(&mut m.model_space_normals)),
        ("bExternalEmittance", Slot::Bool(&mut m.external_emittance)),
        ("fLumEmittance", Slot::Float(&mut m.lum_emittance)),
        (
            "bUseAdaptativeEmissive",
            Slot::Bool(&mut m.use_adaptive_emissive),
        ),
        ("fAdaptativeEmissive_ExposureOffset", Slot::Float(ae_offset)),
        ("fAdaptativeEmissive_FinalExposureMin", Slot::Float(ae_min)),
        ("fAdaptativeEmissive_FinalExposureMax", Slot::Float(ae_max)),
        ("bBackLighting", Slot::Bool(&mut m.back_lighting)),
        ("bReceiveShadows", Slot::Bool(&mut m.receive_shadows)),
        ("bHideSecret", Slot::Bool(&mut m.hide_secret)),
        ("bCastShadows", Slot::Bool(&mut m.cast_shadows)),
        ("bDissolveFade", Slot::Bool(&mut m.dissolve_fade)),
        ("bAssumeShadowmask", Slot::Bool(&mut m.assume_shadowmask)),
        ("bGlowmap", Slot::Bool(&mut m.glowmap)),
        (
            "bEnvironmentMappingWindow",
            Slot::Bool(&mut m.environment_mapping_window),
        ),
        (
            "bEnvironmentMappingEye",
            Slot::Bool(&mut m.environment_mapping_eye),
        ),
        ("bHair", Slot::Bool(&mut m.hair)),
        ("cHairTintColor", Slot::Color(&mut m.hair_tint_color)),
        ("bTree", Slot::Bool(&mut m.tree)),
        ("bFacegen", Slot::Bool(&mut m.facegen)),
        ("bSkinTint", Slot::Bool(&mut m.skin_tint)),
        ("bTessellate", Slot::Bool(&mut m.tessellate)),
        ("fDisplacementTextureBias", Slot::Float(d_bias)),
        ("fDisplacementTextureScale", Slot::Float(d_scale)),
        ("fTessellationPnScale", Slot::Float(t_pn)),
        ("fTessellationBaseFactor", Slot::Float(t_base)),
        ("fTessellationFadeDistance", Slot::Float(t_fade)),
        (
            "fGrayscaleToPaletteScale",
            Slot::Float(&mut m.grayscale_to_palette_scale),
        ),
        ("bSkewSpecularAlpha", Slot::Bool(&mut m.skew_specular_alpha)),
        ("bTerrain", Slot::Bool(&mut m.terrain)),
        ("fTerrainThresholdFalloff", Slot::Float(tr_falloff)),
        ("fTerrainTilingDistance", Slot::Float(tr_tiling)),
        ("fTerrainRotationAngle", Slot::Float(tr_rotation)),
        ("UnkInt1", Slot::U32(&mut m.terrain_unknown)),
    ]);
    v
}

fn bgem_slots(m: &mut Bgem) -> Vec<(&'static str, Slot<'_>)> {
    let [ae_offset, ae_min, ae_max] = &mut m.adaptive_emissive_exposure;
    let mut v = base_slots(&mut m.base);
    v.extend([
        ("sBaseTexture", Slot::Text(&mut m.base_texture)),
        ("sGrayscaleTexture", Slot::Text(&mut m.grayscale_texture)),
        ("sEnvmapTexture", Slot::Text(&mut m.envmap_texture)),
        ("sNormalTexture", Slot::Text(&mut m.normal_texture)),
        ("sEnvmapMaskTexture", Slot::Text(&mut m.envmap_mask_texture)),
        ("sSpecularTexture", Slot::Text(&mut m.specular_texture)),
        ("sLightingTexture", Slot::Text(&mut m.lighting_texture)),
        ("sGlowTexture", Slot::Text(&mut m.glow_texture)),
        (
            "sGlassRoughnessScratch",
            Slot::Text(&mut m.glass_roughness_scratch),
        ),
        ("sGlassDirtOverlay", Slot::Text(&mut m.glass_dirt_overlay)),
        ("bGlassEnabled", Slot::Bool(&mut m.glass_enabled)),
        (
            "cGlassFresnelColor",
            Slot::Color(&mut m.glass_fresnel_color),
        ),
        (
            "fGlassRefractionScaleBase",
            Slot::Float(&mut m.glass_refraction_scale_base),
        ),
        (
            "fGlassBlurScaleBase",
            Slot::Float(&mut m.glass_blur_scale_base),
        ),
        (
            "fGlassBlurScaleFactor",
            Slot::Float(&mut m.glass_blur_scale_factor),
        ),
        ("bBloodEnabled", Slot::Bool(&mut m.blood_enabled)),
        (
            "bEffectLightingEnabled",
            Slot::Bool(&mut m.effect_lighting_enabled),
        ),
        ("bFalloffEnabled", Slot::Bool(&mut m.falloff_enabled)),
        (
            "bFalloffColorEnabled",
            Slot::Bool(&mut m.falloff_color_enabled),
        ),
        (
            "bGrayscaleToPaletteAlpha",
            Slot::Bool(&mut m.grayscale_to_palette_alpha),
        ),
        ("bSoftEnabled", Slot::Bool(&mut m.soft_enabled)),
        ("cBaseColor", Slot::Color(&mut m.base_color)),
        ("fBaseColorScale", Slot::Float(&mut m.base_color_scale)),
        (
            "fFalloffStartAngle",
            Slot::Float(&mut m.falloff_start_angle),
        ),
        ("fFalloffStopAngle", Slot::Float(&mut m.falloff_stop_angle)),
        (
            "fFalloffStartOpacity",
            Slot::Float(&mut m.falloff_start_opacity),
        ),
        (
            "fFalloffStopOpacity",
            Slot::Float(&mut m.falloff_stop_opacity),
        ),
        ("fLightingInfluence", Slot::Float(&mut m.lighting_influence)),
        ("iEnvmapMinLOD", Slot::Byte(&mut m.envmap_min_lod)),
        ("fSoftDepth", Slot::Float(&mut m.soft_depth)),
        ("cEmittanceColor", Slot::Color(&mut m.emittance_color)),
        ("fAdaptativeEmissive_ExposureOffset", Slot::Float(ae_offset)),
        ("fAdaptativeEmissive_FinalExposureMin", Slot::Float(ae_min)),
        ("fAdaptativeEmissive_FinalExposureMax", Slot::Float(ae_max)),
        ("bGlowmap", Slot::Bool(&mut m.glowmap)),
        ("bEffectPbrSpecular", Slot::Bool(&mut m.effect_pbr_specular)),
    ]);
    v
}

const BLEND: [(&str, (u8, u32, u32)); 5] = [
    ("Unknown", (0, 6, 7)),
    ("None", (0, 0, 0)),
    ("Standard", (1, 6, 7)),
    ("Additive", (1, 6, 0)),
    ("Multiplicative", (1, 4, 1)),
];

const MASKS: [(&str, u8); 6] = [
    ("bWriteMaskAlbedo", 1),
    ("bWriteMaskNormal", 2),
    ("bWriteMaskSpecular", 4),
    ("bWriteMaskAmbientOcclusion", 8),
    ("bWriteMaskEmissive", 16),
    ("bWriteMaskGloss", 32),
];

fn bad(key: &str, want: &str, v: &Value) -> Error {
    Error::invalid(format!("material JSON: {key} should be {want}, found {v}"))
}

fn get_bool(key: &str, v: &Value) -> Result<bool> {
    match v {
        Value::Bool(b) => Ok(*b),
        Value::Number(n) => Ok(n.as_f64().is_some_and(|x| x != 0.0)),
        _ => Err(bad(key, "true or false", v)),
    }
}

fn get_f64(key: &str, v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| bad(key, "a number", v))
}

fn get_int(key: &str, v: &Value, max: f64) -> Result<f64> {
    let x = get_f64(key, v)?;
    if x.fract() != 0.0 || !(0.0..=max).contains(&x) {
        return Err(bad(key, &format!("a whole number from 0 to {max}"), v));
    }
    Ok(x)
}

/// Material Editor's `Color.FromHexString`: `#rrggbb` or `#rgb`, anything
/// else white.
fn parse_color(s: &str) -> [f32; 3] {
    let t = s.trim().to_ascii_lowercase();
    let t = t.strip_prefix('#').unwrap_or(&t);
    let v = match t.len() {
        3 => u32::from_str_radix(t, 16).ok().map(|v| {
            let v = ((v & 0xF00) << 8) | ((v & 0x0F0) << 4) | (v & 0x00F);
            v | (v << 4)
        }),
        6 => u32::from_str_radix(t, 16).ok(),
        _ => None,
    };
    match v {
        Some(v) => [(v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF].map(|c| c as f32 / 255.0),
        None => [1.0, 1.0, 1.0],
    }
}

/// Material Editor's `Color.ToHexString` (truncates, as its byte cast does).
fn color_hex(c: [f32; 3]) -> String {
    let b = c.map(|x| (x * 255.0).clamp(0.0, 255.0) as u8);
    format!("#{:02x}{:02x}{:02x}", b[0], b[1], b[2])
}

fn fill(slots: Vec<(&'static str, Slot<'_>)>, map: &Map<String, Value>) -> Result<()> {
    for (key, slot) in slots {
        let Some(v) = map.get(key) else { continue };
        match slot {
            Slot::Bool(b) => *b = get_bool(key, v)?,
            Slot::Float(f) => *f = get_f64(key, v)? as f32,
            Slot::Byte(b) => *b = get_int(key, v, 255.0)? as u8,
            Slot::U32(u) => *u = get_int(key, v, u32::MAX as f64)? as u32,
            Slot::Text(s) => *s = v.as_str().ok_or_else(|| bad(key, "text", v))?.to_string(),
            Slot::Color(c) => *c = parse_color(v.as_str().ok_or_else(|| bad(key, "text", v))?),
        }
    }
    Ok(())
}

/// The keys handled outside the slot tables.
fn fill_base(b: &mut Base, map: &Map<String, Value>) -> Result<()> {
    let tile = |key: &str, bit: u32, flags: u32| -> Result<u32> {
        Ok(match map.get(key) {
            Some(v) if get_bool(key, v)? => flags | bit,
            Some(_) => flags & !bit,
            None => flags,
        })
    };
    b.tile_flags = tile("bTileU", 2, b.tile_flags)?;
    b.tile_flags = tile("bTileV", 1, b.tile_flags)?;
    if let Some(v) = map.get("eAlphaBlendMode") {
        let s = v
            .as_str()
            .ok_or_else(|| bad("eAlphaBlendMode", "text", v))?;
        b.alpha_blend = BLEND
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(s.trim()))
            .map_or((0, 0, 0), |&(_, t)| t);
    }
    for (key, bit) in MASKS {
        if let Some(v) = map.get(key) {
            if get_bool(key, v)? {
                b.mask_writes |= bit;
            } else {
                b.mask_writes &= !bit;
            }
        }
    }
    Ok(())
}

fn object(bytes: &[u8]) -> Result<Map<String, Value>> {
    let b = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    match serde_json::from_slice::<Value>(b) {
        Ok(Value::Object(m)) => Ok(m),
        Ok(_) => Err(Error::invalid("material JSON is not an object")),
        Err(e) => Err(Error::invalid(format!("material JSON: {e}"))),
    }
}

/// Keys only one kind has, used to tell a `.bgem` from a `.bgsm`.
const BGEM_ONLY: [&str; 6] = [
    "sBaseTexture",
    "cBaseColor",
    "bBloodEnabled",
    "bEffectLightingEnabled",
    "bFalloffEnabled",
    "fLightingInfluence",
];
const BGSM_ONLY: [&str; 5] = [
    "sDiffuseTexture",
    "sSmoothSpecTexture",
    "bSpecularEnabled",
    "fSmoothness",
    "bReceiveShadows",
];

/// Parse a JSON material. Which kind it is comes from its keys.
pub fn parse(bytes: &[u8]) -> Result<Material> {
    let map = object(bytes)?;
    let has = |keys: &[&str]| keys.iter().any(|k| map.contains_key(*k));
    let (gem, sm) = (has(&BGEM_ONLY), has(&BGSM_ONLY));
    if gem == sm {
        return Err(Error::invalid(if gem {
            "material JSON has both .bgsm and .bgem keys"
        } else {
            "material JSON has neither .bgsm nor .bgem keys"
        }));
    }
    let env = (
        map.get("bEnvironmentMapping")
            .map(|v| get_bool("bEnvironmentMapping", v))
            .transpose()?,
        map.get("fEnvironmentMappingMaskScale")
            .map(|v| get_f64("fEnvironmentMappingMaskScale", v))
            .transpose()?,
    );
    if gem {
        let mut m = Bgem::new(2);
        fill(bgem_slots(&mut m), &map)?;
        fill_base(&mut m.base, &map)?;
        // Version 2 keeps environment mapping in the shared part.
        if let Some(e) = env.0 {
            m.base.environment_mapping = e;
        }
        if let Some(s) = env.1 {
            m.base.environment_mapping_mask_scale = s as f32;
        }
        Ok(Material::Bgem(Box::new(m)))
    } else {
        let mut m = Bgsm::new(2);
        fill(bgsm_slots(&mut m), &map)?;
        fill_base(&mut m.base, &map)?;
        if let Some(e) = env.0 {
            m.base.environment_mapping = e;
        }
        if let Some(s) = env.1 {
            m.base.environment_mapping_mask_scale = s as f32;
        }
        Ok(Material::Bgsm(Box::new(m)))
    }
}

fn number(x: f32) -> Value {
    if x.fract() == 0.0 && x.abs() < 1e15 {
        Value::Number(Number::from(x as i64))
    } else {
        Number::from_f64(x as f64).map_or(Value::Null, Value::Number)
    }
}

fn dump(slots: Vec<(&'static str, Slot<'_>)>, map: &mut Map<String, Value>) {
    for (key, slot) in slots {
        let v = match slot {
            Slot::Bool(b) => Value::Bool(*b),
            Slot::Float(f) => number(*f),
            Slot::Byte(b) => Value::Number(Number::from(*b)),
            Slot::U32(u) => Value::Number(Number::from(*u)),
            Slot::Text(s) => Value::String(s.clone()),
            Slot::Color(c) => Value::String(color_hex(*c)),
        };
        map.insert(key.to_string(), v);
    }
}

fn dump_base(b: &Base, map: &mut Map<String, Value>) {
    map.insert("bTileU".into(), Value::Bool(b.tile_flags & 2 != 0));
    map.insert("bTileV".into(), Value::Bool(b.tile_flags & 1 != 0));
    let blend = BLEND
        .iter()
        .find(|(_, t)| *t == b.alpha_blend)
        .map_or("", |(n, _)| n);
    map.insert("eAlphaBlendMode".into(), Value::String(blend.into()));
    for (key, bit) in MASKS {
        map.insert(key.into(), Value::Bool(b.mask_writes & bit != 0));
    }
    map.insert(
        "bEnvironmentMapping".into(),
        Value::Bool(b.environment_mapping),
    );
    map.insert(
        "fEnvironmentMappingMaskScale".into(),
        number(b.environment_mapping_mask_scale),
    );
}

/// Write a version 2 material as JSON, keys sorted, four-space indent and
/// CRLF line ends like Fallout 34's files. A blend triple with no name is
/// written as `""`, which reads back as None.
pub fn write(m: &Material) -> Result<Vec<u8>> {
    if m.version() != 2 {
        return Err(Error::unsupported(format!(
            "JSON for a version {} material (only version 2)",
            m.version()
        )));
    }
    let mut map = Map::new();
    match m {
        Material::Bgsm(b) => {
            let mut c = (**b).clone();
            dump(bgsm_slots(&mut c), &mut map);
            dump_base(&c.base, &mut map);
        }
        Material::Bgem(b) => {
            let mut c = (**b).clone();
            dump(bgem_slots(&mut c), &mut map);
            dump_base(&c.base, &mut map);
        }
    }
    let mut out = Vec::new();
    let fmt = serde_json::ser::PrettyFormatter::with_indent(b"    ");
    let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
    serde::Serialize::serialize(&Value::Object(map), &mut ser)
        .map_err(|e| Error::invalid(format!("material JSON: {e}")))?;
    let text = String::from_utf8(out).map_err(|e| Error::invalid(e.to_string()))?;
    Ok(text.replace('\n', "\r\n").into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bgsm::BlendMode;

    /// Every key Fallout 34 writes in a `.bgsm`, with values made up here.
    const SAMPLE_BGSM: &str = r##"{
        "UnkInt1": 0, "bAlphaTest": true, "bAnisoLighting": false,
        "bAssumeShadowmask": false, "bBackLighting": false, "bCastShadows": true,
        "bCustomPorosity": false, "bDecal": true, "bDecalNoFade": false,
        "bDepthBias": false, "bDissolveFade": false, "bEmitEnabled": false,
        "bEnableEditorAlphaRef": false, "bEnvironmentMapping": true,
        "bEnvironmentMappingEye": false, "bEnvironmentMappingWindow": false,
        "bExternalEmittance": false, "bFacegen": false, "bGlowmap": false,
        "bGrayscaleToPaletteColor": false, "bHair": false, "bHideSecret": false,
        "bModelSpaceNormals": false, "bNonOccluder": false, "bPBR": false,
        "bReceiveShadows": false, "bRefraction": false, "bRimLighting": false,
        "bScreenSpaceReflections": false, "bSkewSpecularAlpha": false,
        "bSkinTint": false, "bSpecularEnabled": false, "bSubsurfaceLighting": false,
        "bTerrain": false, "bTessellate": false, "bTileU": true, "bTileV": false,
        "bTranslucency": false, "bTranslucencyMixAlbedoWithSubsurfaceColor": false,
        "bTranslucencyThickObject": false, "bTree": false, "bTwoSided": false,
        "bUseAdaptativeEmissive": false, "bWetnessControl_ScreenSpaceReflections": false,
        "bWriteMaskAlbedo": false, "bWriteMaskAmbientOcclusion": false,
        "bWriteMaskEmissive": false, "bWriteMaskGloss": false,
        "bWriteMaskNormal": false, "bWriteMaskSpecular": false,
        "bZBufferTest": true, "bZBufferWrite": false,
        "cEmittanceColor": "#000000", "cHairTintColor": "#808080",
        "cSpecularColor": "#ff8000", "cTranslucencySubsurfaceColor": "#000000",
        "eAlphaBlendMode": "Standard",
        "fAdaptativeEmissive_ExposureOffset": 0,
        "fAdaptativeEmissive_FinalExposureMax": 0,
        "fAdaptativeEmissive_FinalExposureMin": 0,
        "fAlpha": 1, "fAlphaTestRef": 60, "fBackLightPower": 0,
        "fDisplacementTextureBias": 0, "fDisplacementTextureScale": 1,
        "fEmittanceMult": 9, "fEnvironmentMappingMaskScale": 1,
        "fFresnelPower": 5, "fGrayscaleToPaletteScale": 0, "fLumEmittance": 0,
        "fPorosityValue": 0, "fRefractionFalloff": 0, "fRefractionPower": 0,
        "fRimPower": 0, "fSmoothness": 1, "fSpecularMult": 0,
        "fSubsurfaceLightingRolloff": 0.30000001192092896,
        "fTerrainRotationAngle": 0, "fTerrainThresholdFalloff": 0,
        "fTerrainTilingDistance": 0, "fTessellationBaseFactor": 0,
        "fTessellationFadeDistance": 0, "fTessellationPnScale": 0,
        "fTranslucencyTransmissiveScale": 0, "fTranslucencyTurbulence": 0,
        "fUOffset": 0, "fUScale": 2, "fVOffset": 0.5, "fVScale": 1,
        "fWetnessControl_EnvMapScale": -1, "fWetnessControl_FresnelPower": -1,
        "fWetnessControl_Metalness": -1, "fWetnessControl_SpecMinvar": -1,
        "fWetnessControl_SpecPowerScale": -1, "fWetnessControl_SpecScale": -1,
        "sDiffuseTexture": "test\\wall_d.dds", "sDisplacementTexture": "",
        "sDistanceFieldAlphaTexture": "", "sEnvmapTexture": "test\\shiny_e.dds",
        "sFlowTexture": "", "sGlowTexture": "", "sGreyscaleTexture": "",
        "sInnerLayerTexture": "", "sLightingTexture": "",
        "sNormalTexture": "test\\wall_n.dds", "sRootMaterialPath": "",
        "sSmoothSpecTexture": "", "sSpecularTexture": "", "sWrinklesTexture": ""
    }"##;

    #[test]
    fn reads_a_fallout34_style_bgsm() {
        let bytes = format!("\u{feff}\r\n{SAMPLE_BGSM}");
        assert!(is_json(bytes.as_bytes()));
        let Material::Bgsm(m) = Material::parse(bytes.as_bytes()).unwrap() else {
            panic!("not a bgsm")
        };
        assert_eq!(m.base.version, 2);
        assert_eq!(m.base.tile_flags, 2);
        assert_eq!(m.base.uv_offset, [0.0, 0.5]);
        assert_eq!(m.base.uv_scale, [2.0, 1.0]);
        assert_eq!(m.base.blend_mode(), BlendMode::Standard);
        assert_eq!(m.base.alpha_test_ref, 60);
        assert!(m.base.alpha_test && m.base.decal && !m.base.z_buffer_write);
        assert!(m.base.environment_mapping);
        assert_eq!(m.base.mask_writes, 0);
        assert_eq!(m.diffuse_texture, "test\\wall_d.dds");
        assert_eq!(m.envmap_texture, "test\\shiny_e.dds");
        assert_eq!(m.specular_color, [1.0, 128.0 / 255.0, 0.0]);
        assert_eq!(m.emittance_color, [0.0; 3]);
        assert_eq!(m.emittance_mult, 9.0);
        assert!(!m.specular_enabled && !m.receive_shadows && m.cast_shadows);
        assert_eq!(m.specular_mult, 0.0);
        assert_eq!(m.subsurface_lighting_rolloff, 0.3);
        assert_eq!(m.displacement_params, [0.0, 1.0, 0.0, 0.0, 0.0]);
        assert_eq!(m.wetness_metalness, -1.0);
    }

    #[test]
    fn json_round_trips_and_binary_agrees() {
        let m = Material::parse(SAMPLE_BGSM.as_bytes()).unwrap();
        let text = write(&m).unwrap();
        assert!(text.starts_with(b"{\r\n    \"UnkInt1\": 0,\r\n"));
        assert_eq!(Material::parse(&text).unwrap(), m);
        // The binary form writes and reads back stably. It holds less:
        // version 2 stores no write masks or translucency colour, and the
        // emittance colour only when emission is on.
        let bin = m.to_bytes();
        assert_eq!(Material::parse(&bin).unwrap().to_bytes(), bin);
    }

    #[test]
    fn rewrites_keep_the_original_form() {
        let m = Material::parse(SAMPLE_BGSM.as_bytes()).unwrap();
        assert!(is_json(&m.to_bytes_like(SAMPLE_BGSM.as_bytes()).unwrap()));
        let bin = m.to_bytes();
        assert_eq!(m.to_bytes_like(&bin).unwrap(), bin);
    }

    #[test]
    fn missing_keys_keep_material_editor_defaults() {
        let Material::Bgsm(m) = Material::parse(br#"{"sDiffuseTexture": "a.dds"}"#).unwrap() else {
            panic!()
        };
        let mut want = Bgsm::new(2);
        want.diffuse_texture = "a.dds".into();
        assert_eq!(*m, want);
    }

    #[test]
    fn reads_bgem_and_blend_names() {
        let gem = |blend: &str| {
            let t = format!(
                r##"{{"sBaseTexture": "fx\\glow.dds", "eAlphaBlendMode": "{blend}",
                    "cBaseColor": "#fff", "bEnvironmentMapping": true,
                    "fEnvironmentMappingMaskScale": 0, "iEnvmapMinLOD": 3,
                    "bFalloffEnabled": true, "fSoftDepth": 0, "bCastShadows": true}}"##
            );
            match Material::parse(t.as_bytes()).unwrap() {
                Material::Bgem(m) => m,
                _ => panic!("not a bgem"),
            }
        };
        let m = gem("multiplicative");
        assert_eq!(m.base.blend_mode(), BlendMode::Multiplicative);
        assert_eq!(m.base_texture, "fx\\glow.dds");
        assert_eq!(m.base_color, [1.0; 3]);
        assert!(m.base.environment_mapping && !m.environment_mapping);
        assert_eq!(m.base.environment_mapping_mask_scale, 0.0);
        assert_eq!((m.envmap_min_lod, m.soft_depth), (3, 0.0));
        assert!(m.falloff_enabled);
        assert_eq!(gem("Additive").base.blend_mode(), BlendMode::Additive);
        assert_eq!(gem("Unknown").base.blend_mode(), BlendMode::Unknown);
        // Material Editor reads an unrecognised name, "" included, as None.
        assert_eq!(gem("").base.blend_mode(), BlendMode::None);
        assert_eq!(gem("Bogus").base.blend_mode(), BlendMode::None);
        let m = Material::Bgem(gem("Standard"));
        assert_eq!(Material::parse(&write(&m).unwrap()).unwrap(), m);
    }

    #[test]
    fn rejects_what_it_cannot_read() {
        for bad in [
            &b"{"[..],
            b"[1, 2]",
            b"{}",
            br#"{"sDiffuseTexture": "a", "sBaseTexture": "b"}"#,
            br#"{"sDiffuseTexture": 5}"#,
            br#"{"sDiffuseTexture": "a", "fAlphaTestRef": 300}"#,
            br#"{"sDiffuseTexture": "a", "fAlphaTestRef": 1.5}"#,
            br#"{"sDiffuseTexture": "a", "bTileU": "yes"}"#,
            br#"{"sDiffuseTexture": "a", "fSmoothness": null}"#,
        ] {
            assert!(
                Material::parse(bad).is_err(),
                "{}",
                String::from_utf8_lossy(bad)
            );
        }
        assert!(!is_json(b"BGSM\x02\0\0\0"));
        let mut v20 = Material::Bgsm(Box::new(Bgsm::new(20)));
        assert!(write(&v20).is_err());
        if let Material::Bgsm(m) = &mut v20 {
            m.base.version = 2;
        }
        assert!(write(&v20).is_ok());
    }

    #[test]
    fn colors_follow_material_editor() {
        assert_eq!(parse_color("#808080"), [128.0 / 255.0; 3]);
        assert_eq!(parse_color("FFF"), [1.0; 3]);
        assert_eq!(parse_color("#f80"), [1.0, 136.0 / 255.0, 0.0]);
        assert_eq!(parse_color("nonsense"), [1.0; 3]);
        assert_eq!(color_hex([1.0, 0.5, 0.0]), "#ff7f00");
        assert_eq!(color_hex(parse_color("#123456")), "#123456");
    }

    /// The Fallout 34 files in `$NNV_REAL_SAMPLES/fo34json` (not committed).
    #[test]
    fn real_fallout34_json_materials() {
        let Some(dir) = std::env::var_os("NNV_REAL_SAMPLES") else {
            return;
        };
        let dir = std::path::Path::new(&dir).join("fo34json");
        let Ok(rd) = std::fs::read_dir(&dir) else {
            return;
        };
        let mut n = 0;
        for e in rd {
            let p = e.unwrap().path();
            let bytes = std::fs::read(&p).unwrap();
            let m = Material::parse(&bytes).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            let ext = p
                .extension()
                .unwrap()
                .to_string_lossy()
                .to_ascii_lowercase();
            assert_eq!(
                ext == "bgem",
                matches!(m, Material::Bgem(_)),
                "{}",
                p.display()
            );
            assert_eq!(Material::parse(&write(&m).unwrap()).unwrap(), m);
            let bin = m.to_bytes();
            assert_eq!(Material::parse(&bin).unwrap().to_bytes(), bin);
            assert!(!m.textures().is_empty() || p.to_string_lossy().contains("panel06"));
            n += 1;
        }
        eprintln!("{n} Fallout 34 JSON materials");
    }
}
