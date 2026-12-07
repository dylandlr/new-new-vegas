//! Fallout 4 `BSLightingShaderProperty` (NIF stream 130): the lighting values
//! a mesh carries itself. When the property's name is a `.bgsm` path the
//! material file overrides most of them; when it is not, these are what the
//! game uses. Layout from niftools `nif.xml` (fields gated on BSVER 130).

use crate::error::{Error, Result};
use crate::nif::Nif;
use crate::reader::Reader;
use serde::Serialize;

/// `Fallout4ShaderPropertyFlags1` bits used here.
pub mod flags1 {
    /// Specular lighting on.
    pub const SPECULAR: u32 = 1 << 0;
    /// Skinned geometry.
    pub const SKINNED: u32 = 1 << 1;
    /// Environment mapping on.
    pub const ENVIRONMENT_MAPPING: u32 = 1 << 7;
    /// Model-space normal map.
    pub const MODEL_SPACE_NORMALS: u32 = 1 << 12;
}

/// Byte offsets of the patchable fields inside the block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Offsets {
    /// Shader flags 1.
    pub flags1: usize,
    /// Smoothness (f32).
    pub smoothness: usize,
    /// Specular colour (3 x f32).
    pub specular_color: usize,
    /// Specular strength (f32).
    pub specular_strength: usize,
    /// Environment map scale, for shader type 1.
    pub env_map_scale: Option<usize>,
}

/// The lighting-relevant fields of one Fallout 4 lighting shader.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Fo4LightingShader {
    /// Block index.
    pub block: usize,
    /// `BSLightingShaderType` (0 default, 1 environment map, 5 skin tint...).
    pub shader_type: u32,
    /// Name: a material path, or empty / a plain name for inline shaders.
    pub name: String,
    /// Shader flags 1 (see [`flags1`]).
    pub flags1: u32,
    /// Shader flags 2.
    pub flags2: u32,
    /// `BSShaderTextureSet` block reference.
    pub texture_set: i32,
    /// Emissive colour.
    pub emissive_color: [f32; 3],
    /// Emissive multiplier.
    pub emissive_multiple: f32,
    /// Opacity.
    pub alpha: f32,
    /// Smoothness (multiplies the `_s` green channel).
    pub smoothness: f32,
    /// Specular colour.
    pub specular_color: [f32; 3],
    /// Specular strength (multiplies the `_s` red channel).
    pub specular_strength: f32,
    /// Fresnel power.
    pub fresnel_power: f32,
    /// Environment map scale (shader type 1 only).
    pub env_map_scale: Option<f32>,
    /// Bytes left after the fields this reader knows for the shader type
    /// (0 for types 0 and 1 when the layout matched).
    pub trailing: usize,
    /// Where the patchable fields are.
    #[serde(skip)]
    pub offsets: Offsets,
}

impl Fo4LightingShader {
    /// True when a material file supplies the lighting.
    pub fn uses_material_file(&self) -> bool {
        let n = self.name.to_ascii_lowercase();
        n.ends_with(".bgsm") || n.ends_with(".bgem")
    }

    /// True when the shader has specular on.
    pub fn specular_on(&self) -> bool {
        self.flags1 & flags1::SPECULAR != 0
    }
}

/// Parse one `BSLightingShaderProperty` block body of a stream-130 file.
pub fn parse_fo4(nif: &Nif, block: usize) -> Result<Fo4LightingShader> {
    if nif.bs_version() != 130 {
        return Err(Error::unsupported(format!(
            "lighting shader layout for stream {} (only 130 is read)",
            nif.bs_version()
        )));
    }
    if nif.block_type(block) != "BSLightingShaderProperty" {
        return Err(Error::invalid(format!(
            "block {block} is {}",
            nif.block_type(block)
        )));
    }
    let b = &nif.blocks[block];
    let mut r = Reader::new(b);
    let shader_type = r.u32()?;
    let name_idx = r.u32()?;
    let extra = r.u32()? as usize;
    if extra > 1024 {
        return Err(Error::invalid(format!("{extra} extra data refs")));
    }
    r.skip(extra * 4)?;
    let _controller = r.i32()?;
    let o_flags1 = r.pos();
    let flags1 = r.u32()?;
    let flags2 = r.u32()?;
    r.skip(16)?; // UV offset, UV scale
    let texture_set = r.i32()?;
    let emissive_color = r.vec3()?;
    let emissive_multiple = r.f32()?;
    let _root_material = r.u32()?;
    let _clamp = r.u32()?;
    let alpha = r.f32()?;
    let _refraction = r.f32()?;
    let o_smooth = r.pos();
    let smoothness = r.f32()?;
    let o_spec_color = r.pos();
    let specular_color = r.vec3()?;
    let o_spec_strength = r.pos();
    let specular_strength = r.f32()?;
    let _subsurface_rolloff = r.f32()?;
    let rim = r.f32()?;
    if (f32::MAX..f32::INFINITY).contains(&rim) {
        let _backlight = r.f32()?;
    }
    let _grayscale_scale = r.f32()?;
    let fresnel_power = r.f32()?;
    r.skip(6 * 4)?; // wetness: spec scale, spec power, min var, env map scale, fresnel, metalness
    let mut env_map_scale = None;
    let mut o_env = None;
    if shader_type == 1 {
        o_env = Some(r.pos());
        env_map_scale = Some(r.f32()?);
        let _ssr = r.bool8()?;
        let _wet_ssr = r.bool8()?;
    }
    Ok(Fo4LightingShader {
        block,
        shader_type,
        name: nif.string(name_idx).unwrap_or("").to_string(),
        flags1,
        flags2,
        texture_set,
        emissive_color,
        emissive_multiple,
        alpha,
        smoothness,
        specular_color,
        specular_strength,
        fresnel_power,
        env_map_scale,
        trailing: r.remaining(),
        offsets: Offsets {
            flags1: o_flags1,
            smoothness: o_smooth,
            specular_color: o_spec_color,
            specular_strength: o_spec_strength,
            env_map_scale: o_env,
        },
    })
}

/// Every lighting shader of a stream-130 file, each parsed or failed.
pub fn fo4_shaders(nif: &Nif) -> Vec<(usize, Result<Fo4LightingShader>)> {
    (0..nif.blocks.len())
        .filter(|&i| nif.block_type(i) == "BSLightingShaderProperty")
        .map(|i| (i, parse_fo4(nif, i)))
        .collect()
}

/// New values for a shader. Fields left `None` are kept.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Patch {
    /// Smoothness.
    pub smoothness: Option<f32>,
    /// Specular strength.
    pub specular_strength: Option<f32>,
    /// Specular colour.
    pub specular_color: Option<[f32; 3]>,
    /// Turn specular on.
    pub specular_on: bool,
}

/// Write new values in place. Block sizes do not change.
pub fn patch_fo4(nif: &mut Nif, block: usize, p: &Patch) -> Result<()> {
    let s = parse_fo4(nif, block)?;
    let b = &mut nif.blocks[block];
    let put = |b: &mut Vec<u8>, at: usize, v: f32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    if let Some(v) = p.smoothness {
        put(b, s.offsets.smoothness, v);
    }
    if let Some(v) = p.specular_strength {
        put(b, s.offsets.specular_strength, v);
    }
    if let Some(c) = p.specular_color {
        for (k, v) in c.into_iter().enumerate() {
            put(b, s.offsets.specular_color + 4 * k, v);
        }
    }
    if p.specular_on {
        let f = s.flags1 | flags1::SPECULAR;
        b[s.offsets.flags1..s.offsets.flags1 + 4].copy_from_slice(&f.to_le_bytes());
    }
    Ok(())
}

/// Paths of a `BSShaderTextureSet` block.
pub fn texture_set(nif: &Nif, block: i32) -> Result<Vec<String>> {
    let i = usize::try_from(block).map_err(|_| Error::invalid("no texture set"))?;
    if i >= nif.blocks.len() || nif.block_type(i) != "BSShaderTextureSet" {
        return Err(Error::invalid(format!(
            "block {block} is not a texture set"
        )));
    }
    crate::nif::read_texture_set(&nif.blocks[i])
}

/// The diffuse, normal and smooth/spec maps of a texture set: slots 0 and 1,
/// and the first path ending `_s.dds` (Fallout 4 puts it in slot 7).
pub fn main_maps(paths: &[String]) -> (Option<&str>, Option<&str>, Option<&str>) {
    let get = |i: usize| paths.get(i).map(|s| s.as_str()).filter(|s| !s.is_empty());
    let spec = paths
        .iter()
        .map(|s| s.as_str())
        .find(|s| s.to_ascii_lowercase().ends_with("_s.dds"))
        .or_else(|| get(7));
    (get(0), get(1), spec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    #[test]
    fn reads_and_patches_the_fixture_shader() {
        let mut nif = Nif::parse(&fixtures::fo4_mesh()).unwrap();
        let shaders = fo4_shaders(&nif);
        assert_eq!(shaders.len(), 1);
        let s = shaders[0].1.as_ref().unwrap();
        assert!(s.uses_material_file());
        assert_eq!(s.texture_set, 3);
        assert_eq!((s.smoothness, s.fresnel_power, s.trailing), (0.8, 5.0, 0));
        let p = Patch {
            smoothness: Some(0.25),
            specular_strength: Some(2.0),
            specular_color: None,
            specular_on: true,
        };
        patch_fo4(&mut nif, s.block, &p).unwrap();
        let again = parse_fo4(&Nif::parse(&nif.to_bytes()).unwrap(), s.block).unwrap();
        assert_eq!((again.smoothness, again.specular_strength), (0.25, 2.0));
        assert!(again.specular_on());
        let ts = texture_set(&nif, again.texture_set).unwrap();
        assert_eq!(main_maps(&ts).0, Some("textures\\clutter\\can01_d.dds"));
    }

    /// Real FO4 meshes (set `NNV_REAL_SAMPLES`): every lighting shader must
    /// parse to the end of its block for types 0 and 1, with sane values.
    #[test]
    fn real_fo4_shaders_parse_to_the_end() {
        let Ok(dir) = std::env::var("NNV_REAL_SAMPLES") else {
            return;
        };
        let mut seen = 0;
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if !p.extension().is_some_and(|x| x.eq_ignore_ascii_case("nif")) {
                continue;
            }
            let nif = Nif::parse(&std::fs::read(&p).unwrap()).unwrap();
            if nif.bs_version() != 130 {
                continue;
            }
            for (i, s) in fo4_shaders(&nif) {
                let s = s.unwrap_or_else(|e| panic!("{} block {i}: {e}", p.display()));
                if s.shader_type <= 1 {
                    assert_eq!(s.trailing, 0, "{} block {i}: {s:?}", p.display());
                }
                assert!((0.0..=1.0).contains(&s.smoothness), "{s:?}");
                assert!(s.fresnel_power > 0.0 && s.fresnel_power < 20.0, "{s:?}");
                assert!(
                    s.specular_color.iter().all(|c| (0.0..=1.0).contains(c)),
                    "{s:?}"
                );
                seen += 1;
            }
        }
        eprintln!("{seen} real FO4 lighting shaders checked");
    }
}
