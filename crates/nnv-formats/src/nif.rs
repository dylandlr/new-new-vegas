//! NetImmerse/Gamebryo `.nif` meshes as used by Fallout 3, New Vegas, Fallout 4
//! and Fallout 76: header, string table and raw blocks, with a summary of the
//! geometry, materials and textures a mesh uses.
//!
//! Field layouts follow the NifTools `nif.xml` (fo76utils' NifSkope build,
//! which includes the Fallout 76 additions). Bethesda files from 20.2.0.5 on
//! store every block's byte size in the header, so this module keeps blocks as
//! raw bytes and decodes only the few block types it needs. That makes reading
//! and writing exact for every block type, including ones it does not know.
//!
//! What this module does not do: decode vertex buffers, collision or skinning,
//! or convert a Fallout 76 (stream 155) mesh to Fallout 4 (stream 130). That
//! down-conversion changes block layouts and is left to a dedicated tool.

use crate::error::{Error, Result};
use crate::reader::{Reader, Writer, lossy, to_bytes};
use serde::Serialize;
use std::collections::BTreeMap;

const MAX_STR: usize = 1 << 16;
const NO_STRING: u32 = 0xFFFF_FFFF;

/// Build a NIF version number from its four dotted parts.
pub const fn ver(a: u32, b: u32, c: u32, d: u32) -> u32 {
    (a << 24) | (b << 16) | (c << 8) | d
}

/// Which game a file's Bethesda stream version belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Game {
    /// Stream 34 and below: Fallout 3 and New Vegas (Oblivion-era layouts).
    Fo3Fnv,
    /// Stream 83 to 100: Skyrim and Skyrim SE.
    Skyrim,
    /// Stream 130 to 139: Fallout 4.
    Fo4,
    /// Stream 155: Fallout 76.
    Fo76,
    /// Anything else (Starfield, non-Bethesda).
    Other,
}

impl Game {
    /// Classify a Bethesda stream version.
    pub fn from_bs_version(bs: u32) -> Game {
        match bs {
            1..=34 => Game::Fo3Fnv,
            83..=100 => Game::Skyrim,
            130..=139 => Game::Fo4,
            150..=159 => Game::Fo76,
            _ => Game::Other,
        }
    }
}

/// Bethesda stream header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BsHeader {
    /// Stream version: 34 FO3/FNV, 130 FO4, 155 FO76.
    pub version: u32,
    /// Raw export string bytes (length byte excluded, NUL included).
    pub author: Vec<u8>,
    /// Present when version > 130.
    pub unknown_int: Option<u32>,
    /// Present when version < 131.
    pub process_script: Option<Vec<u8>>,
    /// Export script.
    pub export_script: Vec<u8>,
    /// Present when 103 <= version < 170.
    pub max_filepath: Option<Vec<u8>>,
}

/// A parsed mesh file.
#[derive(Debug, Clone)]
pub struct Nif {
    /// Header line without the trailing newline.
    pub header_string: String,
    /// File version, e.g. `ver(20, 2, 0, 7)`.
    pub version: u32,
    /// Endian byte (1 = little).
    pub endian: u8,
    /// User version (11 FO3/FNV, 12 later).
    pub user_version: u32,
    /// Bethesda stream header.
    pub bs: Option<BsHeader>,
    /// Block type names.
    pub block_types: Vec<String>,
    /// Per-block index into `block_types` (raw, high bit preserved).
    pub block_type_index: Vec<u16>,
    /// Header string table.
    pub strings: Vec<String>,
    /// Group table.
    pub groups: Vec<u32>,
    /// Raw block bodies.
    pub blocks: Vec<Vec<u8>>,
    /// Raw footer (root list).
    pub footer: Vec<u8>,
}

impl Nif {
    /// Bethesda stream version, or 0 for non-Bethesda files.
    pub fn bs_version(&self) -> u32 {
        self.bs.as_ref().map_or(0, |b| b.version)
    }

    /// Game classification.
    pub fn game(&self) -> Game {
        Game::from_bs_version(self.bs_version())
    }

    /// Type name of block `i`.
    pub fn block_type(&self, i: usize) -> &str {
        self.block_type_index
            .get(i)
            .and_then(|&t| self.block_types.get((t & 0x7FFF) as usize))
            .map_or("?", |s| s.as_str())
    }

    /// Parse a complete file.
    pub fn parse(bytes: &[u8]) -> Result<Nif> {
        let nl = bytes
            .iter()
            .take(128)
            .position(|&b| b == b'\n')
            .ok_or_else(|| Error::BadMagic {
                expected: "Gamebryo/NetImmerse header line",
                found: lossy(&bytes[..bytes.len().min(20)]),
            })?;
        let header_string = lossy(&bytes[..nl]);
        if !header_string.starts_with("Gamebryo File Format")
            && !header_string.starts_with("NetImmerse File Format")
        {
            return Err(Error::BadMagic {
                expected: "Gamebryo/NetImmerse header line",
                found: header_string,
            });
        }
        let mut r = Reader::new(bytes);
        r.seek(nl + 1)?;
        let version = r.u32()?;
        if version < ver(20, 0, 0, 4) {
            return Err(Error::unsupported(format!(
                "NIF version {}",
                ver_string(version)
            )));
        }
        let endian = if version >= ver(20, 0, 0, 3) {
            r.u8()?
        } else {
            1
        };
        if endian != 1 {
            return Err(Error::unsupported("big-endian NIF"));
        }
        let user_version = r.u32()?;
        let num_blocks = r.u32()? as usize;
        let has_bs = (version == ver(10, 0, 1, 2)
            || version == ver(20, 2, 0, 7)
            || version == ver(20, 0, 0, 5)
            || (version >= ver(10, 1, 0, 0) && version <= ver(20, 0, 0, 4) && user_version <= 11))
            && user_version >= 3;
        let bs = if has_bs {
            let bsv = r.u32()?;
            let export = |r: &mut Reader| -> Result<Vec<u8>> {
                let n = r.u8()? as usize;
                Ok(r.bytes(n)?.to_vec())
            };
            let author = export(&mut r)?;
            let unknown_int = if bsv > 130 { Some(r.u32()?) } else { None };
            let process_script = if bsv < 131 {
                Some(export(&mut r)?)
            } else {
                None
            };
            let export_script = export(&mut r)?;
            if bsv >= 170 {
                return Err(Error::unsupported("Starfield NIF (stream 170+)"));
            }
            let max_filepath = if bsv >= 103 {
                Some(export(&mut r)?)
            } else {
                None
            };
            Some(BsHeader {
                version: bsv,
                author,
                unknown_int,
                process_script,
                export_script,
                max_filepath,
            })
        } else {
            None
        };
        if num_blocks > bytes.len() {
            return Err(Error::invalid(format!(
                "{num_blocks} blocks cannot fit in {} bytes",
                bytes.len()
            )));
        }
        let nt = r.u16()? as usize;
        let mut block_types = Vec::with_capacity(nt);
        for _ in 0..nt {
            block_types.push(r.sized_string_u32(MAX_STR)?);
        }
        let mut block_type_index = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            let t = r.u16()?;
            if (t & 0x7FFF) as usize >= nt {
                return Err(Error::invalid(format!(
                    "block type index {t} out of range ({nt} types)"
                )));
            }
            block_type_index.push(t);
        }
        if version < ver(20, 2, 0, 5) {
            return Err(Error::unsupported(format!(
                "NIF {} has no block size table; only 20.2.0.5 and later are handled",
                ver_string(version)
            )));
        }
        let mut sizes = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            sizes.push(r.u32()? as usize);
        }
        let ns = r.u32()? as usize;
        let _max_len = r.u32()?;
        if ns > bytes.len() {
            return Err(Error::invalid(format!(
                "{ns} strings cannot fit in {} bytes",
                bytes.len()
            )));
        }
        let mut strings = Vec::with_capacity(ns);
        for _ in 0..ns {
            strings.push(r.sized_string_u32(MAX_STR)?);
        }
        let ng = r.u32()? as usize;
        let mut groups = Vec::with_capacity(ng.min(1024));
        for _ in 0..ng {
            groups.push(r.u32()?);
        }
        let mut blocks = Vec::with_capacity(num_blocks);
        for (i, &n) in sizes.iter().enumerate() {
            let b = r.bytes(n).map_err(|_| {
                Error::invalid(format!(
                    "block {i} ({}) of {n} bytes runs past end of file",
                    block_types[(block_type_index[i] & 0x7FFF) as usize]
                ))
            })?;
            blocks.push(b.to_vec());
        }
        let footer = r.rest().to_vec();
        Ok(Nif {
            header_string,
            version,
            endian,
            user_version,
            bs,
            block_types,
            block_type_index,
            strings,
            groups,
            blocks,
            footer,
        })
    }

    /// Serialize. A parsed file written back unchanged is byte-identical.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.bytes(&to_bytes(&self.header_string)).u8(b'\n');
        w.u32(self.version);
        if self.version >= ver(20, 0, 0, 3) {
            w.u8(self.endian);
        }
        w.u32(self.user_version).u32(self.blocks.len() as u32);
        if let Some(bs) = &self.bs {
            let export = |w: &mut Writer, b: &[u8]| {
                w.u8(b.len() as u8).bytes(b);
            };
            w.u32(bs.version);
            export(&mut w, &bs.author);
            if let Some(u) = bs.unknown_int {
                w.u32(u);
            }
            if let Some(p) = &bs.process_script {
                export(&mut w, p);
            }
            export(&mut w, &bs.export_script);
            if let Some(m) = &bs.max_filepath {
                export(&mut w, m);
            }
        }
        w.u16(self.block_types.len() as u16);
        for t in &self.block_types {
            w.sized_string_u32(t, false);
        }
        for &t in &self.block_type_index {
            w.u16(t);
        }
        for b in &self.blocks {
            w.u32(b.len() as u32);
        }
        w.u32(self.strings.len() as u32);
        w.u32(
            self.strings
                .iter()
                .map(|s| to_bytes(s).len())
                .max()
                .unwrap_or(0) as u32,
        );
        for s in &self.strings {
            w.sized_string_u32(s, false);
        }
        w.u32(self.groups.len() as u32);
        for &g in &self.groups {
            w.u32(g);
        }
        for b in &self.blocks {
            w.bytes(b);
        }
        w.bytes(&self.footer);
        w.into_inner()
    }

    /// Look up a header string by index; `None` for the "no string" marker or out of range.
    pub fn string(&self, idx: u32) -> Option<&str> {
        if idx == NO_STRING {
            return None;
        }
        self.strings.get(idx as usize).map(|s| s.as_str())
    }

    /// Rewrite header strings in place. `f` returns the new value for strings
    /// it wants to change. Returns how many strings changed. Material paths in
    /// Fallout 4 / 76 meshes and `NiSourceTexture` file names live here.
    pub fn rewrite_strings(&mut self, mut f: impl FnMut(&str) -> Option<String>) -> usize {
        let mut n = 0;
        for s in self.strings.iter_mut() {
            if let Some(new) = f(s) {
                if new != *s {
                    *s = new;
                    n += 1;
                }
            }
        }
        n
    }

    /// Rewrite the paths inside every `BSShaderTextureSet` block. Returns how
    /// many paths changed.
    pub fn rewrite_texture_sets(
        &mut self,
        mut f: impl FnMut(&str) -> Option<String>,
    ) -> Result<usize> {
        let mut changed = 0;
        for i in 0..self.blocks.len() {
            if self.block_type(i) != "BSShaderTextureSet" {
                continue;
            }
            let mut paths = read_texture_set(&self.blocks[i])?;
            let mut dirty = false;
            for p in paths.iter_mut() {
                if let Some(new) = f(p) {
                    if new != *p {
                        *p = new;
                        dirty = true;
                        changed += 1;
                    }
                }
            }
            if dirty {
                let mut w = Writer::new();
                w.u32(paths.len() as u32);
                for p in &paths {
                    w.sized_string_u32(p, false);
                }
                self.blocks[i] = w.into_inner();
            }
        }
        Ok(changed)
    }

    /// Decode what the inventory and match tools need. Blocks that fail to decode
    /// add a warning instead of failing the whole file.
    pub fn summary(&self) -> Summary {
        let bs = self.bs_version();
        let mut s = Summary {
            game: self.game(),
            version: ver_string(self.version),
            user_version: self.user_version,
            bs_version: bs,
            blocks: self.blocks.len(),
            ..Summary::default()
        };
        let mut bounds = Bounds::empty();
        for i in 0..self.blocks.len() {
            let ty = self.block_type(i).to_string();
            *s.block_types.entry(ty.clone()).or_insert(0) += 1;
            if ty.starts_with("bhk") {
                s.has_collision = true;
            }
            if matches!(
                ty.as_str(),
                "NiSkinInstance" | "BSDismemberSkinInstance" | "BSSkinInstance"
            ) {
                s.skinned = true;
            }
            let b = &self.blocks[i];
            let res = match ty.as_str() {
                "BSShaderTextureSet" => read_texture_set(b).map(|t| s.textures.extend(t)),
                "NiTriShapeData" | "NiTriStripsData" => {
                    read_geometry_data(b, bs, ty == "NiTriStripsData").map(|g| {
                        s.shapes += 1;
                        s.vertices += g.vertices as u64;
                        s.triangles += g.triangles as u64;
                        bounds.merge(&g.bounds);
                    })
                }
                "BSTriShape" | "BSSubIndexTriShape" | "BSMeshLODTriShape" | "BSDynamicTriShape" => {
                    read_bs_tri_shape(b, bs).map(|g| {
                        s.shapes += 1;
                        s.vertices += g.vertices as u64;
                        s.triangles += g.triangles as u64;
                        bounds.merge(&g.bounds);
                    })
                }
                "BSLightingShaderProperty" | "BSEffectShaderProperty" => read_net_name(b, bs, &ty)
                    .map(|(name, _)| {
                        if let Some(n) = self.string(name) {
                            let lower = n.to_ascii_lowercase();
                            if lower.ends_with(".bgsm") || lower.ends_with(".bgem") {
                                s.materials.push(n.to_string());
                            }
                        }
                        if ty == "BSEffectShaderProperty" && (83..=139).contains(&bs) {
                            if let Ok(t) = read_effect_textures(b, bs) {
                                s.textures.extend(t);
                            }
                        }
                    }),
                "BSShaderNoLightingProperty" => {
                    read_no_lighting_texture(b, bs).map(|t| s.textures.push(t))
                }
                "NiSourceTexture" => read_source_texture(b, bs).map(|idx| {
                    if let Some(t) = idx.and_then(|i| self.string(i)) {
                        s.textures.push(t.to_string());
                    }
                }),
                _ => Ok(()),
            };
            if let Err(e) = res {
                s.warnings.push(format!("block {i} ({ty}): {e}"));
            }
        }
        s.textures.retain(|t| !t.is_empty());
        s.textures.sort();
        s.textures.dedup();
        s.materials.sort();
        s.materials.dedup();
        s.bounds = bounds.finish();
        s
    }
}

/// Dotted version string.
pub fn ver_string(v: u32) -> String {
    format!(
        "{}.{}.{}.{}",
        v >> 24,
        (v >> 16) & 0xFF,
        (v >> 8) & 0xFF,
        v & 0xFF
    )
}

/// What a mesh contains, for inventory and matching.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Summary {
    /// Game the file was written for.
    pub game: Game,
    /// File version, dotted.
    pub version: String,
    /// User version.
    pub user_version: u32,
    /// Bethesda stream version.
    pub bs_version: u32,
    /// Block count.
    pub blocks: usize,
    /// Count per block type.
    pub block_types: BTreeMap<String, usize>,
    /// Geometry blocks decoded.
    pub shapes: u32,
    /// Total vertices over all shapes.
    pub vertices: u64,
    /// Total triangles over all shapes.
    pub triangles: u64,
    /// Axis-aligned bounds `[min x, min y, min z, max x, max y, max z]` in shape
    /// space (node transforms are not applied). From vertex positions for
    /// FO3/FNV data blocks and from bounding spheres for FO4/FO76 shapes.
    pub bounds: Option<[f32; 6]>,
    /// Material files referenced (`.bgsm` / `.bgem`), as stored.
    pub materials: Vec<String>,
    /// Texture paths referenced, as stored.
    pub textures: Vec<String>,
    /// Any `bhk*` block present.
    pub has_collision: bool,
    /// Any skin instance present.
    pub skinned: bool,
    /// Blocks that could not be decoded.
    pub warnings: Vec<String>,
}

impl Default for Game {
    fn default() -> Self {
        Game::Other
    }
}

impl Summary {
    /// Largest extent of the bounds, a rough size for matching like with like.
    pub fn size(&self) -> Option<f32> {
        self.bounds
            .map(|b| (b[3] - b[0]).max(b[4] - b[1]).max(b[5] - b[2]))
    }
}

struct Bounds {
    min: [f32; 3],
    max: [f32; 3],
    any: bool,
}

impl Bounds {
    fn empty() -> Bounds {
        Bounds {
            min: [f32::MAX; 3],
            max: [f32::MIN; 3],
            any: false,
        }
    }
    fn add(&mut self, p: [f32; 3]) {
        if p.iter().any(|v| !v.is_finite()) {
            return;
        }
        for k in 0..3 {
            self.min[k] = self.min[k].min(p[k]);
            self.max[k] = self.max[k].max(p[k]);
        }
        self.any = true;
    }
    fn merge(&mut self, o: &Bounds) {
        if o.any {
            self.add(o.min);
            self.add(o.max);
        }
    }
    fn finish(&self) -> Option<[f32; 6]> {
        self.any.then_some([
            self.min[0],
            self.min[1],
            self.min[2],
            self.max[0],
            self.max[1],
            self.max[2],
        ])
    }
}

struct Geometry {
    vertices: u32,
    triangles: u32,
    bounds: Bounds,
}

/// NiObjectNET: returns (name string index, offset after the object).
fn read_net_name(b: &[u8], bs: u32, ty: &str) -> Result<(u32, usize)> {
    let mut r = Reader::new(b);
    if ty == "BSLightingShaderProperty" && (83..=139).contains(&bs) {
        r.u32()?; // shader type
    }
    let name = r.u32()?;
    let n_extra = r.u32()? as usize;
    r.skip(
        n_extra
            .checked_mul(4)
            .ok_or_else(|| Error::invalid("extra data count overflow"))?,
    )?;
    r.i32()?; // controller
    Ok((name, r.pos()))
}

/// NiAVObject after NiObjectNET; returns the offset after it.
fn skip_av_object(b: &[u8], start: usize, bs: u32) -> Result<usize> {
    let mut r = Reader::new(b);
    r.seek(start)?;
    if bs > 26 {
        r.u32()?;
    } else {
        r.u16()?;
    }
    r.skip(12 + 36 + 4)?; // translation, rotation, scale
    if bs <= 34 {
        let n = r.u32()? as usize;
        r.skip(
            n.checked_mul(4)
                .ok_or_else(|| Error::invalid("property count overflow"))?,
        )?;
    }
    r.i32()?; // collision object
    Ok(r.pos())
}

fn read_bs_tri_shape(b: &[u8], bs: u32) -> Result<Geometry> {
    let (_, at) = read_net_name(b, bs, "BSTriShape")?;
    let at = skip_av_object(b, at, bs)?;
    let mut r = Reader::new(b);
    r.seek(at)?;
    let center = r.vec3()?;
    let radius = r.f32()?;
    if bs >= 155 {
        r.skip(24)?; // bounding box
    }
    r.skip(12)?; // skin, shader property, alpha property
    r.u64()?; // vertex description
    let triangles = if bs >= 130 { r.u32()? } else { r.u16()? as u32 };
    let vertices = r.u16()? as u32;
    let mut bounds = Bounds::empty();
    if radius.is_finite() && radius > 0.0 {
        bounds.add([center[0] - radius, center[1] - radius, center[2] - radius]);
        bounds.add([center[0] + radius, center[1] + radius, center[2] + radius]);
    }
    Ok(Geometry {
        vertices,
        triangles,
        bounds,
    })
}

fn read_geometry_data(b: &[u8], bs: u32, strips: bool) -> Result<Geometry> {
    let mut r = Reader::new(b);
    r.i32()?; // group id
    let n = r.u16()? as usize;
    r.u8()?; // keep flags
    r.u8()?; // compress flags
    let has_vertices = r.bool8()?;
    let mut bounds = Bounds::empty();
    if has_vertices {
        for _ in 0..n {
            bounds.add(r.vec3()?);
        }
    }
    let bs_flags = r.u16()?; // BS data flags (20.2.0.7 Bethesda)
    if bs > 34 {
        r.u32()?; // material CRC
    }
    let has_normals = r.bool8()?;
    if has_normals {
        r.skip(n * 12)?;
        if bs_flags & 4096 != 0 {
            r.skip(n * 24)?; // tangents + bitangents
        }
    }
    r.skip(16)?; // bounding sphere
    if r.bool8()? {
        r.skip(n * 16)?; // vertex colours
    }
    let uv_sets = (bs_flags & 1) as usize;
    r.skip(uv_sets * n * 8)?;
    r.u16()?; // consistency flags
    r.i32()?; // additional data
    let triangles = r.u16()? as u32;
    if strips {
        // NiTriStripsData stores the strip count; the triangle count above is authoritative.
        let _ = r.u16();
    }
    Ok(Geometry {
        vertices: n as u32,
        triangles,
        bounds,
    })
}

fn read_texture_set(b: &[u8]) -> Result<Vec<String>> {
    let mut r = Reader::new(b);
    let n = r.u32()? as usize;
    if n > 64 {
        return Err(Error::invalid(format!("texture set with {n} slots")));
    }
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(r.sized_string_u32(MAX_STR)?);
    }
    Ok(v)
}

/// BSEffectShaderProperty textures for Skyrim/FO4 streams (83-139).
fn read_effect_textures(b: &[u8], bs: u32) -> Result<Vec<String>> {
    let (_, at) = read_net_name(b, bs, "BSEffectShaderProperty")?;
    let mut r = Reader::new(b);
    r.seek(at)?;
    r.skip(8)?; // shader flags 1 and 2
    r.skip(16)?; // uv offset, uv scale
    let mut out = vec![r.sized_string_u32(MAX_STR)?]; // source texture
    r.skip(4)?; // clamp mode, lighting influence, env map min LOD, unused (bytes)
    r.skip(16 + 16 + 4 + 4)?; // falloff x4, base colour, base colour scale, soft falloff depth
    out.push(r.sized_string_u32(MAX_STR)?); // greyscale
    if bs >= 130 {
        for _ in 0..3 {
            out.push(r.sized_string_u32(MAX_STR)?); // env map, normal, env mask
        }
    }
    Ok(out)
}

/// FO3/FNV BSShaderNoLightingProperty file name.
fn read_no_lighting_texture(b: &[u8], bs: u32) -> Result<String> {
    let (_, at) = read_net_name(b, bs, "BSShaderNoLightingProperty")?;
    let mut r = Reader::new(b);
    r.seek(at)?;
    r.u16()?; // NiShadeProperty flags
    r.skip(16)?; // shader type, flags, flags 2, env map scale
    r.u32()?; // texture clamp mode
    r.sized_string_u32(MAX_STR)
}

/// NiSourceTexture external file name string index.
fn read_source_texture(b: &[u8], bs: u32) -> Result<Option<u32>> {
    let (_, at) = read_net_name(b, bs, "NiSourceTexture")?;
    let mut r = Reader::new(b);
    r.seek(at)?;
    let external = r.u8()?;
    let idx = r.u32()?;
    Ok((external == 1).then_some(idx))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Minimal Fallout 4 mesh assembled from nif.xml: an NiNode root with one
    /// BSTriShape, its BSLightingShaderProperty (material path in the string
    /// table) and a BSShaderTextureSet.
    pub(crate) fn fo4_mesh() -> Vec<u8> {
        let strings = ["Scene Root", "Can01:0", "Materials\\Clutter\\Can01.BGSM"];
        let types = [
            "NiNode",
            "BSTriShape",
            "BSLightingShaderProperty",
            "BSShaderTextureSet",
        ];
        let mut blocks: Vec<Vec<u8>> = Vec::new();
        // NiNode: NET(name, 0 extra, ctrl -1) AV(flags, T, R, S, coll -1) children(1: [1]) (no effects in FO4)
        let mut b = Writer::new();
        b.u32(0).u32(0).i32(-1);
        b.u32(14).f32(0.0).f32(0.0).f32(0.0);
        for v in [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0f32] {
            b.f32(v);
        }
        b.f32(1.0).i32(-1);
        b.u32(1).i32(1);
        blocks.push(b.into_inner());
        // BSTriShape: NET, AV, bound(center 0,0,10 r 5), skin -1, shader 2, alpha -1, desc, tris u32, verts u16, data size 0
        let mut b = Writer::new();
        b.u32(1).u32(0).i32(-1);
        b.u32(14).f32(0.0).f32(0.0).f32(0.0);
        for v in [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0f32] {
            b.f32(v);
        }
        b.f32(1.0).i32(-1);
        b.f32(0.0).f32(0.0).f32(10.0).f32(5.0);
        b.i32(-1).i32(2).i32(-1);
        b.u64(0);
        b.u32(12).u16(8).u32(0);
        blocks.push(b.into_inner());
        // BSLightingShaderProperty (FO4): shader type, NET(name=2), then a stub
        // tail; only the prefix is decoded.
        let mut b = Writer::new();
        b.u32(0).u32(2).u32(0).i32(-1);
        b.u32(0x8040_0201).u32(1).bytes(&[0u8; 16]).i32(3);
        blocks.push(b.into_inner());
        // BSShaderTextureSet: 2 used slots of 10
        let mut b = Writer::new();
        b.u32(10);
        b.sized_string_u32("textures\\clutter\\can01_d.dds", false);
        b.sized_string_u32("textures\\clutter\\can01_n.dds", false);
        for _ in 0..8 {
            b.u32(0);
        }
        blocks.push(b.into_inner());

        let mut w = Writer::new();
        w.bytes(b"Gamebryo File Format, Version 20.2.0.7\n");
        w.u32(ver(20, 2, 0, 7))
            .u8(1)
            .u32(12)
            .u32(blocks.len() as u32);
        w.u32(130);
        w.u8(4).bytes(b"nnv\0"); // author
        w.u8(1).bytes(b"\0"); // process script
        w.u8(1).bytes(b"\0"); // export script
        w.u8(1).bytes(b"\0"); // max filepath
        w.u16(types.len() as u16);
        for t in types {
            w.sized_string_u32(t, false);
        }
        for i in 0..blocks.len() as u16 {
            w.u16(i);
        }
        for b in &blocks {
            w.u32(b.len() as u32);
        }
        w.u32(strings.len() as u32).u32(28);
        for s in strings {
            w.sized_string_u32(s, false);
        }
        w.u32(0);
        for b in &blocks {
            w.bytes(b);
        }
        w.u32(1).i32(0); // footer: one root, block 0
        w.into_inner()
    }

    /// Minimal FNV mesh: NiTriShape + NiTriShapeData (3 vertices, 1 triangle) + texture set.
    pub(crate) fn fnv_mesh() -> Vec<u8> {
        let types = [
            "NiTriShape",
            "NiTriShapeData",
            "BSShaderTextureSet",
            "bhkCollisionObject",
        ];
        let mut blocks: Vec<Vec<u8>> = Vec::new();
        // NiTriShape body is not decoded; any bytes will do.
        blocks.push(vec![0u8; 8]);
        let mut b = Writer::new();
        b.i32(0).u16(3).u8(0).u8(0).bool8(true);
        for p in [[-1.0f32, 0.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 3.0]] {
            b.vec3(p);
        }
        b.u16(1); // BS data flags: one UV set, no tangents
        b.bool8(true);
        for _ in 0..3 {
            b.vec3([0.0, 0.0, 1.0]);
        }
        b.vec3([0.0, 1.0, 1.5]).f32(2.0); // bounding sphere
        b.bool8(false); // vertex colours
        for _ in 0..3 {
            b.f32(0.0).f32(0.0);
        }
        b.u16(0).i32(-1); // consistency, additional data
        b.u16(1).u32(3).bool8(true).u16(0).u16(1).u16(2).u16(0); // triangles, match groups
        blocks.push(b.into_inner());
        let mut b = Writer::new();
        b.u32(6);
        b.sized_string_u32("textures\\clutter\\can01.dds", false);
        b.sized_string_u32("textures\\clutter\\can01_n.dds", false);
        for _ in 0..4 {
            b.u32(0);
        }
        blocks.push(b.into_inner());
        blocks.push(vec![0u8; 12]);

        let mut w = Writer::new();
        w.bytes(b"Gamebryo File Format, Version 20.2.0.7\n");
        w.u32(ver(20, 2, 0, 7))
            .u8(1)
            .u32(11)
            .u32(blocks.len() as u32);
        w.u32(34);
        w.u8(1).bytes(b"\0");
        w.u8(1).bytes(b"\0");
        w.u8(1).bytes(b"\0");
        w.u16(types.len() as u16);
        for t in types {
            w.sized_string_u32(t, false);
        }
        for i in 0..blocks.len() as u16 {
            w.u16(i);
        }
        for b in &blocks {
            w.u32(b.len() as u32);
        }
        w.u32(0).u32(0); // no strings
        w.u32(0);
        for b in &blocks {
            w.bytes(b);
        }
        w.u32(1).i32(0);
        w.into_inner()
    }

    #[test]
    fn fo4_mesh_parses_summarizes_and_round_trips() {
        let bytes = fo4_mesh();
        let nif = Nif::parse(&bytes).unwrap();
        assert_eq!(nif.game(), Game::Fo4);
        assert_eq!(nif.to_bytes(), bytes);
        let s = nif.summary();
        assert!(s.warnings.is_empty(), "{:?}", s.warnings);
        assert_eq!((s.shapes, s.vertices, s.triangles), (1, 8, 12));
        assert_eq!(s.materials, vec!["Materials\\Clutter\\Can01.BGSM"]);
        assert_eq!(s.textures.len(), 2);
        assert_eq!(s.bounds, Some([-5.0, -5.0, 5.0, 5.0, 5.0, 15.0]));
        assert_eq!(s.size(), Some(10.0));
    }

    #[test]
    fn fnv_mesh_reads_vertices_and_bounds() {
        let bytes = fnv_mesh();
        let nif = Nif::parse(&bytes).unwrap();
        assert_eq!(nif.game(), Game::Fo3Fnv);
        assert_eq!(nif.to_bytes(), bytes);
        let s = nif.summary();
        assert!(s.warnings.is_empty(), "{:?}", s.warnings);
        assert_eq!((s.vertices, s.triangles), (3, 1));
        assert_eq!(s.bounds, Some([-1.0, 0.0, 0.0, 1.0, 2.0, 3.0]));
        assert!(s.has_collision);
        assert!(
            s.textures
                .contains(&"textures\\clutter\\can01.dds".to_string())
        );
    }

    #[test]
    fn rewriting_strings_and_texture_sets_keeps_file_valid() {
        let mut nif = Nif::parse(&fo4_mesh()).unwrap();
        let n = nif.rewrite_strings(|s| {
            s.to_ascii_lowercase()
                .ends_with(".bgsm")
                .then(|| "Materials\\NNV\\Can01_new.bgsm".to_string())
        });
        assert_eq!(n, 1);
        let m = nif
            .rewrite_texture_sets(|t| {
                t.contains("_d.dds")
                    .then(|| "textures\\nnv\\can01_upscaled_d.dds".into())
            })
            .unwrap();
        assert_eq!(m, 1);
        let again = Nif::parse(&nif.to_bytes()).unwrap();
        let s = again.summary();
        assert_eq!(s.materials, vec!["Materials\\NNV\\Can01_new.bgsm"]);
        assert!(
            s.textures
                .contains(&"textures\\nnv\\can01_upscaled_d.dds".to_string())
        );
    }

    #[test]
    fn truncated_block_is_an_error_not_a_panic() {
        let bytes = fo4_mesh();
        for cut in [10, 60, 200, bytes.len() - 9] {
            assert!(Nif::parse(&bytes[..cut]).is_err(), "cut at {cut}");
        }
        assert!(matches!(Nif::parse(b"BSA\0"), Err(Error::BadMagic { .. })));
    }

    #[test]
    fn real_samples_round_trip_if_present() {
        let Ok(dir) = std::env::var("NNV_REAL_SAMPLES") else {
            return;
        };
        let mut seen = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let p = entry.unwrap().path();
            if p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("nif"))
                != Some(true)
            {
                continue;
            }
            let bytes = std::fs::read(&p).unwrap();
            let nif = Nif::parse(&bytes).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            assert_eq!(nif.to_bytes(), bytes, "{} did not round-trip", p.display());
            let s = nif.summary();
            eprintln!(
                "{}: {:?} bs{} shapes={} verts={} tris={} mats={} tex={} bounds={:?} first_tex={:?} warn={:?}",
                p.file_name().unwrap().to_string_lossy(),
                s.game,
                s.bs_version,
                s.shapes,
                s.vertices,
                s.triangles,
                s.materials.len(),
                s.textures.len(),
                s.bounds,
                s.textures.first(),
                s.warnings
            );
            assert!(s.warnings.is_empty(), "{}: {:?}", p.display(), s.warnings);
            assert!(s.vertices > 0, "{}", p.display());
            seen += 1;
        }
        eprintln!("checked {seen} real mesh file(s)");
    }
}
