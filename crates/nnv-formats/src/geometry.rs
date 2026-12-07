//! Vertex and triangle data of Fallout 4 `BSTriShape` blocks (stream 130),
//! decoded and written back byte for byte.
//!
//! Layout from niftools `nif.xml`: `BSTriShape`, `BSVertexDesc` and
//! `BSVertexData`. The vertex description is a `u64`: the low nibble is the
//! vertex size in 4-byte units, bits 44.. are the attribute flags in [`attr`].
//! Normals, tangents and the bitangent's Y and Z are bytes mapping 0..255 to
//! -1..1; positions are half floats unless `FULL_PRECISION` is set.

use crate::nif::{Nif, read_net_name, skip_av_object};
use crate::reader::{Reader, Writer};
use crate::{Error, Result};

/// Vertex attribute flags (`BSVertexDesc` bits 44..56).
pub mod attr {
    /// Position.
    pub const VERTEX: u16 = 0x1;
    /// First UV set.
    pub const UV: u16 = 0x2;
    /// Second UV set (not used by Fallout 4; not supported).
    pub const UV2: u16 = 0x4;
    /// Normal and bitangent Y.
    pub const NORMAL: u16 = 0x8;
    /// Tangent and bitangent X/Z.
    pub const TANGENT: u16 = 0x10;
    /// Vertex colours.
    pub const COLORS: u16 = 0x20;
    /// Bone weights and indices.
    pub const SKINNED: u16 = 0x40;
    /// Landscape data (not supported).
    pub const LAND: u16 = 0x80;
    /// Eye data.
    pub const EYE: u16 = 0x100;
    /// Instance data (not supported).
    pub const INSTANCE: u16 = 0x200;
    /// 32-bit positions instead of half floats.
    pub const FULL_PRECISION: u16 = 0x400;
}

/// Shape block types that carry `BSTriShape` geometry.
pub const TRI_SHAPE_TYPES: [&str; 3] = ["BSTriShape", "BSMeshLODTriShape", "BSSubIndexTriShape"];

/// One vertex. Fields an attribute set leaves out stay at their default.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vertex {
    /// Position.
    pub position: [f32; 3],
    /// The word after the position, raw: bitangent X (f32 or half bits) with
    /// tangents, otherwise unused.
    pub w_raw: u32,
    /// First UV set.
    pub uv: [f32; 2],
    /// Normal.
    pub normal: [f32; 3],
    /// Bitangent Y.
    pub bitangent_y: f32,
    /// Tangent.
    pub tangent: [f32; 3],
    /// Bitangent Z.
    pub bitangent_z: f32,
    /// RGBA colour.
    pub color: [u8; 4],
    /// Bone weights (half floats).
    pub bone_weights: [f32; 4],
    /// Bone indices.
    pub bone_indices: [u8; 4],
    /// Eye data.
    pub eye: f32,
}

/// Decoded geometry of one shape block.
#[derive(Debug, Clone)]
pub struct TriShape {
    /// Block index.
    pub block: usize,
    /// Bounding sphere centre.
    pub center: [f32; 3],
    /// Bounding sphere radius.
    pub radius: f32,
    /// Vertex description.
    pub desc: u64,
    /// Vertices.
    pub vertices: Vec<Vertex>,
    /// Triangles.
    pub triangles: Vec<[u16; 3]>,
    /// Block bytes before the bounding sphere.
    head: Vec<u8>,
    /// Skin, shader and alpha references.
    refs: [u8; 12],
    /// Block bytes after the triangles (LOD sizes, segments), unchanged.
    tail: Vec<u8>,
    /// Triangle and vertex counts of a shape that stores no vertex data
    /// (data size 0), written back as they were.
    empty_counts: Option<(u32, u16)>,
}

impl TriShape {
    /// Attribute flags.
    pub fn attributes(&self) -> u16 {
        attributes(self.desc)
    }

    /// True when the shape has bone weights.
    pub fn is_skinned(&self) -> bool {
        self.attributes() & attr::SKINNED != 0
    }

    /// Bitangent X of a vertex (0 without tangents).
    pub fn bitangent_x(&self, v: &Vertex) -> f32 {
        let a = self.attributes();
        if a & attr::TANGENT == 0 {
            0.0
        } else if a & attr::FULL_PRECISION != 0 {
            f32::from_bits(v.w_raw)
        } else {
            f16_to_f32(v.w_raw as u16)
        }
    }

    /// The raw word storing bitangent X.
    pub fn bitangent_x_raw(&self, x: f32) -> u32 {
        if self.attributes() & attr::FULL_PRECISION != 0 {
            x.to_bits()
        } else {
            f32_to_f16(x) as u32
        }
    }

    /// Block bytes after the triangles: LOD sizes for `BSMeshLODTriShape`,
    /// segment data for `BSSubIndexTriShape`, empty for `BSTriShape`.
    pub fn tail(&self) -> &[u8] {
        &self.tail
    }

    /// Replace the bytes after the triangles (see [`scale_segments`]).
    pub fn set_tail(&mut self, tail: Vec<u8>) {
        self.tail = tail;
    }

    /// The block's bytes with the current geometry.
    pub fn to_block(&self) -> Result<Vec<u8>> {
        let n_vert = u16::try_from(self.vertices.len())
            .map_err(|_| Error::invalid("more than 65535 vertices"))?;
        let n_tri = u32::try_from(self.triangles.len())
            .map_err(|_| Error::invalid("too many triangles"))?;
        let a = self.attributes();
        let stride = vertex_size(a)?;
        let mut w = Writer::new();
        w.bytes(&self.head);
        w.vec3(self.center).f32(self.radius);
        w.bytes(&self.refs);
        let empty = self.vertices.is_empty() && self.triangles.is_empty();
        let (n_tri, n_vert) = match self.empty_counts {
            Some(c) if empty => c,
            _ => (n_tri, n_vert),
        };
        w.u64(self.desc).u32(n_tri).u16(n_vert);
        let data_size = if empty {
            0
        } else {
            stride * self.vertices.len() + 6 * self.triangles.len()
        };
        w.u32(u32::try_from(data_size).map_err(|_| Error::invalid("data size overflow"))?);
        if data_size > 0 {
            for v in &self.vertices {
                write_vertex(&mut w, v, a);
            }
            for t in &self.triangles {
                w.u16(t[0]).u16(t[1]).u16(t[2]);
            }
        }
        w.bytes(&self.tail);
        Ok(w.into_inner())
    }
}

/// Segment data of a `BSSubIndexTriShape` (stream 130, data size > 0) with
/// every triangle range multiplied by `factor`, for a shape whose triangles
/// were each replaced by `factor` consecutive ones. Layout from nif.xml:
/// u32 primitive count, u32 segment count, u32 total segments, the segments
/// (start index, primitive count, parent, sub-segment count, then 16-byte
/// sub-segments with start index and primitive count first), and, when
/// there are fewer segments than the total, shared data that holds no
/// triangle ranges (its "segment starts" are segment numbers on the real
/// FO4 meshes checked) and is kept as is. The whole tail must parse, and
/// the ranges must add up to `triangles`, or nothing is changed.
pub fn scale_segments(tail: &[u8], triangles: usize, factor: u32) -> Result<Vec<u8>> {
    let mut r = Reader::new(tail);
    let mut w = Writer::new();
    let scale = |v: u32| {
        v.checked_mul(factor)
            .ok_or_else(|| Error::invalid("segment range overflow"))
    };
    let prims = r.u32()?;
    if prims as usize != triangles {
        return Err(Error::invalid(format!(
            "segment data counts {prims} triangles, the shape has {triangles}"
        )));
    }
    let n = r.u32()?;
    let total = r.u32()?;
    w.u32(scale(prims)?).u32(n).u32(total);
    let mut sum = 0u64;
    for _ in 0..n {
        let (start, count, parent, subs) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
        sum += count as u64;
        w.u32(scale(start)?)
            .u32(scale(count)?)
            .u32(parent)
            .u32(subs);
        let mut sub_sum = 0u64;
        for _ in 0..subs {
            let (s0, c0, p0, u0) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
            sub_sum += c0 as u64;
            w.u32(scale(s0)?).u32(scale(c0)?).u32(p0).u32(u0);
        }
        if subs > 0 && sub_sum != count as u64 {
            return Err(Error::invalid(
                "sub-segments do not add up to their segment",
            ));
        }
    }
    if sum != prims as u64 {
        return Err(Error::invalid(format!(
            "segments hold {sum} triangles, not {prims}"
        )));
    }
    if n < total {
        // Shared data: checked for shape, copied unchanged.
        let at = r.pos();
        let sn = r.u32()?;
        let st = r.u32()?;
        r.skip(4 * sn as usize)?;
        for _ in 0..st {
            r.skip(8)?; // user index, bone id
            let cuts = r.u32()? as usize;
            r.skip(4 * cuts)?;
        }
        let len = r.u16()? as usize;
        r.skip(len)?;
        w.bytes(&tail[at..r.pos()]);
    }
    if r.remaining() != 0 {
        return Err(Error::invalid(format!(
            "{} unexpected bytes after the segment data",
            r.remaining()
        )));
    }
    Ok(w.into_inner())
}

/// The vertex description for attribute set `a`: the vertex size in the low
/// nibble, then the offset of each attribute group in 4-byte units (nibble 2
/// UV, 4 normal, 5 tangent, 6 colour, 7 skinning, 9 eye; nif.xml
/// `BSVertexDesc`), laid out in the order the vertex data uses, and the
/// attributes from bit 44. Matches the descriptions of the 6 real FO4 shapes
/// checked; the eye-data offset has no real sample.
pub fn layout_desc(a: u16) -> Result<u64> {
    let size = vertex_size(a)?;
    let mut d = ((a as u64) << 44) | (size / 4) as u64;
    let mut at: u64 = if a & attr::VERTEX == 0 {
        0
    } else if a & attr::FULL_PRECISION != 0 {
        16
    } else {
        8
    };
    let mut put = |d: &mut u64, nibble: u32, len: u64| {
        *d |= (at / 4) << (4 * nibble);
        at += len;
    };
    if a & attr::UV != 0 {
        put(&mut d, 2, 4);
    }
    if a & attr::NORMAL != 0 {
        put(&mut d, 4, 4);
        if a & attr::TANGENT != 0 {
            put(&mut d, 5, 4);
        }
    }
    if a & attr::COLORS != 0 {
        put(&mut d, 6, 4);
    }
    if a & attr::SKINNED != 0 {
        put(&mut d, 7, 12);
    }
    if a & attr::EYE != 0 {
        put(&mut d, 9, 4);
    }
    Ok(d)
}

/// Attribute flags of a vertex description.
pub fn attributes(desc: u64) -> u16 {
    ((desc >> 44) & 0xFFF) as u16
}

/// Bytes per vertex for an attribute set, per `BSVertexData`.
pub fn vertex_size(a: u16) -> Result<usize> {
    for (bit, name) in [
        (attr::UV2, "second UV set"),
        (attr::LAND, "landscape data"),
        (attr::INSTANCE, "instance data"),
    ] {
        if a & bit != 0 {
            return Err(Error::unsupported(format!("vertex {name}")));
        }
    }
    let mut n = 0;
    if a & attr::VERTEX != 0 {
        n += if a & attr::FULL_PRECISION != 0 { 16 } else { 8 };
    }
    if a & attr::UV != 0 {
        n += 4;
    }
    if a & attr::NORMAL != 0 {
        n += 4;
        if a & attr::TANGENT != 0 {
            n += 4;
        }
    }
    if a & attr::COLORS != 0 {
        n += 4;
    }
    if a & attr::SKINNED != 0 {
        n += 12;
    }
    if a & attr::EYE != 0 {
        n += 4;
    }
    Ok(n)
}

/// Decode the geometry of a `BSTriShape`-family block of a stream-130 mesh.
pub fn parse(nif: &Nif, block: usize) -> Result<TriShape> {
    let bs = nif.bs_version();
    if bs != 130 {
        return Err(Error::unsupported(format!(
            "geometry of stream {bs} (only Fallout 4, 130)"
        )));
    }
    let ty = nif.block_type(block);
    if !TRI_SHAPE_TYPES.contains(&ty) {
        return Err(Error::invalid(format!(
            "block {block} is {ty}, not a tri shape"
        )));
    }
    let b = nif
        .blocks
        .get(block)
        .ok_or_else(|| Error::invalid("block index out of range"))?;
    let (_, at) = read_net_name(b, bs, ty)?;
    let bound_at = skip_av_object(b, at, bs)?;
    let mut r = Reader::new(b);
    r.seek(bound_at)?;
    let center = r.vec3()?;
    let radius = r.f32()?;
    let refs: [u8; 12] = r.bytes(12)?.try_into().expect("12 bytes");
    let desc = r.u64()?;
    let n_tri = r.u32()? as usize;
    let n_vert = r.u16()? as usize;
    let data_size = r.u32()? as usize;
    let a = attributes(desc);
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    if data_size > 0 {
        let stride = vertex_size(a)?;
        if stride != ((desc & 0xF) as usize) * 4 {
            return Err(Error::invalid(format!(
                "vertex size {} in description, {stride} from attributes {a:#x}",
                (desc & 0xF) * 4
            )));
        }
        if data_size != stride * n_vert + 6 * n_tri {
            return Err(Error::invalid(format!(
                "data size {data_size} does not match {n_vert} vertices of {stride} bytes and {n_tri} triangles"
            )));
        }
        if a & attr::VERTEX == 0 {
            return Err(Error::unsupported("vertices without positions"));
        }
        vertices.reserve(n_vert);
        for _ in 0..n_vert {
            vertices.push(read_vertex(&mut r, a)?);
        }
        triangles.reserve(n_tri);
        for _ in 0..n_tri {
            let t = [r.u16()?, r.u16()?, r.u16()?];
            if t.iter().any(|&i| i as usize >= n_vert) {
                return Err(Error::invalid("triangle index out of range"));
            }
            triangles.push(t);
        }
    }
    Ok(TriShape {
        block,
        center,
        radius,
        desc,
        vertices,
        triangles,
        head: b[..bound_at].to_vec(),
        refs,
        tail: r.rest().to_vec(),
        empty_counts: (data_size == 0).then_some((n_tri as u32, n_vert as u16)),
    })
}

/// Every `BSTriShape`-family block of the mesh, decoded where possible.
pub fn shapes(nif: &Nif) -> Vec<(usize, Result<TriShape>)> {
    (0..nif.blocks.len())
        .filter(|&i| TRI_SHAPE_TYPES.contains(&nif.block_type(i)))
        .map(|i| (i, parse(nif, i)))
        .collect()
}

/// Write a shape's geometry back into its block.
pub fn store(nif: &mut Nif, shape: &TriShape) -> Result<()> {
    let bytes = shape.to_block()?;
    let slot = nif
        .blocks
        .get_mut(shape.block)
        .ok_or_else(|| Error::invalid("block index out of range"))?;
    *slot = bytes;
    Ok(())
}

fn read_vertex(r: &mut Reader, a: u16) -> Result<Vertex> {
    let mut v = Vertex::default();
    if a & attr::FULL_PRECISION != 0 {
        v.position = r.vec3()?;
        v.w_raw = r.u32()?;
    } else {
        v.position = [half(r)?, half(r)?, half(r)?];
        v.w_raw = r.u16()? as u32;
    }
    if a & attr::UV != 0 {
        v.uv = [half(r)?, half(r)?];
    }
    if a & attr::NORMAL != 0 {
        v.normal = [unorm(r.u8()?), unorm(r.u8()?), unorm(r.u8()?)];
        v.bitangent_y = unorm(r.u8()?);
        if a & attr::TANGENT != 0 {
            v.tangent = [unorm(r.u8()?), unorm(r.u8()?), unorm(r.u8()?)];
            v.bitangent_z = unorm(r.u8()?);
        }
    }
    if a & attr::COLORS != 0 {
        v.color = [r.u8()?, r.u8()?, r.u8()?, r.u8()?];
    }
    if a & attr::SKINNED != 0 {
        v.bone_weights = [half(r)?, half(r)?, half(r)?, half(r)?];
        v.bone_indices = [r.u8()?, r.u8()?, r.u8()?, r.u8()?];
    }
    if a & attr::EYE != 0 {
        v.eye = r.f32()?;
    }
    Ok(v)
}

fn write_vertex(w: &mut Writer, v: &Vertex, a: u16) {
    if a & attr::FULL_PRECISION != 0 {
        w.vec3(v.position).u32(v.w_raw);
    } else {
        for c in v.position {
            w.u16(f32_to_f16(c));
        }
        w.u16(v.w_raw as u16);
    }
    if a & attr::UV != 0 {
        w.u16(f32_to_f16(v.uv[0])).u16(f32_to_f16(v.uv[1]));
    }
    if a & attr::NORMAL != 0 {
        for c in v.normal {
            w.u8(to_unorm(c));
        }
        w.u8(to_unorm(v.bitangent_y));
        if a & attr::TANGENT != 0 {
            for c in v.tangent {
                w.u8(to_unorm(c));
            }
            w.u8(to_unorm(v.bitangent_z));
        }
    }
    if a & attr::COLORS != 0 {
        w.bytes(&v.color);
    }
    if a & attr::SKINNED != 0 {
        for c in v.bone_weights {
            w.u16(f32_to_f16(c));
        }
        w.bytes(&v.bone_indices);
    }
    if a & attr::EYE != 0 {
        w.f32(v.eye);
    }
}

fn half(r: &mut Reader) -> Result<f32> {
    Ok(f16_to_f32(r.u16()?))
}

/// Byte 0..255 to -1..1.
pub fn unorm(b: u8) -> f32 {
    b as f32 / 255.0 * 2.0 - 1.0
}

/// -1..1 to the nearest byte.
pub fn to_unorm(v: f32) -> u8 {
    ((v + 1.0) * 0.5 * 255.0).round().clamp(0.0, 255.0) as u8
}

/// IEEE half to single precision (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            // Subnormal: shift the mantissa up until its leading 1 is implicit.
            let mut e = 113u32;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3FF) << 13)
        }
        0x1F => sign | 0x7F80_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// Single to half precision, rounding to nearest even.
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xFF) as i32;
    let man = x & 0x7F_FFFF;
    if exp == 0xFF {
        if man == 0 {
            return sign | 0x7C00;
        }
        let m = (man >> 13) as u16;
        return sign | 0x7C00 | if m == 0 { 1 } else { m };
    }
    let e = exp - 112;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let mut r = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && r & 1 == 1) {
        r += 1;
    }
    sign | r as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_round_trip_and_round_to_nearest() {
        for h in 0..=u16::MAX {
            let back = f32_to_f16(f16_to_f32(h));
            assert_eq!(back, h, "{h:#06x}");
        }
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3C00); // tie to even
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
        assert_eq!(f32_to_f16(1e6), 0x7C00);
        assert_eq!(f32_to_f16(1e-9), 0);
    }

    #[test]
    fn normal_bytes_round_trip() {
        for b in 0..=255u8 {
            assert_eq!(to_unorm(unorm(b)), b);
        }
        assert_eq!(to_unorm(2.0), 255);
        assert_eq!(to_unorm(-2.0), 0);
    }

    #[test]
    fn vertex_sizes_follow_the_attributes() {
        use attr::*;
        assert_eq!(vertex_size(VERTEX | UV | NORMAL | TANGENT).unwrap(), 20);
        assert_eq!(
            vertex_size(VERTEX | UV | NORMAL | TANGENT | FULL_PRECISION).unwrap(),
            28
        );
        assert_eq!(
            vertex_size(VERTEX | UV | NORMAL | TANGENT | COLORS | SKINNED).unwrap(),
            36
        );
        assert!(vertex_size(VERTEX | LAND).is_err());
    }

    #[test]
    fn layout_matches_the_written_offsets() {
        use attr::*;
        // Half positions (8 bytes), UV at 8, normal at 12, tangent at 16.
        assert_eq!(
            layout_desc(VERTEX | UV | NORMAL | TANGENT).unwrap(),
            0x0001_b000_0043_0205
        );
        // Without tangents, colours move up to 16.
        assert_eq!(
            layout_desc(VERTEX | UV | NORMAL | COLORS).unwrap(),
            0x0002_b000_0403_0205
        );
    }

    /// A one-quad BSTriShape with the given attributes.
    pub(crate) fn quad_mesh(a: u16) -> Vec<u8> {
        let stride = vertex_size(a).unwrap();
        let desc = ((a as u64) << 44) | (stride / 4) as u64;
        let corners = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let mut shape = TriShape {
            block: 1,
            center: [0.5, 0.5, 0.0],
            radius: 0.75,
            desc,
            vertices: corners
                .iter()
                .enumerate()
                .map(|(i, &p)| Vertex {
                    position: p,
                    uv: [p[0], 1.0 - p[1]],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0],
                    bitangent_y: 1.0,
                    color: [255, 128, i as u8 * 50, 255],
                    ..Vertex::default()
                })
                .collect(),
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            head: Vec::new(),
            refs: [0xFF; 12],
            tail: Vec::new(),
            empty_counts: None,
        };
        let mut head = Writer::new();
        head.u32(1).u32(0).i32(-1); // name, extra data, controller
        head.u32(14).vec3([0.0; 3]); // flags, translation
        for k in 0..9 {
            head.f32(if k % 4 == 0 { 1.0 } else { 0.0 });
        }
        head.f32(1.0).i32(-1); // scale, collision
        shape.head = head.into_inner();
        let w0 = shape.bitangent_x_raw(0.0);
        for v in &mut shape.vertices {
            v.w_raw = w0;
        }
        let block = shape.to_block().unwrap();
        crate::fixtures::fo4_nif(
            &["Root", "Quad"],
            &[("NiNode", node_with_child()), ("BSTriShape", block)],
        )
    }

    fn node_with_child() -> Vec<u8> {
        let mut w = Writer::new();
        w.u32(0).u32(0).i32(-1).u32(14).vec3([0.0; 3]);
        for k in 0..9 {
            w.f32(if k % 4 == 0 { 1.0 } else { 0.0 });
        }
        w.f32(1.0).i32(-1);
        w.u32(1).i32(1); // children (FO4 nodes have no effects list)
        w.into_inner()
    }

    #[test]
    fn synthetic_shapes_round_trip_in_both_precisions() {
        use attr::*;
        for a in [
            VERTEX | UV | NORMAL | TANGENT,
            VERTEX | UV | NORMAL | TANGENT | COLORS | FULL_PRECISION,
            VERTEX | UV | NORMAL,
        ] {
            let bytes = quad_mesh(a);
            let nif = Nif::parse(&bytes).unwrap();
            let s = parse(&nif, 1).unwrap();
            assert_eq!(s.vertices.len(), 4);
            assert_eq!(s.triangles, vec![[0, 1, 2], [0, 2, 3]]);
            assert_eq!(s.vertices[2].position, [1.0, 1.0, 0.0]);
            assert_eq!(s.vertices[2].normal[2], 1.0);
            assert_eq!(s.to_block().unwrap(), nif.blocks[1], "attributes {a:#x}");
        }
    }

    #[test]
    fn shapes_without_vertex_data_keep_their_counts() {
        // The fixture's shape declares 12 triangles and 8 vertices but
        // stores none (data size 0).
        let nif = Nif::parse(&crate::fixtures::fo4_mesh()).unwrap();
        let s = parse(&nif, 1).unwrap();
        assert!(s.vertices.is_empty() && s.triangles.is_empty());
        assert_eq!(s.to_block().unwrap(), nif.blocks[1]);
    }

    #[test]
    fn segment_ranges_scale_and_bad_data_is_refused() {
        let mut w = Writer::new();
        w.u32(10).u32(2).u32(3);
        w.u32(0).u32(4).u32(u32::MAX).u32(0); // segment 0: 4 triangles
        w.u32(12).u32(6).u32(u32::MAX).u32(1); // segment 1: 6 triangles
        w.u32(12).u32(6).u32(1).u32(0); // its sub-segment
        w.u32(2).u32(3).u32(0).u32(1); // shared: 2 of 3, starts 0, 1
        w.u32(0).u32(u32::MAX).u32(0);
        w.u32(1).u32(u32::MAX).u32(1).f32(0.5); // one cut offset
        w.u32(32).u32(0x1234).u32(0);
        w.u16(5).bytes(b"a.ssf");
        let tail = w.into_inner();
        assert_eq!(scale_segments(&tail, 10, 1).unwrap(), tail);
        let s4 = scale_segments(&tail, 10, 4).unwrap();
        let words: Vec<u32> = s4[..60]
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(&words[..3], &[40, 2, 3]);
        assert_eq!(&words[3..7], &[0, 16, u32::MAX, 0]);
        assert_eq!(&words[7..11], &[48, 24, u32::MAX, 1]);
        assert_eq!(&words[11..15], &[48, 24, 1, 0]);
        assert_eq!(&s4[60..], &tail[60..], "shared data unchanged");
        assert!(scale_segments(&tail, 11, 4).is_err());
        assert!(scale_segments(&tail[..tail.len() - 1], 10, 4).is_err());
    }

    #[test]
    fn real_fo4_shapes_round_trip_if_present() {
        let Some(dir) = std::env::var_os("NNV_REAL_SAMPLES") else {
            return;
        };
        let mut checked = 0;
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if !p.extension().is_some_and(|x| x.eq_ignore_ascii_case("nif")) {
                continue;
            }
            let nif = Nif::parse(&std::fs::read(&p).unwrap()).unwrap();
            if nif.bs_version() != 130 {
                continue;
            }
            for (i, s) in shapes(&nif) {
                let s = s.unwrap_or_else(|e| panic!("{} block {i}: {e}", p.display()));
                assert_eq!(
                    s.to_block().unwrap(),
                    nif.blocks[i],
                    "{} block {i}",
                    p.display()
                );
                assert_eq!(
                    layout_desc(s.attributes()).unwrap(),
                    s.desc,
                    "{} block {i}: vertex description layout",
                    p.display()
                );
                if nif.block_type(i) == "BSSubIndexTriShape" && !s.triangles.is_empty() {
                    let t = scale_segments(s.tail(), s.triangles.len(), 1)
                        .unwrap_or_else(|e| panic!("{} block {i}: {e}", p.display()));
                    assert_eq!(t, s.tail());
                }
                for v in &s.vertices {
                    let n = v.normal;
                    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    assert!((len - 1.0).abs() < 0.03, "normal length {len}");
                }
                checked += 1;
            }
        }
        assert!(checked > 0, "no FO4 shapes in NNV_REAL_SAMPLES");
    }
}
