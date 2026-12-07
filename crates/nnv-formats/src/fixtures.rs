//! Tiny synthetic files for tests and smoke runs, assembled by hand from the
//! format descriptions. Not game data.

use crate::nif::ver;
use crate::reader::Writer;

/// Minimal Fallout 4 mesh assembled from nif.xml: an NiNode root with one
/// BSTriShape, its BSLightingShaderProperty (material path in the string
/// table) and a BSShaderTextureSet.
pub fn fo4_mesh() -> Vec<u8> {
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
    // BSLightingShaderProperty (stream 130, nif.xml): shader type 0,
    // NET(name=2, no extra data, no controller), flags, UV offset/scale,
    // texture set 3, emissive, root material, clamp, alpha, refraction,
    // smoothness, specular colour and strength, subsurface, rim light
    // (FLT_MAX, so a backlight power follows), greyscale scale, fresnel,
    // six wetness floats.
    let mut b = Writer::new();
    b.u32(0).u32(2).u32(0).i32(-1);
    b.u32(0x8040_0201).u32(1);
    b.f32(0.0).f32(0.0).f32(1.0).f32(1.0);
    b.i32(3);
    b.vec3([0.0; 3]).f32(1.0);
    b.u32(0xFFFF_FFFF).u32(3).f32(1.0).f32(0.0);
    b.f32(0.8).vec3([1.0; 3]).f32(1.0);
    b.f32(0.0).f32(f32::MAX).f32(0.0);
    b.f32(1.0).f32(5.0);
    for _ in 0..6 {
        b.f32(-1.0);
    }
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
pub fn fnv_mesh() -> Vec<u8> {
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
