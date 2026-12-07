//! Tiny synthetic files for tests and smoke runs, assembled by hand from the
//! format descriptions. Not game data.

use crate::geometry::{self, attr};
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

    let named: Vec<(&str, Vec<u8>)> = types.into_iter().zip(blocks).collect();
    fo4_nif(&strings, &named)
}

/// Assemble a stream-130 (Fallout 4) file from blocks, with block 0 as root.
pub fn fo4_nif(strings: &[&str], blocks: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut types: Vec<&str> = Vec::new();
    let mut index = Vec::new();
    for (t, _) in blocks {
        let i = types.iter().position(|x| x == t).unwrap_or_else(|| {
            types.push(t);
            types.len() - 1
        });
        index.push(i as u16);
    }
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
    for t in &types {
        w.sized_string_u32(t, false);
    }
    for i in index {
        w.u16(i);
    }
    for (_, b) in blocks {
        w.u32(b.len() as u32);
    }
    let longest = strings.iter().map(|s| s.len()).max().unwrap_or(0);
    w.u32(strings.len() as u32).u32(longest as u32);
    for s in strings {
        w.sized_string_u32(s, false);
    }
    w.u32(0);
    for (_, b) in blocks {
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

/// A stream-130 mesh with one `BSTriShape` (half-precision positions, UV,
/// normal, tangent) under a root node. `verts` are (position, unit normal).
pub fn fo4_shape_mesh(verts: &[([f32; 3], [f32; 3])], tris: &[[u16; 3]]) -> Vec<u8> {
    let a = attr::VERTEX | attr::UV | attr::NORMAL | attr::TANGENT;
    let stride = geometry::vertex_size(a).expect("supported attributes");
    let mut b = Writer::new();
    b.u32(1).u32(0).i32(-1).u32(14).vec3([0.0; 3]);
    for k in 0..9 {
        b.f32(if k % 4 == 0 { 1.0 } else { 0.0 });
    }
    b.f32(1.0).i32(-1);
    let radius = verts
        .iter()
        .map(|(p, _)| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
        .fold(0.0f32, f32::max);
    b.vec3([0.0; 3]).f32(radius); // bound around the origin
    b.i32(-1).i32(-1).i32(-1);
    b.u64(((a as u64) << 44) | (stride / 4) as u64);
    b.u32(tris.len() as u32).u16(verts.len() as u16);
    b.u32((stride * verts.len() + 6 * tris.len()) as u32);
    for (p, n) in verts {
        for c in p {
            b.u16(geometry::f32_to_f16(*c));
        }
        b.u16(0); // bitangent x
        b.u16(geometry::f32_to_f16(p[0] * 0.5 + 0.5));
        b.u16(geometry::f32_to_f16(p[1] * 0.5 + 0.5));
        for c in n {
            b.u8(geometry::to_unorm(*c));
        }
        b.u8(geometry::to_unorm(0.0));
        // Any unit vector perpendicular to the normal will do as a tangent.
        let t = if n[2].abs() < 0.9 {
            [-n[1], n[0], 0.0]
        } else {
            [0.0, -n[2], n[1]]
        };
        let l = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        for c in t {
            b.u8(geometry::to_unorm(c / l));
        }
        b.u8(geometry::to_unorm(0.0));
    }
    for t in tris {
        b.u16(t[0]).u16(t[1]).u16(t[2]);
    }
    let mut node = Writer::new();
    node.u32(0).u32(0).i32(-1).u32(14).vec3([0.0; 3]);
    for k in 0..9 {
        node.f32(if k % 4 == 0 { 1.0 } else { 0.0 });
    }
    node.f32(1.0).i32(-1).u32(1).i32(1); // one child, no effects list in FO4
    fo4_nif(
        &["Root", "Shape"],
        &[
            ("NiNode", node.into_inner()),
            ("BSTriShape", b.into_inner()),
        ],
    )
}

/// A closed cylinder of radius 1 and height 1 with `n` sides, as exporters
/// write a barrel or can: smooth sides, flat caps with their own vertices.
pub fn fo4_cylinder(n: usize) -> Vec<u8> {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let ring = |i: usize| {
        let a = std::f32::consts::TAU * i as f32 / n as f32;
        [a.cos(), a.sin()]
    };
    for i in 0..n {
        let [x, y] = ring(i);
        verts.push(([x, y, 0.5], [x, y, 0.0]));
        verts.push(([x, y, -0.5], [x, y, 0.0]));
    }
    for i in 0..n {
        let j = (i + 1) % n;
        let (t0, b0, t1, b1) = (2 * i, 2 * i + 1, 2 * j, 2 * j + 1);
        tris.push([t0 as u16, b0 as u16, b1 as u16]);
        tris.push([t0 as u16, b1 as u16, t1 as u16]);
    }
    for (z, nz) in [(0.5f32, 1.0f32), (-0.5, -1.0)] {
        let c = verts.len();
        verts.push(([0.0, 0.0, z], [0.0, 0.0, nz]));
        for i in 0..n {
            let [x, y] = ring(i);
            verts.push(([x, y, z], [0.0, 0.0, nz]));
        }
        for i in 0..n {
            let (p, q) = (c + 1 + i, c + 1 + (i + 1) % n);
            let t = if nz > 0.0 { [c, p, q] } else { [c, q, p] };
            tris.push(t.map(|x| x as u16));
        }
    }
    fo4_shape_mesh(&verts, &tris)
}
