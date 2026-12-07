//! Helpers shared by unit tests: temp folders and tiny synthetic game files.

pub fn tempdir() -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("nnv-test-{}-{}", std::process::id(), rand_suffix()));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn rand_suffix() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    N.fetch_add(1, Ordering::Relaxed)
        ^ (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64)
}

/// Small synthetic files built with the formats crate's public API.
pub mod nnv_formats_test {
    use nnv_formats::reader::Writer;

    pub fn fnv_mesh_referencing(texture: &str) -> Vec<u8> {
        let types = ["NiTriShapeData", "BSShaderTextureSet"];
        let mut data = Writer::new();
        data.i32(0).u16(3).u8(0).u8(0).bool8(true);
        for p in [[0.0f32, 0.0, 0.0], [150.0, 0.0, 0.0], [0.0, 0.0, 150.0]] {
            data.vec3(p);
        }
        data.u16(0)
            .bool8(false)
            .vec3([0.0; 3])
            .f32(1.0)
            .bool8(false)
            .u16(0)
            .i32(-1);
        data.u16(1).u32(3).bool8(true).u16(0).u16(1).u16(2).u16(0);
        let mut set = Writer::new();
        set.u32(1);
        set.sized_string_u32(texture, false);
        let blocks = [data.into_inner(), set.into_inner()];
        let mut w = Writer::new();
        w.bytes(b"Gamebryo File Format, Version 20.2.0.7\n");
        w.u32(0x1402_0007).u8(1).u32(11).u32(2).u32(34);
        for _ in 0..3 {
            w.u8(1).u8(0);
        }
        w.u16(2);
        for t in types {
            w.sized_string_u32(t, false);
        }
        w.u16(0).u16(1);
        for b in &blocks {
            w.u32(b.len() as u32);
        }
        w.u32(0).u32(0).u32(0);
        for b in &blocks {
            w.bytes(b);
        }
        w.u32(0);
        w.into_inner()
    }

    fn field(w: &mut Writer, ty: &[u8; 4], data: &[u8]) {
        w.bytes(ty).u16(data.len() as u16).bytes(data);
    }

    fn record(ty: &[u8; 4], form: u32, data: &[u8]) -> Vec<u8> {
        let mut w = Writer::new();
        w.bytes(ty)
            .u32(data.len() as u32)
            .u32(0)
            .u32(form)
            .u32(0)
            .u16(131)
            .u16(0)
            .bytes(data);
        w.into_inner()
    }

    pub fn plugin_placing(model: &str, count: usize) -> Vec<u8> {
        let mut out = record(b"TES4", 0, &{
            let mut h = Writer::new();
            field(&mut h, b"HEDR", &[0u8; 12]);
            h.into_inner()
        });
        let mut s = Writer::new();
        field(&mut s, b"EDID", b"NVBarrel\0");
        let mut m = model.as_bytes().to_vec();
        m.push(0);
        field(&mut s, b"MODL", &m);
        out.extend(record(b"STAT", 0x800, &s.into_inner()));
        for _ in 0..count {
            let mut r = Writer::new();
            field(&mut r, b"NAME", &0x800u32.to_le_bytes());
            out.extend(record(b"REFR", 0x900, &r.into_inner()));
        }
        out
    }

    /// Like [`plugin_placing`], inside one cell whose precombined meshes
    /// hold the first `combined` references.
    pub fn plugin_placing_precombined(model: &str, count: usize, combined: usize) -> Vec<u8> {
        let mut out = record(b"TES4", 0, &{
            let mut h = Writer::new();
            field(&mut h, b"HEDR", &[0u8; 12]);
            h.into_inner()
        });
        let mut s = Writer::new();
        field(&mut s, b"EDID", b"NVBarrel\0");
        let mut m = model.as_bytes().to_vec();
        m.push(0);
        field(&mut s, b"MODL", &m);
        out.extend(record(b"STAT", 0x800, &s.into_inner()));
        let mut xcri = Writer::new();
        // The reference count counts both members of each pair.
        xcri.u32(1).u32(2 * combined as u32).u32(0x1234);
        for i in 0..combined {
            xcri.u32(0x900 + i as u32).u32(0x1234);
        }
        let mut c = Writer::new();
        field(&mut c, b"XCRI", &xcri.into_inner());
        out.extend(record(b"CELL", 0x700, &c.into_inner()));
        for i in 0..count {
            let mut r = Writer::new();
            field(&mut r, b"NAME", &0x800u32.to_le_bytes());
            out.extend(record(b"REFR", 0x900 + i as u32, &r.into_inner()));
        }
        out
    }
}
