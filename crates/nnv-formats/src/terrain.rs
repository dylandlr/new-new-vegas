//! Terrain heights and where things stand on them: the `LAND` heightmaps
//! and placed references (`REFR` position, rotation, scale) of exterior
//! worldspaces, read from Fallout 3, New Vegas and Fallout 4 plugins.
//!
//! Layout (UESP and xEdit `wbDefinitions*.pas`, the same in all three):
//!
//! - Groups nest: type 1 (worldspace children, label = `WRLD` form id),
//!   4/5 (exterior cell block / sub-block), 6 (cell children, label = `CELL`
//!   form id), 8/9 (persistent / temporary children). Interior cells sit in
//!   the top `CELL` group, in blocks of type 2/3.
//! - `CELL` `XCLC`: i32 grid X, i32 grid Y. A cell is 4096 units square.
//! - `LAND` `VHGT`: f32 offset, 33 x 33 i8 deltas (rows run south to north,
//!   columns west to east, 128 units apart), 3 unused bytes. The first
//!   delta of a row is relative to the first point of the row below, the
//!   others to the point on their left; height = 8 x running sum.
//! - `REFR` `NAME` base, `DATA` position xyz + rotation xyz (radians),
//!   `XSCL` scale.

use crate::error::{Error, Result};
use crate::esp::{self, FormKey, Plugin, fields};
use crate::reader::{Reader, lossy_trim};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

const FLAG_DELETED: u32 = 0x20;
const FLAG_COMPRESSED: u32 = 0x0004_0000;
/// Cell edge in game units.
pub const CELL: f32 = 4096.0;
const POINTS: usize = 33;

/// A placed reference in an exterior worldspace.
#[derive(Debug, Clone, PartialEq)]
pub struct Placed {
    /// Base object.
    pub base: FormKey,
    /// Worldspace.
    pub world: FormKey,
    /// Position.
    pub pos: [f32; 3],
    /// Rotation about X, Y, Z in radians.
    pub rot: [f32; 3],
    /// Scale (1 when absent).
    pub scale: f32,
}

/// Exterior references and heightmaps of a load order; later plugins
/// override earlier ones record by record.
#[derive(Debug, Default)]
pub struct Terrain {
    /// Exterior references by their own form key.
    pub refs: HashMap<FormKey, Placed>,
    /// Heights (33 x 33, row by row from the south-west corner) per
    /// worldspace and cell grid.
    pub land: HashMap<(FormKey, i32, i32), Vec<f32>>,
}

fn resolve(name: &str, masters: &[String], raw: u32) -> FormKey {
    let idx = (raw >> 24) as usize;
    FormKey {
        plugin: masters
            .get(idx)
            .cloned()
            .unwrap_or_else(|| name.to_string()),
        id: raw & 0x00FF_FFFF,
    }
}

fn u32_at(d: &[u8], at: usize) -> Option<u32> {
    d.get(at..at + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn f32_at(d: &[u8], at: usize) -> Option<f32> {
    u32_at(d, at).map(f32::from_bits)
}

/// Heights of a `VHGT` field, or `None` when it is too short.
pub fn heights(vhgt: &[u8]) -> Option<Vec<f32>> {
    let offset = f32_at(vhgt, 0)?;
    let d = vhgt.get(4..4 + POINTS * POINTS)?;
    let mut out = vec![0f32; POINTS * POINTS];
    let mut row = offset;
    for r in 0..POINTS {
        row += d[r * POINTS] as i8 as f32;
        let mut h = row;
        out[r * POINTS] = h * 8.0;
        for c in 1..POINTS {
            h += d[r * POINTS + c] as i8 as f32;
            out[r * POINTS + c] = h * 8.0;
        }
    }
    Some(out)
}

impl Terrain {
    /// Read one plugin on top of what is already here.
    pub fn read(&mut self, name: &str, bytes: &[u8]) -> Result<()> {
        let name = name.to_ascii_lowercase();
        let mut masters = Vec::new();
        // (end offset, group type, label)
        let mut groups: Vec<(usize, i32, u32)> = Vec::new();
        let mut grids: HashMap<u32, (i32, i32)> = HashMap::new();
        let mut r = Reader::new(bytes);
        let mut first = true;
        while r.remaining() > 0 {
            let at = r.pos();
            while groups.last().is_some_and(|g| at >= g.0) {
                groups.pop();
            }
            let ty: [u8; 4] = r.bytes(4)?.try_into().expect("4 bytes");
            if &ty == b"GRUP" {
                let size = r.u32()? as usize;
                if size < 24 || at + size > bytes.len() {
                    return Err(Error::invalid(format!("group at {at:#x} has size {size}")));
                }
                let label = r.u32()?;
                let kind = r.i32()?;
                r.skip(8)?;
                groups.push((at + size, kind, label));
                continue;
            }
            let size = r.u32()? as usize;
            let flags = r.u32()?;
            let form = r.u32()?;
            r.skip(8)?;
            let data = r
                .bytes(size)
                .map_err(|_| Error::invalid(format!("record at {at:#x} runs past end of file")))?;
            if first {
                first = false;
                for (fty, fdata) in fields(data)? {
                    if fty == *b"MAST" {
                        masters.push(lossy_trim(fdata).to_ascii_lowercase());
                    }
                }
                continue;
            }
            if !matches!(&ty, b"CELL" | b"LAND" | b"REFR") {
                continue;
            }
            let world = groups
                .iter()
                .rev()
                .find(|g| g.1 == 1)
                .map(|g| resolve(&name, &masters, g.2));
            let interior = groups.iter().any(|g| matches!(g.1, 2 | 3));
            let Some(world) = world.filter(|_| !interior) else {
                continue;
            };
            let key = resolve(&name, &masters, form);
            if flags & FLAG_DELETED != 0 {
                if &ty == b"REFR" {
                    self.refs.remove(&key);
                }
                continue;
            }
            let unpacked;
            let data = if flags & FLAG_COMPRESSED != 0 {
                unpacked = esp::decompress(data).map_err(|e| {
                    Error::invalid(format!("{} {form:08X}: {e}", String::from_utf8_lossy(&ty)))
                })?;
                &unpacked[..]
            } else {
                data
            };
            match &ty {
                b"CELL" => {
                    for (fty, fdata) in fields(data)? {
                        if fty == *b"XCLC"
                            && let (Some(x), Some(y)) = (u32_at(fdata, 0), u32_at(fdata, 4))
                        {
                            grids.insert(form, (x as i32, y as i32));
                        }
                    }
                }
                b"LAND" => {
                    let cell = groups
                        .iter()
                        .rev()
                        .find(|g| g.1 == 6)
                        .and_then(|g| grids.get(&g.2));
                    let Some(&(gx, gy)) = cell else { continue };
                    for (fty, fdata) in fields(data)? {
                        if fty == *b"VHGT"
                            && let Some(h) = heights(fdata)
                        {
                            self.land.insert((world.clone(), gx, gy), h);
                        }
                    }
                }
                _ => {
                    let (mut base, mut pos, mut rot, mut scale) = (None, None, [0f32; 3], 1f32);
                    for (fty, fdata) in fields(data)? {
                        match &fty {
                            b"NAME" => base = u32_at(fdata, 0),
                            b"DATA" if fdata.len() >= 24 => {
                                let v: Vec<f32> =
                                    (0..6).filter_map(|k| f32_at(fdata, 4 * k)).collect();
                                pos = Some([v[0], v[1], v[2]]);
                                rot = [v[3], v[4], v[5]];
                            }
                            b"XSCL" => scale = f32_at(fdata, 0).unwrap_or(1.0),
                            _ => {}
                        }
                    }
                    if let (Some(b), Some(p)) = (base, pos) {
                        self.refs.insert(
                            key,
                            Placed {
                                base: resolve(&name, &masters, b),
                                world,
                                pos: p,
                                rot,
                                scale,
                            },
                        );
                    }
                }
            }
        }
        if first {
            return Err(Error::invalid("empty plugin"));
        }
        Ok(())
    }

    /// Terrain height at `x, y` in `world`, bilinear between the 128-unit
    /// grid points; `None` where the cell has no heightmap.
    pub fn height(&self, world: &FormKey, x: f32, y: f32) -> Option<f32> {
        let (gx, gy) = ((x / CELL).floor(), (y / CELL).floor());
        let h = self.land.get(&(world.clone(), gx as i32, gy as i32))?;
        let step = CELL / (POINTS - 1) as f32;
        let (u, v) = ((x - gx * CELL) / step, (y - gy * CELL) / step);
        let (c, r) = ((u.floor() as usize).min(31), (v.floor() as usize).min(31));
        let (fu, fv) = (u - c as f32, v - r as f32);
        let at = |r: usize, c: usize| h[r * POINTS + c];
        let south = at(r, c) * (1.0 - fu) + at(r, c + 1) * fu;
        let north = at(r + 1, c) * (1.0 - fu) + at(r + 1, c + 1) * fu;
        Some(south * (1.0 - fv) + north * fv)
    }
}

/// Where the ground sits in a model's own space, over its placements.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Ground {
    /// Placements measured: untilted, in a cell with a heightmap.
    pub samples: usize,
    /// Exterior placements left out: tilted more than [`MAX_TILT`], or no
    /// heightmap under them.
    pub skipped: usize,
    /// Median of (terrain height - placed Z) / scale: the height in the
    /// model's own space where the terrain meets it.
    pub median: f32,
    /// 25th and 75th percentiles of the same.
    pub p25: f32,
    /// 75th percentile.
    pub p75: f32,
}

/// Largest rotation about X or Y (radians) for a placement to count.
pub const MAX_TILT: f32 = 0.035;

/// How far an angle (radians) is from level: 6.28 is as level as 0.
fn tilt(a: f32) -> f32 {
    let t = a.rem_euclid(std::f32::consts::TAU);
    t.min(std::f32::consts::TAU - t)
}

/// Ground height in model space for every model placed directly (not
/// through a static collection) in an exterior worldspace.
pub fn ground(load_order: &[Plugin], terrain: &Terrain) -> BTreeMap<String, Ground> {
    let mut models: HashMap<&FormKey, &str> = HashMap::new();
    for p in load_order {
        for o in &p.objects {
            models.insert(&o.key, &o.model);
        }
    }
    let mut samples: BTreeMap<String, (Vec<f32>, usize)> = BTreeMap::new();
    for r in terrain.refs.values() {
        let Some(model) = models.get(&r.base) else {
            continue;
        };
        let e = samples.entry(model.to_string()).or_default();
        let level = tilt(r.rot[0]) <= MAX_TILT && tilt(r.rot[1]) <= MAX_TILT;
        match terrain
            .height(&r.world, r.pos[0], r.pos[1])
            .filter(|_| level && r.scale > 0.0)
        {
            Some(h) => e.0.push((h - r.pos[2]) / r.scale),
            None => e.1 += 1,
        }
    }
    samples
        .into_iter()
        .map(|(m, (mut v, skipped))| {
            v.sort_by(f32::total_cmp);
            let q = |f: f32| {
                if v.is_empty() {
                    0.0
                } else {
                    v[((v.len() - 1) as f32 * f).round() as usize]
                }
            };
            let g = Ground {
                samples: v.len(),
                skipped,
                median: q(0.5),
                p25: q(0.25),
                p75: q(0.75),
            };
            (m, g)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::esp::tests::{field, record, zstr};
    use crate::reader::Writer;

    fn grup(label: u32, kind: i32, contents: &[u8]) -> Vec<u8> {
        let mut w = Writer::new();
        w.bytes(b"GRUP")
            .u32((24 + contents.len()) as u32)
            .u32(label)
            .i32(kind)
            .u32(0)
            .u32(0);
        w.bytes(contents);
        w.into_inner()
    }

    fn refr(form: u32, base: u32, pos: [f32; 3], rot: [f32; 3], scale: Option<f32>) -> Vec<u8> {
        let mut w = Writer::new();
        field(&mut w, b"NAME", &base.to_le_bytes());
        let mut d = Writer::new();
        for v in pos.into_iter().chain(rot) {
            d.f32(v);
        }
        field(&mut w, b"DATA", &d.into_inner());
        if let Some(s) = scale {
            field(&mut w, b"XSCL", &s.to_le_bytes());
        }
        record(b"REFR", 0, form, &w.into_inner())
    }

    /// A plugin with one worldspace cell at grid (1, -1) whose terrain is a
    /// ramp: 1000 at its south-west corner, rising 8 units per grid step
    /// east and 16 per step north. Two water towers stand in it, one of
    /// them tilted; one more in an interior cell.
    fn sample() -> Vec<u8> {
        let mut hdr = Writer::new();
        field(&mut hdr, b"HEDR", &[0u8; 12]);
        let mut out = record(b"TES4", 0, 0, &hdr.into_inner());
        let mut stat = Writer::new();
        field(&mut stat, b"EDID", &zstr("WaterTower"));
        field(&mut stat, b"MODL", &zstr("Fallout34\\WaterTower.nif"));
        out.extend(grup(
            u32::from_le_bytes(*b"STAT"),
            0,
            &record(b"STAT", 0, 0x800, &stat.into_inner()),
        ));
        // Interior cell with a tower in it: ignored.
        let inside = [
            record(b"CELL", 0, 0x900, &[]),
            grup(
                0x900,
                6,
                &grup(0x900, 9, &refr(0xA00, 0x800, [0.0; 3], [0.0; 3], None)),
            ),
        ]
        .concat();
        out.extend(grup(
            u32::from_le_bytes(*b"CELL"),
            0,
            &grup(0, 2, &grup(0, 3, &inside)),
        ));
        let mut vhgt = Writer::new();
        vhgt.f32(125.0);
        for r in 0..POINTS {
            for c in 0..POINTS {
                // First of each row: +2 on the row below (16 units);
                // then +1 per step east (8 units).
                let d: i8 = match (r, c) {
                    (0, 0) => 0,
                    (_, 0) => 2,
                    _ => 1,
                };
                vhgt.u8(d as u8);
            }
        }
        vhgt.bytes(&[0, 0, 0]);
        let mut land = Writer::new();
        field(&mut land, b"VHGT", &vhgt.into_inner());
        let mut xclc = Writer::new();
        xclc.i32(1).i32(-1).u32(0);
        let mut cell = Writer::new();
        field(&mut cell, b"XCLC", &xclc.into_inner());
        // (x, y) = grid point (c=4, r=8) of cell (1, -1): height
        // 1000 + 8*4 + 16*8 = 1160. Tower origin 718 above it.
        let (x, y) = (CELL + 4.0 * 128.0, -CELL + 8.0 * 128.0);
        let kids = [
            record(b"LAND", 0, 0xB01, &land.into_inner()),
            refr(0xA01, 0x800, [x, y, 1160.0 + 718.0], [0.0; 3], None),
            // Half size: 359 above the ground is 718 in model space.
            refr(
                0xA02,
                0x800,
                [x, y, 1160.0 + 359.0],
                [0.0, 0.0, 1.0],
                Some(0.5),
            ),
            refr(0xA03, 0x800, [x, y, 0.0], [0.3, 0.0, 0.0], None),
            // Level, written as a full turn less a hair.
            refr(
                0xA04,
                0x800,
                [x, y, 1160.0 + 718.0],
                [6.27, -6.279, 0.0],
                None,
            ),
        ]
        .concat();
        let world_kids = [
            record(b"CELL", 0, 0xC01, &cell.into_inner()),
            grup(0xC01, 6, &grup(0xC01, 9, &kids)),
        ]
        .concat();
        let mut wrld = Writer::new();
        field(&mut wrld, b"EDID", &zstr("WastelandNV"));
        out.extend(grup(
            u32::from_le_bytes(*b"WRLD"),
            0,
            &[
                record(b"WRLD", 0, 0xD00, &wrld.into_inner()),
                grup(0xD00, 1, &grup(0, 4, &grup(0, 5, &world_kids))),
            ]
            .concat(),
        ));
        out
    }

    #[test]
    fn ground_is_measured_under_each_untilted_placement() {
        let bytes = sample();
        let mut t = Terrain::default();
        t.read("NV.esm", &bytes).unwrap();
        assert_eq!(t.refs.len(), 4, "the interior tower is left out");
        let world = FormKey {
            plugin: "nv.esm".into(),
            id: 0xD00,
        };
        let h = t
            .height(&world, CELL + 4.0 * 128.0, -CELL + 8.0 * 128.0)
            .unwrap();
        assert!((h - 1160.0).abs() < 1e-3, "{h}");
        // Halfway to the next point east and north.
        let h = t
            .height(&world, CELL + 4.5 * 128.0, -CELL + 8.5 * 128.0)
            .unwrap();
        assert!((h - 1172.0).abs() < 1e-3, "{h}");
        assert_eq!(t.height(&world, 0.0, 0.0), None, "no heightmap there");

        let plugins = vec![Plugin::parse("NV.esm", &bytes).unwrap()];
        let g = ground(&plugins, &t);
        let tower = &g["meshes/fallout34/watertower.nif"];
        assert_eq!((tower.samples, tower.skipped), (3, 1));
        assert!((tower.median + 718.0).abs() < 1e-3, "{tower:?}");
        assert!((tower.p25 + 718.0).abs() < 1e-3 && (tower.p75 + 718.0).abs() < 1e-3);
    }

    #[test]
    fn a_later_plugin_moves_or_deletes_a_reference() {
        let mut t = Terrain::default();
        t.read("NV.esm", &sample()).unwrap();
        let mut hdr = Writer::new();
        field(&mut hdr, b"MAST", &zstr("NV.esm"));
        let mut out = record(b"TES4", 0, 0, &hdr.into_inner());
        let mut xclc = Writer::new();
        xclc.i32(1).i32(-1);
        let mut cell = Writer::new();
        field(&mut cell, b"XCLC", &xclc.into_inner());
        let kids = [
            refr(0xA01, 0x800, [1.0, 2.0, 3.0], [0.0; 3], None),
            record(b"REFR", FLAG_DELETED, 0xA02, &[]),
        ]
        .concat();
        out.extend(grup(
            u32::from_le_bytes(*b"WRLD"),
            0,
            &grup(
                0xD00,
                1,
                &[
                    record(b"CELL", 0, 0xC01, &cell.into_inner()),
                    grup(0xC01, 6, &grup(0xC01, 9, &kids)),
                ]
                .concat(),
            ),
        ));
        t.read("Patch.esp", &out).unwrap();
        let key = |id| FormKey {
            plugin: "nv.esm".into(),
            id,
        };
        assert_eq!(t.refs[&key(0xA01)].pos, [1.0, 2.0, 3.0]);
        assert!(!t.refs.contains_key(&key(0xA02)));
        assert_eq!(
            t.land.len(),
            1,
            "the patch's cell has no LAND: the heights stay"
        );
    }
}
