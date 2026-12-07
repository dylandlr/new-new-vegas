//! A test plugin with one interior cell that shows every changed mesh next
//! to its original, under fixed, even lighting, so lighting, tangent and
//! shape changes can be checked in game (`coc NNVTestCell`).
//!
//! Records follow xEdit's FO4 definitions: `STAT` (EDID, OBND as six i16,
//! MODL, DNAM with max angle and material), `CELL` (EDID, DATA flags,
//! XCLL lighting of 136 bytes, LTMP), `REFR` (NAME, DATA position and
//! rotation). Interior cells sit in a `CELL` top group, a block group (type
//! 2) and a sub-block group (type 3) numbered from the cell's object id
//! (last digit, then the one before), and their references in a cell
//! children group (type 6) holding a temporary group (type 9).

use anyhow::Result;
use nnv_formats::plugin_write::{Node, Record, plugin, zstring};

/// Plugin file name.
pub const PLUGIN: &str = "NNVTestCell.esp";
/// Editor id of the cell (for `coc`).
pub const CELL: &str = "NNVTestCell";

/// One mesh to show.
#[derive(Debug, Clone)]
pub struct Item {
    /// Model path under `meshes\`, backslashes.
    pub model: String,
    /// Bounding box of the vertices.
    pub min: [f32; 3],
    /// Bounding box of the vertices.
    pub max: [f32; 3],
}

/// A changed mesh and, when there is one, its original.
#[derive(Debug, Clone)]
pub struct Pair {
    /// The mesh as the mod has it.
    pub after: Item,
    /// The original, copied to its own path.
    pub before: Option<Item>,
}

/// Where each pair went: row number and the two references' positions.
#[derive(Debug, Clone)]
pub struct Placed {
    /// Row, from 0.
    pub row: usize,
    /// Position of the original (left, negative X).
    pub before: Option<[f32; 3]>,
    /// Position of the changed mesh (right, positive X).
    pub after: [f32; 3],
}

/// Gap between objects, in game units.
const GAP: f32 = 48.0;

/// Build the plugin. Rows run along +Y; in each row the original stands
/// left of the origin and the changed mesh right of it. Both get the same
/// height, chosen so the original rests on z = 0: a changed mesh whose
/// origin sits elsewhere floats or sinks next to it exactly as it would in
/// the world.
pub fn build(pairs: &[Pair]) -> Result<(Vec<u8>, Vec<Placed>)> {
    const MASTER: u32 = 0x0100_0000; // own records: one master before us
    let mut next = 0x800u32;
    let mut id = || {
        let v = MASTER | next;
        next += 1;
        v
    };
    let mut statics = Vec::new();
    let mut refs = Vec::new();
    let mut placed = Vec::new();
    let mut y = 0.0f32;
    for (row, p) in pairs.iter().enumerate() {
        let depth = [Some(&p.after), p.before.as_ref()]
            .into_iter()
            .flatten()
            .map(|i| i.max[1] - i.min[1])
            .fold(0.0f32, f32::max);
        let centre_y = y + depth / 2.0;
        let base_z = p.before.as_ref().unwrap_or(&p.after).min[2];
        let mut put = |item: &Item, side: f32, tag: &str| -> Result<[f32; 3]> {
            let sid = id();
            statics.push(Node::Record(stat(
                sid,
                &format!("NNVTest{row:04}{tag}"),
                item,
            )?));
            // Place the box's inner edge GAP/2 from the centre line.
            let x = if side < 0.0 {
                -GAP / 2.0 - item.max[0]
            } else {
                GAP / 2.0 - item.min[0]
            };
            let pos = [x, centre_y - (item.min[1] + item.max[1]) / 2.0, -base_z];
            refs.push((sid, pos));
            Ok(pos)
        };
        let after = put(&p.after, 1.0, "After")?;
        let before = match &p.before {
            Some(b) => Some(put(b, -1.0, "Before")?),
            None => None,
        };
        placed.push(Placed { row, before, after });
        y += depth + GAP;
    }
    let cell_id = id();
    let refs: Vec<Node> = refs
        .into_iter()
        .map(|(base, pos)| {
            let mut data = Vec::with_capacity(24);
            for v in pos.into_iter().chain([0.0; 3]) {
                data.extend_from_slice(&v.to_le_bytes());
            }
            Node::Record(
                Record::new(b"REFR", id())
                    .field(b"NAME", base.to_le_bytes().to_vec())
                    .field(b"DATA", data),
            )
        })
        .collect();
    let (block, sub_block) = interior_block(cell_id);
    let cell = Record::new(b"CELL", cell_id)
        .field(b"EDID", zstring(CELL)?)
        .field(b"DATA", 1u16.to_le_bytes().to_vec()) // interior
        .field(b"XCLL", lighting())
        .field(b"LTMP", 0u32.to_le_bytes().to_vec());
    let cell_group = Node::Group {
        label: *b"CELL",
        kind: 0,
        children: vec![Node::Group {
            label: block.to_le_bytes(),
            kind: 2,
            children: vec![Node::Group {
                label: sub_block.to_le_bytes(),
                kind: 3,
                children: vec![
                    Node::Record(cell),
                    Node::Group {
                        label: cell_id.to_le_bytes(),
                        kind: 6,
                        children: vec![Node::Group {
                            label: cell_id.to_le_bytes(),
                            kind: 9,
                            children: refs,
                        }],
                    },
                ],
            }],
        }],
    };
    let body = [
        Node::Group {
            label: *b"STAT",
            kind: 0,
            children: statics,
        },
        cell_group,
    ];
    let bytes = plugin("nnv", &["Fallout4.esm"], next, &body)?;
    Ok((bytes, placed))
}

/// Block and sub-block group labels of an interior cell: the last and
/// second-to-last decimal digit of its object id (xEdit's rule; a Creation
/// Kit-made Starfield plugin agrees).
pub fn interior_block(form_id: u32) -> (i32, i32) {
    let object = form_id & 0x00FF_FFFF;
    ((object % 10) as i32, ((object / 10) % 10) as i32)
}

fn stat(form: u32, edid: &str, item: &Item) -> Result<Record> {
    let mut obnd = Vec::with_capacity(12);
    for v in item.min.iter().chain(&item.max) {
        let v = v.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        obnd.extend_from_slice(&v.to_le_bytes());
    }
    let mut dnam = Vec::with_capacity(8);
    dnam.extend_from_slice(&90.0f32.to_le_bytes()); // max angle, the default
    dnam.extend_from_slice(&0u32.to_le_bytes()); // no directional material
    Ok(Record::new(b"STAT", form)
        .field(b"EDID", zstring(edid)?)
        .field(b"OBND", obnd)
        .field(b"MODL", zstring(&item.model)?)
        .field(b"DNAM", dnam))
}

/// Interior lighting: a neutral grey ambient, the same from every side, a
/// warm-white directional light from above at 45 degrees, no fog, nothing
/// inherited from a template.
fn lighting() -> Vec<u8> {
    let mut w = Vec::with_capacity(136);
    let rgb = |w: &mut Vec<u8>, c: [u8; 3]| w.extend_from_slice(&[c[0], c[1], c[2], 0]);
    let f = |w: &mut Vec<u8>, v: f32| w.extend_from_slice(&v.to_le_bytes());
    let i = |w: &mut Vec<u8>, v: i32| w.extend_from_slice(&v.to_le_bytes());
    rgb(&mut w, [64, 64, 64]); // ambient
    rgb(&mut w, [255, 244, 229]); // directional
    rgb(&mut w, [0, 0, 0]); // fog colour near
    f(&mut w, 0.0); // fog near
    f(&mut w, 100_000.0); // fog far
    i(&mut w, 45); // directional rotation XY
    i(&mut w, 45); // directional rotation Z
    f(&mut w, 1.0); // directional fade
    f(&mut w, 0.0); // fog clip distance
    f(&mut w, 1.0); // fog power
    for _ in 0..6 {
        rgb(&mut w, [48, 48, 48]); // directional ambient X+ X- Y+ Y- Z+ Z-
    }
    rgb(&mut w, [0, 0, 0]); // specular
    f(&mut w, 1.0); // fresnel power
    rgb(&mut w, [0, 0, 0]); // fog colour far
    f(&mut w, 0.0); // fog max: no fog
    f(&mut w, 10_000.0); // light fade begin
    f(&mut w, 20_000.0); // light fade end
    w.extend_from_slice(&0u32.to_le_bytes()); // inherits nothing
    f(&mut w, 0.0); // near height mid
    f(&mut w, 10_000.0); // near height range
    rgb(&mut w, [0, 0, 0]); // fog colour high near
    rgb(&mut w, [0, 0, 0]); // fog colour high far
    for _ in 0..5 {
        f(&mut w, 1.0); // high density, near, far, high near, high far scales
    }
    f(&mut w, 0.0); // far height mid
    f(&mut w, 0.0); // far height range
    debug_assert_eq!(w.len(), 136);
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use nnv_formats::esp::{Plugin, model_placements};

    fn item(model: &str, size: f32) -> Item {
        Item {
            model: model.into(),
            min: [-size, -size, 0.0],
            max: [size, size, 2.0 * size],
        }
    }

    #[test]
    fn places_each_mesh_once_side_by_side() {
        let pairs = vec![
            Pair {
                after: item("clutter\\a.nif", 10.0),
                before: Some(item("nnvtest\\original\\clutter\\a.nif", 10.0)),
            },
            Pair {
                after: item("clutter\\b.nif", 30.0),
                before: None,
            },
        ];
        let (bytes, placed) = build(&pairs).unwrap();
        let p = Plugin::parse(PLUGIN, &bytes).unwrap();
        assert_eq!(p.masters, vec!["fallout4.esm"]);
        assert_eq!(p.record_counts.get("STAT"), Some(&3));
        assert_eq!(p.record_counts.get("CELL"), Some(&1));
        assert_eq!(p.record_counts.get("REFR"), Some(&3));
        let uses = model_placements(&[p]);
        for m in [
            "meshes/clutter/a.nif",
            "meshes/nnvtest/original/clutter/a.nif",
            "meshes/clutter/b.nif",
        ] {
            assert_eq!(uses.get(m).map(|u| u.placements), Some(1), "{m}: {uses:?}");
        }
        // Original left, changed right, a gap between, rows apart.
        let b = placed[0].before.unwrap();
        let a = placed[0].after;
        assert!(b[0] + 10.0 < a[0] - 10.0);
        assert_eq!((b[2], a[2]), (0.0, 0.0));
        assert!(placed[1].after[1] - 30.0 > placed[0].after[1] + 10.0);
        assert!(placed[1].before.is_none());
    }

    #[test]
    fn interior_block_numbers_match_a_creation_kit_plugin() {
        let Some(dir) = std::env::var_os("NNV_TESTING_PLUGINS") else {
            return;
        };
        // Starfield's Blank.esp holds one interior cell, written by the
        // Creation Kit: CELL top group > block (2) > sub-block (3) > CELL.
        let b = std::fs::read(std::path::Path::new(&dir).join("Starfield/Data/Blank.esp")).unwrap();
        let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let top = (0..b.len() - 24)
            .find(|&i| {
                &b[i..i + 4] == b"GRUP" && &b[i + 8..i + 12] == b"CELL" && u32_at(i + 12) == 0
            })
            .expect("CELL top group");
        let block = top + 24;
        let sub = block + 24;
        let cell = sub + 24;
        assert_eq!((u32_at(block + 12), u32_at(sub + 12)), (2, 3));
        assert_eq!(&b[cell..cell + 4], b"CELL");
        let (want_block, want_sub) = interior_block(u32_at(cell + 12));
        assert_eq!(u32_at(block + 8) as i32, want_block);
        assert_eq!(u32_at(sub + 8) as i32, want_sub);
    }

    #[test]
    fn lighting_has_the_fo4_size() {
        assert_eq!(lighting().len(), 136);
    }
}
