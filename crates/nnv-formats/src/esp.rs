//! Minimal `.esm`/`.esp`/`.esl` plugin reader for Fallout 3, New Vegas and
//! Fallout 4: enough to map base objects to their models and count how often
//! each one is placed in the world.
//!
//! Record layout (shared by FO3, FNV and FO4, per UESP and xEdit):
//!
//! ```text
//! record   [4] type, u32 data size, u32 flags, u32 form id, u32 version control,
//!          u16 form version, u16 unknown            (24 bytes, then data)
//! group    "GRUP", u32 size including this header, [4] label, i32 group type,
//!          8 more bytes of stamps                    (24 bytes, then contents)
//! field    [4] type, u16 size, data; an XXXX field carries a u32 size for the next field
//! ```
//! Records with flag `0x40000` hold a u32 unpacked size and a zlib stream.
//! A form id's top byte indexes the plugin's master list; an index past the
//! end means the plugin itself.

use crate::error::{Error, Result};
use crate::paths;
use crate::reader::{Reader, lossy_trim};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;

const FLAG_MASTER: u32 = 0x1;
const FLAG_LIGHT: u32 = 0x200;
const FLAG_DELETED: u32 = 0x20;
const FLAG_COMPRESSED: u32 = 0x0004_0000;

/// A form id resolved to the plugin that defines it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct FormKey {
    /// Defining plugin file name, lowercase.
    pub plugin: String,
    /// Object index within that plugin (low 24 bits).
    pub id: u32,
}

impl std::fmt::Display for FormKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:06X}:{}", self.id, self.plugin)
    }
}

/// A record that points at a model file.
#[derive(Debug, Clone, Serialize)]
pub struct BaseObject {
    /// Who defines it (overrides keep the original key).
    pub key: FormKey,
    /// Record type, e.g. `STAT`.
    pub record_type: String,
    /// Editor ID.
    pub editor_id: String,
    /// Model path, canonical (`meshes/...`).
    pub model: String,
}

/// Everything read from one plugin.
#[derive(Debug, Clone, Serialize)]
pub struct Plugin {
    /// File name as given, lowercase.
    pub name: String,
    /// TES4 header flags.
    pub flags: u32,
    /// Master files, lowercase, in order.
    pub masters: Vec<String>,
    /// Records with a model (`MODL`, or `MOD2` for armour), in file order.
    pub objects: Vec<BaseObject>,
    /// Placed references per base object (`REFR`/`ACHR`/`ACRE` `NAME`), deleted references excluded.
    pub placements: HashMap<FormKey, u32>,
    /// Static collections: for each `SCOL`, the statics it contains and how many copies of each.
    pub collections: HashMap<FormKey, Vec<(FormKey, u32)>>,
    /// Record count per type, for a quick census.
    pub record_counts: BTreeMap<String, u32>,
    /// Placed references per base object that are part of their cell's
    /// precombined meshes (listed in the cell's `XCRI`). Only cells and
    /// references in this same plugin are matched.
    pub precombined: HashMap<FormKey, u32>,
    /// Cells with a non-empty precombined reference list.
    pub combined_cells: u32,
    /// Cells that could not be read (bad compressed data, field sizes or
    /// precombined reference list); they count as cells without precombines.
    pub bad_xcri: u32,
    /// Models named by a record field other than the record's own model:
    /// destruction stages, armour addon and race body models, and so on.
    pub other_models: HashSet<String>,
}

impl Plugin {
    /// True for a master-flagged file.
    pub fn is_master(&self) -> bool {
        self.flags & FLAG_MASTER != 0
    }

    /// True for a light (ESL-flagged) plugin.
    pub fn is_light(&self) -> bool {
        self.flags & FLAG_LIGHT != 0
    }

    /// Remember the models a record names besides its own `model`.
    fn note_other_models(&mut self, named: Vec<String>, model: &str) {
        let own = if model.is_empty() {
            String::new()
        } else {
            paths::under_root(model, "meshes")
        };
        for n in named {
            if n != own {
                self.other_models.insert(n);
            }
        }
    }

    fn resolve(&self, raw: u32) -> FormKey {
        let idx = (raw >> 24) as usize;
        let plugin = self
            .masters
            .get(idx)
            .cloned()
            .unwrap_or_else(|| self.name.clone());
        FormKey {
            plugin,
            id: raw & 0x00FF_FFFF,
        }
    }

    /// Parse a plugin held in memory. `name` is its file name (for form id resolution).
    pub fn parse(name: &str, bytes: &[u8]) -> Result<Plugin> {
        let mut p = Plugin {
            name: name.to_ascii_lowercase(),
            flags: 0,
            masters: Vec::new(),
            objects: Vec::new(),
            placements: HashMap::new(),
            collections: HashMap::new(),
            record_counts: BTreeMap::new(),
            precombined: HashMap::new(),
            combined_cells: 0,
            bad_xcri: 0,
            other_models: HashSet::new(),
        };
        // References of the most recent CELL that are inside its precombined
        // meshes; a cell's references follow it in its children group.
        let mut combined: HashSet<u32> = HashSet::new();
        let mut r = Reader::new(bytes);
        let mut first = true;
        while r.remaining() > 0 {
            let at = r.pos();
            let ty = r.bytes(4)?;
            if ty == b"GRUP" {
                let size = r.u32()? as usize;
                if size < 24 || at + size > bytes.len() {
                    return Err(Error::invalid(format!("group at {at:#x} has size {size}")));
                }
                r.skip(16)?; // label, type, stamps; then descend into the contents
                continue;
            }
            let ty = std::str::from_utf8(ty)
                .map_err(|_| Error::invalid(format!("non-text record type at {at:#x}")))?
                .to_string();
            let size = r.u32()? as usize;
            let flags = r.u32()?;
            let form = r.u32()?;
            r.skip(8)?;
            let data = r.bytes(size).map_err(|_| {
                Error::invalid(format!("{ty} record at {at:#x} runs past end of file"))
            })?;
            if first {
                if ty != "TES4" && ty != "TES3" {
                    return Err(Error::BadMagic {
                        expected: "TES4 header record",
                        found: ty,
                    });
                }
                first = false;
                p.flags = flags;
                for (fty, fdata) in fields(data)? {
                    if fty == *b"MAST" {
                        p.masters.push(lossy_trim(fdata).to_ascii_lowercase());
                    }
                }
                continue;
            }
            *p.record_counts.entry(ty.clone()).or_insert(0) += 1;
            if ty == "CELL" {
                combined.clear();
                if flags & FLAG_DELETED == 0 {
                    // Cells were skipped before precombines were read; a cell
                    // we cannot read must not cost the whole plugin: count it
                    // and treat it as plain.
                    let read = || -> Result<HashSet<u32>> {
                        let unpacked;
                        let data = if flags & FLAG_COMPRESSED != 0 {
                            unpacked = decompress(data)?;
                            &unpacked[..]
                        } else {
                            data
                        };
                        let mut refs = HashSet::new();
                        for (fty, fdata) in fields(data)? {
                            if fty == *b"XCRI" {
                                refs = combined_refs(fdata)?;
                            }
                        }
                        Ok(refs)
                    };
                    match read() {
                        Ok(c) => combined = c,
                        Err(_) => p.bad_xcri += 1,
                    }
                    if !combined.is_empty() {
                        p.combined_cells += 1;
                    }
                }
                continue;
            }
            if flags & FLAG_DELETED != 0 {
                continue;
            }
            // Skip bulky record types that never carry a model or a base reference.
            if matches!(
                ty.as_str(),
                "CELL"
                    | "WRLD"
                    | "LAND"
                    | "NAVM"
                    | "NAVI"
                    | "INFO"
                    | "DIAL"
                    | "QUST"
                    | "SCPT"
                    | "PACK"
            ) {
                continue;
            }
            let unpacked;
            let data = if flags & FLAG_COMPRESSED != 0 {
                unpacked = decompress(data)
                    .map_err(|e| Error::invalid(format!("{ty} {form:08X}: {e}")))?;
                &unpacked[..]
            } else {
                data
            };
            match ty.as_str() {
                "REFR" | "ACHR" | "ACRE" => {
                    for (fty, fdata) in fields(data)? {
                        if fty == *b"NAME" && fdata.len() >= 4 {
                            let base = u32::from_le_bytes([fdata[0], fdata[1], fdata[2], fdata[3]]);
                            *p.placements.entry(p.resolve(base)).or_insert(0) += 1;
                            if combined.contains(&form) {
                                *p.precombined.entry(p.resolve(base)).or_insert(0) += 1;
                            }
                            break;
                        }
                    }
                }
                "SCOL" => {
                    let mut parts = Vec::new();
                    let mut current: Option<FormKey> = None;
                    let mut edid = String::new();
                    let mut model = String::new();
                    let mut named = Vec::new();
                    for (fty, fdata) in fields(data)? {
                        named.extend(nif_path(fdata));
                        match &fty {
                            b"EDID" => edid = lossy_trim(fdata),
                            b"MODL" => model = lossy_trim(fdata),
                            b"ONAM" if fdata.len() >= 4 => {
                                current = Some(p.resolve(u32::from_le_bytes([
                                    fdata[0], fdata[1], fdata[2], fdata[3],
                                ])));
                            }
                            b"DATA" => {
                                if let Some(k) = current.take() {
                                    parts.push((k, (fdata.len() / 28) as u32));
                                }
                            }
                            _ => {}
                        }
                    }
                    let key = p.resolve(form);
                    p.note_other_models(named, &model);
                    if !model.is_empty() {
                        p.objects.push(BaseObject {
                            key: key.clone(),
                            record_type: ty.clone(),
                            editor_id: edid,
                            model: paths::under_root(&model, "meshes"),
                        });
                    }
                    p.collections.insert(key, parts);
                }
                _ => {
                    let mut edid = String::new();
                    let mut model = String::new();
                    let mut named = Vec::new();
                    for (fty, fdata) in fields(data)? {
                        named.extend(nif_path(fdata));
                        match &fty {
                            b"EDID" => edid = lossy_trim(fdata),
                            b"MODL" if model.is_empty() => model = lossy_trim(fdata),
                            b"MOD2" if model.is_empty() && ty == "ARMO" => {
                                model = lossy_trim(fdata)
                            }
                            _ => {}
                        }
                    }
                    p.note_other_models(named, &model);
                    if !model.is_empty() {
                        p.objects.push(BaseObject {
                            key: p.resolve(form),
                            record_type: ty.clone(),
                            editor_id: edid,
                            model: paths::under_root(&model, "meshes"),
                        });
                    }
                }
            }
        }
        if first {
            return Err(Error::invalid("empty plugin"));
        }
        Ok(p)
    }
}

/// Reference form ids of a cell's `XCRI` (Combined Reference Index), per
/// xEdit's FO4 definitions: u32 mesh count, u32 reference count, the mesh
/// ids, then (reference form id, combined mesh id) pairs. The reference
/// count counts both members of each pair (xEdit's
/// `wbCELLCombinedRefsCounter` halves it); read as a pair count, every
/// cell of the real Fallout4.esm ran past its field.
fn combined_refs(d: &[u8]) -> Result<HashSet<u32>> {
    let mut r = Reader::new(d);
    let meshes = r.u32()? as usize;
    let refs = r.u32()? as usize / 2;
    r.skip(
        meshes
            .checked_mul(4)
            .ok_or_else(|| Error::invalid("mesh count overflow"))?,
    )?;
    let mut out = HashSet::with_capacity(refs.min(1 << 16));
    for _ in 0..refs {
        out.insert(r.u32()?);
        r.u32()?;
    }
    Ok(out)
}

pub(crate) fn decompress(data: &[u8]) -> std::io::Result<Vec<u8>> {
    if data.len() < 4 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "compressed record shorter than its size field",
        ));
    }
    let n = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    let mut out = Vec::with_capacity(n.min(64 << 20));
    flate2::read::ZlibDecoder::new(&data[4..]).read_to_end(&mut out)?;
    Ok(out)
}

/// Split record data into fields, honouring `XXXX` size overrides.
pub fn fields(data: &[u8]) -> Result<Vec<([u8; 4], &[u8])>> {
    let mut r = Reader::new(data);
    let mut out = Vec::new();
    let mut big: Option<usize> = None;
    while r.remaining() >= 6 {
        let mut ty = [0u8; 4];
        ty.copy_from_slice(r.bytes(4)?);
        let small = r.u16()? as usize;
        let size = big.take().unwrap_or(small);
        let d = r.bytes(size)?;
        if &ty == b"XXXX" && d.len() == 4 {
            big = Some(u32::from_le_bytes([d[0], d[1], d[2], d[3]]) as usize);
            continue;
        }
        out.push((ty, d));
    }
    Ok(out)
}

/// The canonical mesh path held by a field, if the field is a plain string
/// naming a `.nif` file.
fn nif_path(data: &[u8]) -> Option<String> {
    let text = data.strip_suffix(&[0]).unwrap_or(data);
    if text.len() < 5 || text.len() > 260 || text.iter().any(|b| !(0x20..=0x7e).contains(b)) {
        return None;
    }
    let text = std::str::from_utf8(text).ok()?;
    if !text.to_ascii_lowercase().ends_with(".nif") {
        return None;
    }
    Some(paths::under_root(text, "meshes"))
}

/// Placement counts per model path over a load order. Later plugins override
/// earlier definitions of the same base object; placements from every plugin
/// add up. References inside static collections count once per collection placement.
pub fn model_placements(load_order: &[Plugin]) -> BTreeMap<String, ModelUse> {
    let mut defs: HashMap<FormKey, &BaseObject> = HashMap::new();
    for p in load_order {
        for o in &p.objects {
            defs.insert(o.key.clone(), o);
        }
    }
    let mut placed: HashMap<FormKey, u64> = HashMap::new();
    for p in load_order {
        for (k, n) in &p.placements {
            *placed.entry(k.clone()).or_insert(0) += *n as u64;
        }
    }
    // Expand static collections into their parts.
    let mut extra: HashMap<FormKey, u64> = HashMap::new();
    for p in load_order {
        for (scol, parts) in &p.collections {
            let n = placed.get(scol).copied().unwrap_or(0);
            if n == 0 {
                continue;
            }
            for (part, copies) in parts {
                *extra.entry(part.clone()).or_insert(0) += n * *copies as u64;
            }
        }
    }
    for (k, n) in extra {
        *placed.entry(k).or_insert(0) += n;
    }
    let mut combined: HashMap<FormKey, u64> = HashMap::new();
    for p in load_order {
        for (k, n) in &p.precombined {
            *combined.entry(k.clone()).or_insert(0) += *n as u64;
        }
    }
    let mut extra: HashMap<FormKey, u64> = HashMap::new();
    for p in load_order {
        for (scol, parts) in &p.collections {
            let n = combined.get(scol).copied().unwrap_or(0);
            for (part, copies) in parts {
                if n > 0 {
                    *extra.entry(part.clone()).or_insert(0) += n * *copies as u64;
                }
            }
        }
    }
    for (k, n) in extra {
        *combined.entry(k).or_insert(0) += n;
    }
    let mut out: BTreeMap<String, ModelUse> = BTreeMap::new();
    for (k, o) in &defs {
        let u = out.entry(o.model.clone()).or_default();
        u.placements += placed.get(k).copied().unwrap_or(0);
        u.precombined += combined.get(k).copied().unwrap_or(0);
        if u.editor_ids.len() < 8 && !o.editor_id.is_empty() {
            u.editor_ids.push(o.editor_id.clone());
        }
        if !u.record_types.contains(&o.record_type) {
            u.record_types.push(o.record_type.clone());
        }
        u.editor_ids.sort();
        u.record_types.sort();
    }
    for p in load_order {
        for m in &p.other_models {
            out.entry(m.clone()).or_default().named_elsewhere = true;
        }
    }
    out
}

/// How a model is used across a load order.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ModelUse {
    /// World placements, including static-collection parts.
    pub placements: u64,
    /// Of those, placements inside precombined meshes (see [`Plugin::precombined`]).
    pub precombined: u64,
    /// Up to eight editor IDs of records using this model.
    pub editor_ids: Vec<String>,
    /// Record types using this model.
    pub record_types: Vec<String>,
    /// Named by a field other than a record's own model: a destruction
    /// stage, an armour addon, a race's body parts and the like.
    pub named_elsewhere: bool,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::reader::Writer;
    use std::io::Write;

    pub(crate) fn field(w: &mut Writer, ty: &[u8; 4], data: &[u8]) {
        w.bytes(ty).u16(data.len() as u16).bytes(data);
    }

    pub(crate) fn record(ty: &[u8; 4], flags: u32, form: u32, data: &[u8]) -> Vec<u8> {
        let mut w = Writer::new();
        w.bytes(ty)
            .u32(data.len() as u32)
            .u32(flags)
            .u32(form)
            .u32(0)
            .u16(131)
            .u16(0);
        w.bytes(data);
        w.into_inner()
    }

    pub(crate) fn group(label: &[u8; 4], contents: &[u8]) -> Vec<u8> {
        let mut w = Writer::new();
        w.bytes(b"GRUP")
            .u32((24 + contents.len()) as u32)
            .bytes(label)
            .i32(0)
            .u32(0)
            .u32(0);
        w.bytes(contents);
        w.into_inner()
    }

    pub(crate) fn zstr(s: &str) -> Vec<u8> {
        let mut v = s.as_bytes().to_vec();
        v.push(0);
        v
    }

    /// A Fallout 4-style plugin with one master. Form 0x00001234 belongs to
    /// the master; 0x01000800 onward belong to the plugin itself.
    pub(crate) fn sample_plugin() -> Vec<u8> {
        let mut hdr = Writer::new();
        field(&mut hdr, b"HEDR", &[0u8; 12]);
        field(&mut hdr, b"MAST", &zstr("Fallout4.esm"));
        field(&mut hdr, b"DATA", &[0u8; 8]);
        let mut out = record(b"TES4", 0, 0, &hdr.into_inner());

        let mut stat = Writer::new();
        field(&mut stat, b"EDID", &zstr("NVBarrel01"));
        field(
            &mut stat,
            b"MODL",
            &zstr("Fallout34\\Clutter\\Barrel01.nif"),
        );
        let stat_rec = record(b"STAT", 0, 0x0100_0800, &stat.into_inner());

        // A compressed STAT.
        let mut stat2 = Writer::new();
        field(&mut stat2, b"EDID", &zstr("NVSignVegas"));
        field(&mut stat2, b"MODL", &zstr("Fallout34\\Signs\\Vegas.nif"));
        let raw = stat2.into_inner();
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(&raw).unwrap();
        let mut packed = (raw.len() as u32).to_le_bytes().to_vec();
        packed.extend(enc.finish().unwrap());
        let stat2_rec = record(b"STAT", FLAG_COMPRESSED, 0x0100_0801, &packed);

        // SCOL holding 3 barrels.
        let mut scol = Writer::new();
        field(&mut scol, b"EDID", &zstr("NVBarrelPile"));
        field(&mut scol, b"MODL", &zstr("SCOL\\NVBarrelPile.nif"));
        field(&mut scol, b"ONAM", &0x0100_0800u32.to_le_bytes());
        field(&mut scol, b"DATA", &[0u8; 28 * 3]);
        let scol_rec = record(b"SCOL", 0, 0x0100_0802, &scol.into_inner());

        let statics = group(b"STAT", &[stat_rec, stat2_rec].concat());
        let scols = group(b"SCOL", &scol_rec);

        let refr = |base: u32, flags: u32| {
            let mut w = Writer::new();
            field(&mut w, b"NAME", &base.to_le_bytes());
            field(&mut w, b"DATA", &[0u8; 24]);
            record(b"REFR", flags, 0x0100_0900, &w.into_inner())
        };
        let mut refs = Vec::new();
        refs.extend(refr(0x0100_0800, 0)); // barrel
        refs.extend(refr(0x0100_0800, 0)); // barrel
        refs.extend(refr(0x0100_0800, FLAG_DELETED)); // deleted barrel, ignored
        refs.extend(refr(0x0000_1234, 0)); // a Fallout4.esm object
        refs.extend(refr(0x0100_0802, 0)); // barrel pile
        refs.extend(refr(0x0100_0802, 0)); // barrel pile
        // XXXX-sized field inside a ref, to exercise the override.
        let mut w = Writer::new();
        field(&mut w, b"XXXX", &4u32.to_le_bytes());
        w.bytes(b"NAME").u16(0).bytes(&0x0100_0801u32.to_le_bytes());
        refs.extend(record(b"REFR", 0, 0x0100_0901, &w.into_inner()));
        let cells = group(b"CELL", &group(b"\0\0\0\0", &refs));

        out.extend(statics);
        out.extend(scols);
        out.extend(cells);
        out
    }

    #[test]
    fn reads_masters_models_and_placements() {
        let p = Plugin::parse("NNVTest.esp", &sample_plugin()).unwrap();
        assert_eq!(p.masters, vec!["fallout4.esm"]);
        assert_eq!(p.objects.len(), 3);
        let barrel = FormKey {
            plugin: "nnvtest.esp".into(),
            id: 0x800,
        };
        let sign = FormKey {
            plugin: "nnvtest.esp".into(),
            id: 0x801,
        };
        let master_obj = FormKey {
            plugin: "fallout4.esm".into(),
            id: 0x1234,
        };
        assert_eq!(p.placements[&barrel], 2, "deleted refs are skipped");
        assert_eq!(p.placements[&sign], 1, "XXXX size override handled");
        assert_eq!(p.placements[&master_obj], 1);
        assert_eq!(
            p.objects[1].model, "meshes/fallout34/signs/vegas.nif",
            "compressed record decoded"
        );
        assert_eq!(p.record_counts["REFR"], 7);
    }

    #[test]
    fn model_placements_expand_static_collections() {
        let p = Plugin::parse("NNVTest.esp", &sample_plugin()).unwrap();
        let uses = model_placements(&[p]);
        // 2 direct + 2 pile placements x 3 barrels each.
        assert_eq!(uses["meshes/fallout34/clutter/barrel01.nif"].placements, 8);
        assert_eq!(
            uses["meshes/fallout34/clutter/barrel01.nif"].editor_ids,
            vec!["NVBarrel01"]
        );
        assert_eq!(uses["meshes/scol/nvbarrelpile.nif"].placements, 2);
    }

    #[test]
    fn counts_references_inside_precombined_meshes() {
        let mut hdr = Writer::new();
        field(&mut hdr, b"HEDR", &[0u8; 12]);
        let mut out = record(b"TES4", 0, 0, &hdr.into_inner());
        let mut stat = Writer::new();
        field(&mut stat, b"EDID", &zstr("NVBarrel01"));
        field(&mut stat, b"MODL", &zstr("Clutter\\Barrel01.nif"));
        out.extend(group(
            b"STAT",
            &record(b"STAT", 0, 0x800, &stat.into_inner()),
        ));
        let refr = |form: u32| {
            let mut w = Writer::new();
            field(&mut w, b"NAME", &0x800u32.to_le_bytes());
            record(b"REFR", 0, form, &w.into_inner())
        };
        // Cell 1 combines refs 0x901 and 0x902 into one mesh; 0x903 is loose.
        let mut xcri = Writer::new();
        // Reference count 4: two pairs, each member counted.
        xcri.u32(1).u32(4).u32(0xABCD);
        xcri.u32(0x901).u32(0xABCD).u32(0x902).u32(0xABCD);
        let mut cell = Writer::new();
        field(&mut cell, b"EDID", &zstr("NVCell"));
        field(&mut cell, b"XCRI", &xcri.into_inner());
        let mut cells = record(b"CELL", 0, 0x700, &cell.into_inner());
        cells.extend(group(
            b"\0\x07\0\0",
            &[refr(0x901), refr(0x902), refr(0x903)].concat(),
        ));
        // Cell 2 has no precombines: its ref 0x901-alike form is not counted.
        cells.extend(record(b"CELL", 0, 0x701, &[]));
        cells.extend(group(b"\x01\x07\0\0", &refr(0x904)));
        out.extend(group(b"CELL", &cells));
        let p = Plugin::parse("Test.esm", &out).unwrap();
        let k = FormKey {
            plugin: "test.esm".into(),
            id: 0x800,
        };
        assert_eq!(p.placements[&k], 4);
        assert_eq!(p.precombined[&k], 2);
        assert_eq!(p.combined_cells, 1);
        assert_eq!(p.bad_xcri, 0);
        let uses = model_placements(&[p]);
        let u = &uses["meshes/clutter/barrel01.nif"];
        assert_eq!((u.placements, u.precombined), (4, 2));
    }

    #[test]
    fn unreadable_precombined_list_does_not_fail_the_plugin() {
        let mut hdr = Writer::new();
        field(&mut hdr, b"HEDR", &[0u8; 12]);
        let mut out = record(b"TES4", 0, 0, &hdr.into_inner());
        let mut cell = Writer::new();
        // Claims 5 references but holds none.
        field(&mut cell, b"XCRI", &[0, 0, 0, 0, 5, 0, 0, 0]);
        out.extend(group(
            b"CELL",
            &record(b"CELL", 0, 0x700, &cell.into_inner()),
        ));
        let p = Plugin::parse("Test.esm", &out).unwrap();
        assert_eq!((p.bad_xcri, p.combined_cells), (1, 0));

        // Neither does a damaged compressed cell or one whose field runs
        // past the record.
        let mut out = record(b"TES4", 0, 0, &{
            let mut hdr = Writer::new();
            field(&mut hdr, b"HEDR", &[0u8; 12]);
            hdr.into_inner()
        });
        let mut cells = record(b"CELL", 0x0004_0000, 0x701, &[16, 0, 0, 0, 1, 2, 3, 4]);
        cells.extend(record(b"CELL", 0, 0x702, b"XCRI\xff\x00"));
        out.extend(group(b"CELL", &cells));
        let p = Plugin::parse("Test.esm", &out).unwrap();
        assert_eq!((p.bad_xcri, p.combined_cells), (2, 0));
    }

    #[test]
    fn rejects_non_plugins() {
        assert!(Plugin::parse("x.esp", b"BTDX\x01\0\0\0").is_err());
        let bad = record(b"STAT", 0, 1, &[]);
        assert!(matches!(
            Plugin::parse("x.esp", &bad),
            Err(Error::BadMagic { .. })
        ));
    }
}
