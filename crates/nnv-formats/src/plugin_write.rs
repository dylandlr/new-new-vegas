//! Writing small Fallout 4 plugins: records, subrecords and groups.
//!
//! Layout: 24-byte record headers (type, data size, flags, form id, version
//! control word, form version, unknown) and 24-byte group headers ("GRUP",
//! size including the header, label, group type, then 8 bytes left zero),
//! as `esp.rs` reads them. The form version (131) and the `TES4` fields
//! (`HEDR` version 1.0, `CNAM`, `MAST` + `DATA`, `INTV` 1) are copied from a
//! Creation Kit-made FO4 plugin (LOOT testing-plugins `Blank.esp`). Record
//! contents follow xEdit's FO4 definitions (`wbDefinitionsFO4.pas`).

use crate::reader::Writer;
use crate::{Error, Result};

/// Form version of Fallout 4 records.
pub const FORM_VERSION: u16 = 131;

/// One record.
#[derive(Debug, Clone)]
pub struct Record {
    /// Record type.
    pub sig: [u8; 4],
    /// Record flags.
    pub flags: u32,
    /// Form id (high byte: master index, or the master count for the
    /// plugin's own records).
    pub form_id: u32,
    /// Subrecords in order.
    pub fields: Vec<([u8; 4], Vec<u8>)>,
}

impl Record {
    /// A record with no subrecords.
    pub fn new(sig: &[u8; 4], form_id: u32) -> Self {
        Self {
            sig: *sig,
            flags: 0,
            form_id,
            fields: Vec::new(),
        }
    }

    /// Add a subrecord.
    pub fn field(mut self, sig: &[u8; 4], data: impl Into<Vec<u8>>) -> Self {
        self.fields.push((*sig, data.into()));
        self
    }

    fn write(&self, w: &mut Writer) -> Result<()> {
        let mut body = Writer::new();
        for (sig, data) in &self.fields {
            let len = u16::try_from(data.len()).map_err(|_| {
                Error::invalid(format!(
                    "{} field of {} bytes needs XXXX, not supported",
                    String::from_utf8_lossy(sig),
                    data.len()
                ))
            })?;
            body.bytes(sig).u16(len).bytes(data);
        }
        let body = body.into_inner();
        w.bytes(&self.sig)
            .u32(body.len() as u32)
            .u32(self.flags)
            .u32(self.form_id)
            .u32(0)
            .u16(FORM_VERSION)
            .u16(0)
            .bytes(&body);
        Ok(())
    }
}

/// A record or a group of them.
#[derive(Debug, Clone)]
pub enum Node {
    /// A record.
    Record(Record),
    /// A group: label (record type for top groups, a form id or block
    /// number otherwise), group type, contents.
    Group {
        /// Label bytes.
        label: [u8; 4],
        /// Group type (0 top, 2/3 interior cell block/sub-block, 6 cell
        /// children, 8 persistent, 9 temporary).
        kind: i32,
        /// Contents.
        children: Vec<Node>,
    },
}

impl Node {
    /// Records and groups in this node, itself included.
    pub fn count(&self) -> u32 {
        match self {
            Node::Record(_) => 1,
            Node::Group { children, .. } => 1 + children.iter().map(Node::count).sum::<u32>(),
        }
    }

    fn write(&self, w: &mut Writer) -> Result<()> {
        match self {
            Node::Record(r) => r.write(w),
            Node::Group {
                label,
                kind,
                children,
            } => {
                let mut body = Writer::new();
                for c in children {
                    c.write(&mut body)?;
                }
                let body = body.into_inner();
                w.bytes(b"GRUP")
                    .u32(24 + body.len() as u32)
                    .bytes(label)
                    .i32(*kind)
                    .u32(0)
                    .u32(0)
                    .bytes(&body);
                Ok(())
            }
        }
    }
}

/// A null-terminated string field; only printable ASCII is accepted, since
/// the game reads these as Windows-1252.
pub fn zstring(s: &str) -> Result<Vec<u8>> {
    if !s.bytes().all(|b| (0x20..0x7F).contains(&b)) {
        return Err(Error::invalid(format!("not plain ASCII: {s:?}")));
    }
    let mut v = s.as_bytes().to_vec();
    v.push(0);
    Ok(v)
}

/// A whole plugin: the `TES4` header, then `body`. `next_object_id` is the
/// first unused object id.
pub fn plugin(
    author: &str,
    masters: &[&str],
    next_object_id: u32,
    body: &[Node],
) -> Result<Vec<u8>> {
    let count: u32 = body.iter().map(Node::count).sum();
    let mut hedr = Writer::new();
    hedr.f32(1.0).u32(count).u32(next_object_id);
    let mut header = Record::new(b"TES4", 0)
        .field(b"HEDR", hedr.into_inner())
        .field(b"CNAM", zstring(author)?);
    for m in masters {
        header = header
            .field(b"MAST", zstring(m)?)
            .field(b"DATA", 0u64.to_le_bytes().to_vec());
    }
    header = header.field(b"INTV", 1u32.to_le_bytes().to_vec());
    let mut w = Writer::new();
    header.write(&mut w)?;
    for n in body {
        n.write(&mut w)?;
    }
    Ok(w.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_plugin_matches_the_creation_kit_header() {
        // LOOT testing-plugins "Fallout 4/Data/Blank.esp" with HEDR's next
        // object id 0xF99, author "DEFAULT", master Fallout4.esm.
        let want: Vec<u8> = [
            &b"TES4"[..],
            &75u32.to_le_bytes(),
            &[0; 8],
            &[0; 4],
            &[0x83, 0, 0, 0],
            b"HEDR\x0c\x00",
            &1.0f32.to_le_bytes(),
            &0u32.to_le_bytes(),
            &0xF99u32.to_le_bytes(),
            b"CNAM\x08\x00DEFAULT\x00",
            b"MAST\x0d\x00Fallout4.esm\x00",
            b"DATA\x08\x00",
            &[0; 8],
            b"INTV\x04\x00",
            &1u32.to_le_bytes(),
        ]
        .concat();
        assert_eq!(
            plugin("DEFAULT", &["Fallout4.esm"], 0xF99, &[]).unwrap(),
            want
        );
        if let Some(dir) = std::env::var_os("NNV_TESTING_PLUGINS") {
            let p = std::path::Path::new(&dir).join("Fallout 4/Data/Blank.esp");
            assert_eq!(std::fs::read(p).unwrap(), want);
        }
    }

    #[test]
    fn groups_count_and_size_their_contents() {
        let r = Record::new(b"STAT", 0x0100_0800).field(b"EDID", zstring("A").unwrap());
        let g = Node::Group {
            label: *b"STAT",
            kind: 0,
            children: vec![Node::Record(r)],
        };
        assert_eq!(g.count(), 2);
        let bytes = plugin("x", &[], 0x801, &[g]).unwrap();
        let p = crate::esp::Plugin::parse("t.esp", &bytes).unwrap();
        assert_eq!(p.record_counts.get("STAT"), Some(&1));
        assert!(zstring("é").is_err());
    }
}
