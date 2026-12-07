//! Fallout 4 / Fallout 76 `.ba2` archives (magic `BTDX`): read, extract, write.
//!
//! Layout, cross-checked against xEdit's `wbBSArchive.pas` and the `bsa` C++
//! library (`fo4.cpp`):
//!
//! ```text
//! header   "BTDX" u32 version, [4] type ("GNRL" | "DX10"), u32 file count, u64 name table offset
//!          version 2 and 3 (Starfield) add u64 (always 1); version 3 adds u32 compression (3 = LZ4)
//! records  per file: u32 name hash, [4] extension, u32 dir hash, u8 mod index, u8 chunk count,
//!          u16 chunk header size (0x10 GNRL, 0x18 DX10)
//!          DX10 only: u16 height, u16 width, u8 mip count, u8 DXGI format, u8 flags (1 = cubemap), u8 tile mode
//!          per chunk: u64 offset, u32 packed size (0 = stored), u32 unpacked size,
//!          DX10 only: u16 first mip, u16 last mip; then u32 0xBAADF00D
//! names    at the name table offset: per file u16 length + bytes (no terminator)
//! ```
//!
//! Fallout 4 archives are zlib-compressed. Version 1 is what the Fallout 4
//! Creation Kit's Archive2 writes; versions 7 and 8 (Fallout 4 after the 2024
//! update) share the version 1 layout per xEdit. Fallout 76 archives are read by
//! the same code; that has not been checked against a real FO76 file here.

use crate::dds::{self, DdsInfo, Format};
use crate::error::{Error, Result};
use crate::paths;
use crate::reader::{Reader, Writer};
use crate::source::{self, ReadAt};
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

const MAGIC: u32 = u32::from_le_bytes(*b"BTDX");
const GNRL: u32 = u32::from_le_bytes(*b"GNRL");
const DX10: u32 = u32::from_le_bytes(*b"DX10");
const GNMF: u32 = u32::from_le_bytes(*b"GNMF");
const SENTINEL: u32 = 0xBAAD_F00D;
const LZ4_METHOD: u32 = 3;

/// Archive content type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Any file type (`GNRL`).
    General,
    /// DirectX textures split into mip chunks (`DX10`).
    Textures,
}

/// Chunk compression codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    /// zlib stream (Fallout 4, Fallout 76).
    Zlib,
    /// Raw LZ4 block (Starfield version 3 archives).
    Lz4,
}

/// One stored piece of a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    /// Absolute offset of the stored bytes.
    pub offset: u64,
    /// Stored size when compressed; 0 when stored raw.
    pub packed_size: u32,
    /// Size after decompression.
    pub unpacked_size: u32,
    /// First mip level in this chunk (textures only).
    pub mip_first: u16,
    /// Last mip level in this chunk (textures only).
    pub mip_last: u16,
}

/// Texture description carried by a DX10 record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureHeader {
    /// Height of mip 0.
    pub height: u16,
    /// Width of mip 0.
    pub width: u16,
    /// Mip level count.
    pub mip_count: u8,
    /// `DXGI_FORMAT` value.
    pub dxgi_format: u8,
    /// Bit 0 set for cubemaps.
    pub flags: u8,
    /// Tile mode, 8 on PC.
    pub tile_mode: u8,
}

impl TextureHeader {
    /// DDS description matching this record.
    pub fn dds_info(&self) -> DdsInfo {
        let mut info = DdsInfo::new_2d(
            self.width as u32,
            self.height as u32,
            self.mip_count as u32,
            Format::from_dxgi(self.dxgi_format as u32),
        );
        info.cubemap = self.flags & 1 != 0;
        info
    }
}

/// One file in the archive.
#[derive(Debug, Clone)]
pub struct Entry {
    /// Path from the name table, as stored (or `dirhash/namehash.ext` when the archive has none).
    pub name: String,
    /// CRC of the file stem.
    pub name_hash: u32,
    /// Extension, up to four bytes, zero padded.
    pub extension: [u8; 4],
    /// CRC of the directory.
    pub dir_hash: u32,
    /// Stored pieces in order.
    pub chunks: Vec<Chunk>,
    /// Texture header for DX10 archives.
    pub texture: Option<TextureHeader>,
}

impl Entry {
    /// Size of the extracted file. For textures this includes the DDS header that
    /// extraction adds.
    pub fn unpacked_size(&self) -> u64 {
        let body: u64 = self.chunks.iter().map(|c| c.unpacked_size as u64).sum();
        match &self.texture {
            Some(t) => {
                body + dds::build_header(&t.dds_info())
                    .map(|h| h.len() as u64)
                    .unwrap_or(148)
            }
            None => body,
        }
    }

    /// Bytes this entry occupies inside the archive.
    pub fn stored_size(&self) -> u64 {
        self.chunks
            .iter()
            .map(|c| {
                if c.packed_size != 0 {
                    c.packed_size as u64
                } else {
                    c.unpacked_size as u64
                }
            })
            .sum()
    }
}

/// An open `.ba2` archive.
pub struct Ba2 {
    /// Header version field.
    pub version: u32,
    /// Content type.
    pub kind: Kind,
    /// Compression codec for packed chunks.
    pub codec: Codec,
    entries: Vec<Entry>,
    index: HashMap<String, usize>,
    src: Box<dyn ReadAt>,
}

impl std::fmt::Debug for Ba2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ba2")
            .field("version", &self.version)
            .field("kind", &self.kind)
            .field("codec", &self.codec)
            .field("entries", &self.entries.len())
            .finish()
    }
}

impl Ba2 {
    /// Open an archive on disk. Only the header, records and name table are read.
    pub fn open(path: impl AsRef<Path>) -> Result<Ba2> {
        Ba2::from_source(source::open(path)?)
    }

    /// Parse an archive from any positional source.
    pub fn from_source(src: Box<dyn ReadAt>) -> Result<Ba2> {
        let size = src.size()?;
        let head = src.read_vec(0, size.min(0x24) as usize)?;
        let mut r = Reader::new(&head);
        let magic = r.u32()?;
        if magic != MAGIC {
            return Err(Error::BadMagic {
                expected: "BTDX",
                found: format!("{magic:#010x}"),
            });
        }
        let version = r.u32()?;
        let kind = match r.u32()? {
            GNRL => Kind::General,
            DX10 => Kind::Textures,
            GNMF => return Err(Error::unsupported("PlayStation (GNMF) texture archives")),
            other => {
                return Err(Error::unsupported(format!(
                    "BA2 type {:?}",
                    crate::reader::lossy(&other.to_le_bytes())
                )));
            }
        };
        let count = r.u32()? as u64;
        let names_at = r.u64()?;
        let mut codec = Codec::Zlib;
        match version {
            1 | 7 | 8 => {}
            2 => {
                r.u64()?;
            }
            3 => {
                r.u64()?;
                if r.u32()? == LZ4_METHOD {
                    codec = Codec::Lz4;
                }
            }
            v => return Err(Error::unsupported(format!("BA2 version {v}"))),
        }
        let header_len = r.pos() as u64;

        // Each record is at least 36 bytes; reject counts the file cannot hold.
        if count.saturating_mul(24) > size {
            return Err(Error::invalid(format!(
                "file count {count} does not fit in {size} bytes"
            )));
        }
        // Read the record table in one go. GNRL records are fixed at 36 bytes;
        // DX10 records vary with chunk count, so read generously and grow if needed.
        let mut table_len = match kind {
            Kind::General => count * 36,
            Kind::Textures => count * (24 + 24),
        };
        let mut entries;
        loop {
            let avail = size.saturating_sub(header_len);
            let want = table_len.min(avail);
            let table = src.read_vec(header_len, want as usize)?;
            match parse_records(&table, count as usize, kind) {
                Ok(e) => {
                    entries = e;
                    break;
                }
                Err(Error::UnexpectedEof { .. }) if want < avail => {
                    table_len = (table_len * 2).min(avail)
                }
                Err(e) => return Err(e),
            }
        }

        if names_at > 0 && names_at < size {
            let tail = src.read_vec(names_at, (size - names_at) as usize)?;
            let mut r = Reader::new(&tail);
            for e in entries.iter_mut() {
                match r.sized_string_u16() {
                    Ok(n) => e.name = n.replace('/', "\\"),
                    Err(_) => break,
                }
            }
        }
        for e in entries.iter_mut() {
            if e.name.is_empty() {
                let ext = crate::reader::lossy_trim(&e.extension);
                e.name = format!("{:08x}\\{:08x}.{ext}", e.dir_hash, e.name_hash);
            }
        }
        let index = entries
            .iter()
            .enumerate()
            .map(|(i, e)| (paths::normalize(&e.name), i))
            .collect();
        Ok(Ba2 {
            version,
            kind,
            codec,
            entries,
            index,
            src,
        })
    }

    /// All entries in archive order.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Look up an entry by path (any case, either slash).
    pub fn find(&self, path: &str) -> Option<usize> {
        self.index.get(&paths::normalize(path)).copied()
    }

    /// Read only the first `max` bytes of a general entry's data, for header
    /// sniffing. Compressed entries are decompressed up to that point.
    pub fn read_prefix(&self, idx: usize, max: usize) -> Result<Vec<u8>> {
        let e = self.entry(idx)?;
        if let Some(t) = &e.texture {
            return dds::build_header(&t.dds_info());
        }
        let Some(c) = e.chunks.first() else {
            return Ok(Vec::new());
        };
        if c.packed_size == 0 {
            let n = (c.unpacked_size as usize).min(max);
            return Ok(self.src.read_vec(c.offset, n)?);
        }
        let raw = self.src.read_vec(c.offset, c.packed_size as usize)?;
        match self.codec {
            Codec::Zlib => {
                let mut out = Vec::with_capacity(max);
                flate2::read::ZlibDecoder::new(&raw[..])
                    .take(max as u64)
                    .read_to_end(&mut out)
                    .map_err(|err| Error::Decompress(format!("{}: {err}", e.name)))?;
                Ok(out)
            }
            Codec::Lz4 => {
                let mut out = decompress(self.codec, &raw, c.unpacked_size as usize, &e.name)?;
                out.truncate(max);
                Ok(out)
            }
        }
    }

    /// Extract an entry. Texture entries come back as a complete DDS file.
    pub fn extract(&self, idx: usize) -> Result<Vec<u8>> {
        let e = self.entry(idx)?;
        let mut out = match &e.texture {
            Some(t) => dds::build_header(&t.dds_info())?,
            None => Vec::with_capacity(e.unpacked_size() as usize),
        };
        for c in &e.chunks {
            if c.packed_size == 0 {
                out.extend_from_slice(&self.src.read_vec(c.offset, c.unpacked_size as usize)?);
            } else {
                let raw = self.src.read_vec(c.offset, c.packed_size as usize)?;
                out.extend_from_slice(&decompress(
                    self.codec,
                    &raw,
                    c.unpacked_size as usize,
                    &e.name,
                )?);
            }
        }
        Ok(out)
    }

    /// Extract by path.
    pub fn extract_path(&self, path: &str) -> Result<Vec<u8>> {
        let idx = self
            .find(path)
            .ok_or_else(|| Error::NotFound(path.to_string()))?;
        self.extract(idx)
    }

    fn entry(&self, idx: usize) -> Result<&Entry> {
        self.entries
            .get(idx)
            .ok_or_else(|| Error::NotFound(format!("entry #{idx}")))
    }
}

fn parse_records(table: &[u8], count: usize, kind: Kind) -> Result<Vec<Entry>> {
    let mut r = Reader::new(table);
    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        let name_hash = r.u32()?;
        let ext = r.bytes(4)?;
        let dir_hash = r.u32()?;
        let _mod_index = r.u8()?;
        let chunk_count = r.u8()? as usize;
        let _chunk_header_size = r.u16()?;
        let texture = match kind {
            Kind::General => {
                if chunk_count != 1 {
                    return Err(Error::invalid(format!(
                        "general record #{i} has {chunk_count} chunks, expected 1"
                    )));
                }
                None
            }
            Kind::Textures => Some(TextureHeader {
                height: r.u16()?,
                width: r.u16()?,
                mip_count: r.u8()?,
                dxgi_format: r.u8()?,
                flags: r.u8()?,
                tile_mode: r.u8()?,
            }),
        };
        let mut chunks = Vec::with_capacity(chunk_count);
        for _ in 0..chunk_count {
            let offset = r.u64()?;
            let packed_size = r.u32()?;
            let unpacked_size = r.u32()?;
            let (mip_first, mip_last) = match kind {
                Kind::General => (0, 0),
                Kind::Textures => (r.u16()?, r.u16()?),
            };
            let s = r.u32()?;
            if s != SENTINEL {
                return Err(Error::invalid(format!(
                    "record #{i}: chunk sentinel {s:#x}, expected 0xBAADF00D"
                )));
            }
            chunks.push(Chunk {
                offset,
                packed_size,
                unpacked_size,
                mip_first,
                mip_last,
            });
        }
        let mut extension = [0u8; 4];
        extension.copy_from_slice(ext);
        entries.push(Entry {
            name: String::new(),
            name_hash,
            extension,
            dir_hash,
            chunks,
            texture,
        });
    }
    Ok(entries)
}

fn decompress(codec: Codec, raw: &[u8], size: usize, name: &str) -> Result<Vec<u8>> {
    let out = match codec {
        Codec::Zlib => {
            let mut out = Vec::with_capacity(size);
            flate2::read::ZlibDecoder::new(raw)
                .read_to_end(&mut out)
                .map_err(|e| Error::Decompress(format!("{name}: {e}")))?;
            out
        }
        Codec::Lz4 => lz4_flex::block::decompress(raw, size)
            .map_err(|e| Error::Decompress(format!("{name}: {e}")))?,
    };
    if out.len() != size {
        return Err(Error::Decompress(format!(
            "{name}: got {} bytes, record says {size}",
            out.len()
        )));
    }
    Ok(out)
}

/// The hash Fallout 4 archives store for directory and file-stem strings: CRC-32
/// with the reflected 0xEDB88320 polynomial, initial value 0 and no final XOR.
/// (Not the common zlib CRC-32, which starts at 0xFFFFFFFF and inverts the result.)
pub fn hash_string(s: &str) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            *slot = c;
        }
        t
    });
    let mut h = 0u32;
    for b in s.bytes() {
        h = (h >> 8) ^ t[((h ^ b as u32) & 0xFF) as usize];
    }
    h
}

/// Hashes for a path: (directory hash, stem hash, extension bytes). The path is
/// lowercased and converted to backslashes first, as the game does.
pub fn hash_path(path: &str) -> (u32, u32, [u8; 4]) {
    let p = paths::to_game(path);
    let (dir, file) = match p.rfind('\\') {
        Some(i) => (&p[..i], &p[i + 1..]),
        None => ("", p.as_str()),
    };
    let (stem, ext) = match file.rfind('.') {
        Some(i) => (&file[..i], &file[i + 1..]),
        None => (file, ""),
    };
    let mut e = [0u8; 4];
    for (i, b) in ext.bytes().take(4).enumerate() {
        e[i] = b;
    }
    (hash_string(dir), hash_string(stem), e)
}

/// Options for [`write_general`] and [`write_textures`].
#[derive(Debug, Clone, Copy)]
pub struct WriteOptions {
    /// zlib-compress chunks. Archive2 stores sound files uncompressed; pass
    /// `false` for an archive of `.wav`/`.xwm`/`.fuz`.
    pub compress: bool,
    /// zlib level 0-9.
    pub level: u32,
}

impl Default for WriteOptions {
    fn default() -> Self {
        WriteOptions {
            compress: true,
            level: 6,
        }
    }
}

fn zlib(data: &[u8], level: u32) -> Vec<u8> {
    use std::io::Write;
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(level));
    enc.write_all(data).expect("writing to a Vec cannot fail");
    enc.finish().expect("writing to a Vec cannot fail")
}

/// Pack `(path, bytes)` pairs into a version 1 `GNRL` archive.
///
/// Paths are stored as given after conversion to backslashes; they must have a
/// directory part, as in the game (`meshes\foo.nif`).
pub fn write_general(files: &[(String, Vec<u8>)], opts: WriteOptions) -> Result<Vec<u8>> {
    let header_len = 24u64;
    let mut payloads = Vec::with_capacity(files.len());
    for (path, data) in files {
        if !paths::to_game(path).contains('\\') {
            return Err(Error::invalid(format!(
                "{path}: archive paths need a folder"
            )));
        }
        let packed = if opts.compress {
            Some(zlib(data, opts.level))
        } else {
            None
        };
        // Keep the raw bytes when compression does not help, as Archive2 does.
        let packed = packed.filter(|p| p.len() < data.len());
        payloads.push(packed);
    }
    let mut data_at = header_len + 36 * files.len() as u64;
    let mut w = Writer::new();
    w.u32(MAGIC).u32(1).u32(GNRL).u32(files.len() as u32).u64(0);
    for ((path, data), packed) in files.iter().zip(&payloads) {
        let (dir, stem, ext) = hash_path(path);
        w.u32(stem).bytes(&ext).u32(dir);
        w.u8(0).u8(1).u16(0x10);
        let stored = packed.as_ref().map_or(data.len(), |p| p.len()) as u64;
        w.u64(data_at)
            .u32(packed.as_ref().map_or(0, |p| p.len() as u32))
            .u32(data.len() as u32)
            .u32(SENTINEL);
        data_at += stored;
    }
    for ((_, data), packed) in files.iter().zip(&payloads) {
        w.bytes(packed.as_deref().unwrap_or(data));
    }
    let names_at = w.len() as u64;
    write_names(&mut w, files.iter().map(|(p, _)| p.as_str()));
    w.patch_u64(16, names_at);
    Ok(w.into_inner())
}

/// Pack DDS textures into a version 1 `DX10` archive.
///
/// Mip levels are grouped into at most four chunks, each no larger than one
/// 512x512 level of the texture's format (the default the `bsa` library uses
/// for Archive2 parity). Cubemaps are stored as a single chunk.
pub fn write_textures(files: &[(String, Vec<u8>)], opts: WriteOptions) -> Result<Vec<u8>> {
    /// First mip, last mip, raw bytes, compressed bytes (when smaller).
    type Chunk = (u16, u16, Vec<u8>, Option<Vec<u8>>);
    struct Prepared {
        hdr: TextureHeader,
        chunks: Vec<Chunk>,
    }
    let mut prepared = Vec::with_capacity(files.len());
    for (path, bytes) in files {
        if !paths::to_game(path).contains('\\') {
            return Err(Error::invalid(format!(
                "{path}: archive paths need a folder"
            )));
        }
        let dds = dds::Dds::parse(bytes).map_err(|e| Error::invalid(format!("{path}: {e}")))?;
        let info = &dds.info;
        let dxgi = info
            .format
            .dxgi()
            .ok_or_else(|| Error::unsupported(format!("{path}: no DXGI format")))?;
        if info.width > u16::MAX as u32
            || info.height > u16::MAX as u32
            || dxgi > 255
            || info.mip_count > 255
        {
            return Err(Error::unsupported(format!(
                "{path}: dimensions or format do not fit a DX10 record"
            )));
        }
        if info.array_size > 1 || info.depth > 1 {
            return Err(Error::unsupported(format!(
                "{path}: texture arrays and volumes"
            )));
        }
        let hdr = TextureHeader {
            height: info.height as u16,
            width: info.width as u16,
            mip_count: info.mip_count as u8,
            dxgi_format: dxgi as u8,
            flags: info.cubemap as u8,
            tile_mode: 8,
        };
        let payload = &dds.data[..info
            .payload_size()
            .unwrap_or(dds.data.len())
            .min(dds.data.len())];
        let mut groups: Vec<(u16, u16, Vec<u8>)> = Vec::new();
        if info.cubemap {
            groups.push((0, info.mip_count.saturating_sub(1) as u16, payload.to_vec()));
        } else {
            let limit = info.format.level_size(512, 512).unwrap_or(usize::MAX);
            let mut cur: Option<(u16, u16, Vec<u8>)> = None;
            for level in 0..info.mip_count {
                let Some((off, len)) = info.level_range(0, level) else {
                    break;
                };
                if off + len > payload.len() {
                    break;
                }
                let bytes = &payload[off..off + len];
                match cur.as_mut() {
                    Some(c) if c.2.len() + len < limit || c.2.is_empty() => {
                        c.1 = level as u16;
                        c.2.extend_from_slice(bytes);
                    }
                    _ => {
                        if let Some(done) = cur.take() {
                            groups.push(done);
                        }
                        cur = Some((level as u16, level as u16, bytes.to_vec()));
                    }
                }
            }
            if let Some(done) = cur {
                groups.push(done);
            }
            // At most four chunks: fold the tail into the fourth.
            while groups.len() > 4 {
                let last = groups.pop().unwrap();
                let prev = groups.last_mut().unwrap();
                prev.1 = last.1;
                prev.2.extend_from_slice(&last.2);
            }
        }
        let chunks = groups
            .into_iter()
            .map(|(a, b, raw)| {
                let packed = if opts.compress {
                    Some(zlib(&raw, opts.level)).filter(|p| p.len() < raw.len())
                } else {
                    None
                };
                (a, b, raw, packed)
            })
            .collect();
        prepared.push(Prepared { hdr, chunks });
    }

    let records_len: u64 = prepared
        .iter()
        .map(|p| 24 + 24 * p.chunks.len() as u64)
        .sum();
    let mut data_at = 24 + records_len;
    let mut w = Writer::new();
    w.u32(MAGIC).u32(1).u32(DX10).u32(files.len() as u32).u64(0);
    for ((path, _), p) in files.iter().zip(&prepared) {
        let (dir, stem, ext) = hash_path(path);
        w.u32(stem).bytes(&ext).u32(dir);
        w.u8(0).u8(p.chunks.len() as u8).u16(0x18);
        let h = &p.hdr;
        w.u16(h.height)
            .u16(h.width)
            .u8(h.mip_count)
            .u8(h.dxgi_format)
            .u8(h.flags)
            .u8(h.tile_mode);
        for (a, b, raw, packed) in &p.chunks {
            let stored = packed.as_ref().map_or(raw.len(), |x| x.len()) as u64;
            w.u64(data_at)
                .u32(packed.as_ref().map_or(0, |x| x.len() as u32))
                .u32(raw.len() as u32);
            w.u16(*a).u16(*b).u32(SENTINEL);
            data_at += stored;
        }
    }
    for p in &prepared {
        for (_, _, raw, packed) in &p.chunks {
            w.bytes(packed.as_deref().unwrap_or(raw));
        }
    }
    let names_at = w.len() as u64;
    write_names(&mut w, files.iter().map(|(p, _)| p.as_str()));
    w.patch_u64(16, names_at);
    Ok(w.into_inner())
}

fn write_names<'a>(w: &mut Writer, names: impl Iterator<Item = &'a str>) {
    for n in names {
        let b = crate::reader::to_bytes(&n.replace('/', "\\"));
        w.u16(b.len() as u16).bytes(&b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dds::{Dds, Image, MipFilter};

    fn open_bytes(b: Vec<u8>) -> Ba2 {
        Ba2::from_source(Box::new(b)).unwrap()
    }

    #[test]
    fn hash_matches_reference_algorithm() {
        // Empty string hashes to 0 with init 0 and no final xor.
        assert_eq!(hash_string(""), 0);
        // One byte: table[byte] since h starts at 0.
        assert_eq!(hash_string("a"), 0x3AB5_51CE); // table[0x61] of the reflected 0xEDB88320 polynomial
        let (d1, s1, e1) = hash_path("Meshes/Foo/Bar.NIF");
        let (d2, s2, e2) = hash_path("meshes\\foo\\bar.nif");
        assert_eq!((d1, s1, e1), (d2, s2, e2));
        assert_eq!(&e1, b"nif\0");
        assert_eq!(d1, hash_string("meshes\\foo"));
    }

    /// Build a GNRL archive by hand from the documented layout, independent of
    /// `write_general`, so a symmetric reader/writer bug cannot hide.
    #[test]
    fn reads_hand_built_general_archive() {
        let raw_a = b"hello mojave".to_vec();
        let raw_b = vec![7u8; 300];
        let packed_b = zlib(&raw_b, 9);
        let mut w = Writer::new();
        w.u32(MAGIC).u32(1).u32(GNRL).u32(2).u64(0);
        let data_at = 24 + 36 * 2;
        // a: stored
        w.u32(1).bytes(b"txt\0").u32(2).u8(0).u8(1).u16(0x10);
        w.u64(data_at as u64)
            .u32(0)
            .u32(raw_a.len() as u32)
            .u32(SENTINEL);
        // b: zlib
        w.u32(3).bytes(b"bin\0").u32(4).u8(0).u8(1).u16(0x10);
        w.u64((data_at + raw_a.len()) as u64)
            .u32(packed_b.len() as u32)
            .u32(raw_b.len() as u32)
            .u32(SENTINEL);
        w.bytes(&raw_a).bytes(&packed_b);
        let names = w.len() as u64;
        w.u16(10).bytes(b"misc\\a.txt").u16(10).bytes(b"misc/b.bin");
        w.patch_u64(16, names);
        let bytes = w.into_inner();

        let ba2 = open_bytes(bytes);
        assert_eq!(ba2.kind, Kind::General);
        assert_eq!(ba2.entries().len(), 2);
        assert_eq!(
            ba2.entries()[1].name,
            "misc\\b.bin",
            "forward slashes are normalized"
        );
        assert_eq!(ba2.extract_path("MISC/A.TXT").unwrap(), raw_a);
        assert_eq!(ba2.extract_path("misc\\b.bin").unwrap(), raw_b);
        assert_eq!(ba2.read_prefix(1, 5).unwrap(), vec![7u8; 5]);
    }

    #[test]
    fn general_round_trip_through_writer() {
        let files = vec![
            (
                "meshes\\clutter\\can01.nif".to_string(),
                b"not really a nif".repeat(20),
            ),
            (
                "materials\\clutter\\can01.bgsm".to_string(),
                b"BGSM".to_vec(),
            ),
        ];
        for compress in [true, false] {
            let bytes = write_general(&files, WriteOptions { compress, level: 6 }).unwrap();
            let ba2 = open_bytes(bytes);
            assert_eq!(ba2.version, 1);
            for (p, d) in &files {
                assert_eq!(&ba2.extract_path(p).unwrap(), d);
            }
            let e = &ba2.entries()[0];
            assert_eq!(
                (e.dir_hash, e.name_hash),
                (hash_string("meshes\\clutter"), hash_string("can01"))
            );
        }
    }

    #[test]
    fn texture_round_trip_reassembles_identical_dds() {
        let img = Image::from_fn(64, 32, |x, y| [(x * 4) as u8, (y * 8) as u8, 200, 255]);
        let dds_bytes = Dds::encode(&img, Format::Bc1, MipFilter::Srgb, true).unwrap();
        let files = vec![("textures\\test\\wall_d.dds".to_string(), dds_bytes.clone())];
        let ba2 = open_bytes(write_textures(&files, WriteOptions::default()).unwrap());
        assert_eq!(ba2.kind, Kind::Textures);
        let e = &ba2.entries()[0];
        let t = e.texture.unwrap();
        assert_eq!(
            (t.width, t.height, t.mip_count, t.dxgi_format),
            (64, 32, 7, 71)
        );
        let out = ba2.extract(0).unwrap();
        assert_eq!(
            out, dds_bytes,
            "legacy DXT1 header and payload must match byte for byte"
        );
        // Chunks cover every mip exactly once, in order.
        let mut next = 0u16;
        for c in &e.chunks {
            assert_eq!(c.mip_first, next);
            next = c.mip_last + 1;
        }
        assert_eq!(next, 7);
    }

    #[test]
    fn large_texture_is_split_into_at_most_four_chunks() {
        let img = Image::from_fn(1024, 1024, |x, y| {
            [(x % 256) as u8, (y % 256) as u8, 0, 255]
        });
        let dds_bytes = Dds::encode(&img, Format::Bc1, MipFilter::Linear, true).unwrap();
        let ba2 = open_bytes(
            write_textures(
                &[("textures\\a\\big_d.dds".into(), dds_bytes.clone())],
                WriteOptions::default(),
            )
            .unwrap(),
        );
        let e = &ba2.entries()[0];
        assert!(
            e.chunks.len() >= 2 && e.chunks.len() <= 4,
            "{} chunks",
            e.chunks.len()
        );
        assert_eq!(e.chunks[0].mip_first, 0);
        assert_eq!(
            e.chunks[0].mip_last, 0,
            "1024^2 BC1 level exceeds the 512^2 chunk limit on its own"
        );
        assert_eq!(ba2.extract(0).unwrap(), dds_bytes);
    }

    #[test]
    fn rejects_garbage_and_bad_sentinel() {
        assert!(matches!(
            Ba2::from_source(Box::new(b"BSA\0xxxxxxxxxxxxxxxxxxxxxxxx".to_vec())),
            Err(Error::BadMagic { .. })
        ));
        let files = vec![("a\\b.txt".to_string(), b"x".to_vec())];
        let mut bytes = write_general(&files, WriteOptions::default()).unwrap();
        // Sentinel of record 0 sits at 24 + 32.
        bytes[56] ^= 0xFF;
        assert!(matches!(
            Ba2::from_source(Box::new(bytes)),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn missing_name_table_falls_back_to_hashes() {
        let files = vec![("a\\b.txt".to_string(), b"x".to_vec())];
        let mut bytes = write_general(&files, WriteOptions::default()).unwrap();
        bytes[16..24].copy_from_slice(&0u64.to_le_bytes());
        let ba2 = open_bytes(bytes);
        assert_eq!(
            ba2.entries()[0].name,
            format!("{:08x}\\{:08x}.txt", hash_string("a"), hash_string("b"))
        );
    }
}
