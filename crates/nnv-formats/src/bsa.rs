//! Fallout 3 / New Vegas `.bsa` archives (magic `BSA\0`, version 104), read only.
//! Versions 103 (Oblivion) and 105 (Skyrim SE) are accepted too since the
//! layout differs only in record width and codec.
//!
//! Layout, cross-checked against the `bsa` C++ library (`tes4.cpp`) and
//! xEdit's `wbBSArchive.pas`:
//!
//! ```text
//! header   "BSA\0", u32 version, u32 folder records offset (36), u32 archive flags,
//!          u32 folder count, u32 file count, u32 total folder name length,
//!          u32 total file name length, u16 content flags, u16 padding
//! folders  per folder: u64 hash, u32 file count, then u32 offset (v103/104)
//!          or u32 padding + u64 offset (v105)
//! files    per folder: [bzstring name if flag 0x1] then per file: u64 hash, u32 size, u32 offset
//! names    if flag 0x2: NUL-terminated file names, in record order
//! data     at the file offset: [bstring "folder\file" if flag 0x100 and v>103]
//!          then, if compressed, u32 unpacked size + zlib (v103/104) or LZ4 frame (v105)
//! ```
//! Size bit 30 inverts the archive's default compression for that one file.

use crate::error::{Error, Result};
use crate::paths;
use crate::reader::Reader;
use crate::source::{self, ReadAt};
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

const MAGIC: u32 = 0x0041_5342; // "BSA\0"

/// Archive flag bits.
pub mod flags {
    /// Folder names are stored.
    pub const DIRECTORY_STRINGS: u32 = 0x1;
    /// File names are stored.
    pub const FILE_STRINGS: u32 = 0x2;
    /// Files are compressed by default.
    pub const COMPRESSED: u32 = 0x4;
    /// Xbox archive (big-endian hashes).
    pub const XBOX: u32 = 0x40;
    /// Each file's data is prefixed with its full path (v104+).
    pub const EMBEDDED_NAMES: u32 = 0x100;
}

const SIZE_COMPRESSION_TOGGLE: u32 = 1 << 30;
const SIZE_MASK: u32 = 0x3FFF_FFFF;

/// One file in the archive.
#[derive(Debug, Clone)]
pub struct Entry {
    /// Full path `folder\file` as stored.
    pub name: String,
    /// Stored size (after masking flag bits; includes any embedded name and size prefix).
    pub size: u32,
    /// Absolute offset of the stored data.
    pub offset: u32,
    /// Whether this file is compressed.
    pub compressed: bool,
}

/// An open `.bsa` archive.
pub struct Bsa {
    /// Header version (103, 104 or 105).
    pub version: u32,
    /// Archive flags (see [`flags`]).
    pub archive_flags: u32,
    entries: Vec<Entry>,
    index: HashMap<String, usize>,
    src: Box<dyn ReadAt>,
}

impl std::fmt::Debug for Bsa {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bsa")
            .field("version", &self.version)
            .field("archive_flags", &format_args!("{:#x}", self.archive_flags))
            .field("entries", &self.entries.len())
            .finish()
    }
}

impl Bsa {
    /// Open an archive on disk.
    pub fn open(path: impl AsRef<Path>) -> Result<Bsa> {
        Bsa::from_source(source::open(path)?)
    }

    /// Parse from any positional source. Reads the header and tables only.
    pub fn from_source(src: Box<dyn ReadAt>) -> Result<Bsa> {
        let size = src.size()?;
        let head = src.read_vec(0, size.min(36) as usize)?;
        let mut r = Reader::new(&head);
        let magic = r.u32()?;
        if magic != MAGIC {
            return Err(Error::BadMagic {
                expected: "BSA\\0",
                found: format!("{magic:#010x}"),
            });
        }
        let version = r.u32()?;
        if !matches!(version, 103..=105) {
            return Err(Error::unsupported(format!("BSA version {version}")));
        }
        let folders_at = r.u32()?;
        let archive_flags = r.u32()?;
        let folder_count = r.u32()? as u64;
        let file_count = r.u32()? as u64;
        let _folder_names_len = r.u32()?;
        let file_names_len = r.u32()? as u64;
        if folders_at != 36 {
            return Err(Error::invalid(format!(
                "folder records at {folders_at}, expected 36"
            )));
        }
        if archive_flags & flags::XBOX != 0 {
            return Err(Error::unsupported("Xbox BSA (big-endian hashes)"));
        }
        let folder_rec = if version == 105 { 24 } else { 16 };
        if folder_count * folder_rec + file_count * 16 > size {
            return Err(Error::invalid(
                "folder or file count larger than the archive",
            ));
        }

        // Everything up to the end of the file-name block lives in one region;
        // read it in a single call. Its exact length is not stored, so bound it by
        // the records plus generous name space and let the parser report EOF.
        let region_len = (36
            + folder_count * folder_rec
            + folder_count * 257
            + file_count * 16
            + file_names_len)
            .min(size);
        let region = src.read_vec(0, region_len as usize)?;
        let mut fr = Reader::new(&region);
        fr.seek(36)?;
        let mut counts = Vec::with_capacity(folder_count as usize);
        for _ in 0..folder_count {
            let _hash = fr.u64()?;
            let n = fr.u32()?;
            if version == 105 {
                fr.u32()?;
                fr.u64()?;
            } else {
                fr.u32()?;
            }
            counts.push(n);
        }

        let mut raw = Vec::with_capacity(file_count as usize);
        for &n in &counts {
            let folder = if archive_flags & flags::DIRECTORY_STRINGS != 0 {
                let len = fr.u8()? as usize;
                crate::reader::lossy_trim(fr.bytes(len)?)
            } else {
                String::new()
            };
            for _ in 0..n {
                let _hash = fr.u64()?;
                let size_field = fr.u32()?;
                let offset = fr.u32()?;
                raw.push((folder.clone(), size_field, offset));
            }
        }
        let mut names: Vec<String> = Vec::new();
        if archive_flags & flags::FILE_STRINGS != 0 {
            for _ in 0..raw.len() {
                names.push(fr.zstring()?);
            }
        }

        let default_compressed = archive_flags & flags::COMPRESSED != 0;
        let mut entries = Vec::with_capacity(raw.len());
        for (i, (folder, size_field, offset)) in raw.into_iter().enumerate() {
            let compressed = default_compressed != (size_field & SIZE_COMPRESSION_TOGGLE != 0);
            let file = names.get(i).cloned().unwrap_or_default();
            let name = match (folder.is_empty(), file.is_empty()) {
                (false, false) => format!("{folder}\\{file}"),
                (true, false) => file,
                (false, true) => format!("{folder}\\#{i}"),
                (true, true) => format!("#{i}"),
            };
            entries.push(Entry {
                name,
                size: size_field & SIZE_MASK,
                offset,
                compressed,
            });
        }
        let index = entries
            .iter()
            .enumerate()
            .map(|(i, e)| (paths::normalize(&e.name), i))
            .collect();
        Ok(Bsa {
            version,
            archive_flags,
            entries,
            index,
            src,
        })
    }

    /// All entries.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Look up an entry by path (any case, either slash).
    pub fn find(&self, path: &str) -> Option<usize> {
        self.index.get(&paths::normalize(path)).copied()
    }

    /// Extract an entry's file contents.
    pub fn extract(&self, idx: usize) -> Result<Vec<u8>> {
        let e = self
            .entries
            .get(idx)
            .ok_or_else(|| Error::NotFound(format!("entry #{idx}")))?;
        let stored = self.src.read_vec(e.offset as u64, e.size as usize)?;
        let mut r = Reader::new(&stored);
        if self.version > 103 && self.archive_flags & flags::EMBEDDED_NAMES != 0 {
            let n = r.u8()? as usize;
            r.skip(n)?;
        }
        if !e.compressed {
            return Ok(r.rest().to_vec());
        }
        let unpacked = r.u32()? as usize;
        let body = r.rest();
        let mut out = Vec::with_capacity(unpacked);
        if self.version == 105 {
            lz4_flex::frame::FrameDecoder::new(body)
                .read_to_end(&mut out)
                .map_err(|err| Error::Decompress(format!("{}: {err}", e.name)))?;
        } else {
            flate2::read::ZlibDecoder::new(body)
                .read_to_end(&mut out)
                .map_err(|err| Error::Decompress(format!("{}: {err}", e.name)))?;
        }
        if out.len() != unpacked {
            return Err(Error::Decompress(format!(
                "{}: got {} bytes, header says {unpacked}",
                e.name,
                out.len()
            )));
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
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::reader::Writer;
    use std::io::Write;

    /// Assemble a version 104 archive from the documented layout. Hashes are
    /// zero because the reader does not use them. Returns the archive bytes.
    pub(crate) fn build_v104(files: &[(&str, &[u8], bool)], archive_flags: u32) -> Vec<u8> {
        // Group by folder, keeping order.
        type Files = Vec<(String, Vec<u8>, bool)>;
        let mut folders: Vec<(String, Files)> = Vec::new();
        for (path, data, compress) in files {
            let (dir, file) = path.rsplit_once('\\').unwrap();
            match folders.iter_mut().find(|(d, _)| d == dir) {
                Some((_, v)) => v.push((file.to_string(), data.to_vec(), *compress)),
                None => folders.push((
                    dir.to_string(),
                    vec![(file.to_string(), data.to_vec(), *compress)],
                )),
            }
        }
        let file_count: usize = folders.iter().map(|(_, v)| v.len()).sum();
        let folder_names_len: usize = folders.iter().map(|(d, _)| d.len() + 1).sum();
        let file_names_len: usize = folders
            .iter()
            .flat_map(|(_, v)| v.iter())
            .map(|(f, _, _)| f.len() + 1)
            .sum();
        let default_compressed = archive_flags & flags::COMPRESSED != 0;

        let records_end =
            36 + folders.len() * 16 + folders.len() + folder_names_len + file_count * 16;
        let mut data_at = records_end + file_names_len;
        let mut blobs = Vec::new();
        let mut w = Writer::new();
        w.bytes(b"BSA\0").u32(104).u32(36).u32(archive_flags);
        w.u32(folders.len() as u32)
            .u32(file_count as u32)
            .u32(folder_names_len as u32)
            .u32(file_names_len as u32);
        w.u16(0).u16(0);
        for (_, v) in &folders {
            w.u64(0).u32(v.len() as u32).u32(0);
        }
        for (dir, v) in &folders {
            w.u8((dir.len() + 1) as u8).bytes(dir.as_bytes()).u8(0);
            for (file, data, compress) in v {
                let mut blob = Vec::new();
                if archive_flags & flags::EMBEDDED_NAMES != 0 {
                    let full = format!("{dir}\\{file}");
                    blob.push(full.len() as u8);
                    blob.extend_from_slice(full.as_bytes());
                }
                if *compress {
                    blob.extend_from_slice(&(data.len() as u32).to_le_bytes());
                    let mut enc =
                        flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
                    enc.write_all(data).unwrap();
                    blob.extend_from_slice(&enc.finish().unwrap());
                } else {
                    blob.extend_from_slice(data);
                }
                let mut size_field = blob.len() as u32;
                if *compress != default_compressed {
                    size_field |= SIZE_COMPRESSION_TOGGLE;
                }
                w.u64(0).u32(size_field).u32(data_at as u32);
                data_at += blob.len();
                blobs.push(blob);
            }
        }
        for (_, v) in &folders {
            for (file, _, _) in v {
                w.bytes(file.as_bytes()).u8(0);
            }
        }
        assert_eq!(w.len(), records_end + file_names_len);
        for b in blobs {
            w.bytes(&b);
        }
        w.into_inner()
    }

    #[test]
    fn reads_v104_with_mixed_compression() {
        let tex = vec![42u8; 2000];
        let nif = b"Gamebryo File Format".to_vec();
        let bytes = build_v104(
            &[
                ("textures\\clutter\\can01.dds", &tex, true),
                ("meshes\\clutter\\can01.nif", &nif, false),
                ("textures\\clutter\\can01_n.dds", &tex[..100], false),
            ],
            flags::DIRECTORY_STRINGS | flags::FILE_STRINGS | flags::COMPRESSED,
        );
        let bsa = Bsa::from_source(Box::new(bytes)).unwrap();
        assert_eq!(bsa.version, 104);
        assert_eq!(bsa.entries().len(), 3);
        assert!(
            bsa.entries()
                .iter()
                .any(|e| e.name == "meshes\\clutter\\can01.nif" && !e.compressed)
        );
        assert_eq!(bsa.extract_path("Textures/Clutter/Can01.dds").unwrap(), tex);
        assert_eq!(bsa.extract_path("meshes\\clutter\\can01.nif").unwrap(), nif);
        assert_eq!(
            bsa.extract_path("textures\\clutter\\can01_n.dds").unwrap(),
            &tex[..100]
        );
    }

    #[test]
    fn embedded_names_are_skipped() {
        let bytes = build_v104(
            &[
                ("textures\\a\\b.dds", b"payload", true),
                ("textures\\a\\c.dds", b"raw", false),
            ],
            flags::DIRECTORY_STRINGS
                | flags::FILE_STRINGS
                | flags::COMPRESSED
                | flags::EMBEDDED_NAMES,
        );
        let bsa = Bsa::from_source(Box::new(bytes)).unwrap();
        assert_eq!(bsa.extract_path("textures\\a\\b.dds").unwrap(), b"payload");
        assert_eq!(bsa.extract_path("textures\\a\\c.dds").unwrap(), b"raw");
    }

    #[test]
    fn rejects_wrong_magic_and_version() {
        assert!(matches!(
            Bsa::from_source(Box::new(b"BTDX".repeat(10))),
            Err(Error::BadMagic { .. })
        ));
        let mut bytes = build_v104(&[("a\\b", b"x", false)], 3);
        bytes[4] = 99;
        assert!(matches!(
            Bsa::from_source(Box::new(bytes)),
            Err(Error::Unsupported(_))
        ));
    }
}
