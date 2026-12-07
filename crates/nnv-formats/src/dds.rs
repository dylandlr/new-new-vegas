//! DDS texture container: header parsing and writing, pixel decode to RGBA8,
//! and encode back to the block formats Fallout 4 reads.
//!
//! Layout follows Microsoft's DDS documentation (`DDS_HEADER`, `DDS_PIXELFORMAT`,
//! `DDS_HEADER_DXT10`). Block decode uses `bcdec_rs`; block encode uses `texpresso`
//! (BC1 to BC5). There is no BC7 or BC6H encoder here: Fallout 4's own textures are
//! BC1/BC3/BC5, so that is what the tools write.

use crate::error::{Error, Result};
use crate::reader::{Reader, Writer};
use serde::{Deserialize, Serialize};

/// `"DDS "` little-endian.
pub const DDS_MAGIC: u32 = 0x2053_4444;

const DDSD_CAPS: u32 = 0x1;
const DDSD_HEIGHT: u32 = 0x2;
const DDSD_WIDTH: u32 = 0x4;
const DDSD_PITCH: u32 = 0x8;
const DDSD_PIXELFORMAT: u32 = 0x1000;
const DDSD_MIPMAPCOUNT: u32 = 0x2_0000;
const DDSD_LINEARSIZE: u32 = 0x8_0000;

const DDPF_ALPHAPIXELS: u32 = 0x1;
const DDPF_ALPHA: u32 = 0x2;
const DDPF_FOURCC: u32 = 0x4;
const DDPF_RGB: u32 = 0x40;
const DDPF_LUMINANCE: u32 = 0x2_0000;
const DDPF_BUMPDUDV: u32 = 0x8_0000;

const DDSCAPS_COMPLEX: u32 = 0x8;
const DDSCAPS_TEXTURE: u32 = 0x1000;
const DDSCAPS_MIPMAP: u32 = 0x40_0000;
const DDSCAPS2_CUBEMAP: u32 = 0x200;
const DDSCAPS2_CUBEMAP_ALLFACES: u32 = 0xFC00;
const DDSCAPS2_VOLUME: u32 = 0x20_0000;

const DDS_DIMENSION_TEXTURE2D: u32 = 3;
const DDS_RESOURCE_MISC_TEXTURECUBE: u32 = 0x4;

const fn fourcc(s: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*s)
}

/// Pixel formats this crate understands. Numeric values of the DXGI-backed
/// variants are the `DXGI_FORMAT` enum values, which is also what a BA2 texture
/// record stores in its one-byte format field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Format {
    /// BC1 / DXT1, linear (71).
    Bc1,
    /// BC1 sRGB (72).
    Bc1Srgb,
    /// BC2 / DXT3 (74).
    Bc2,
    /// BC2 sRGB (75).
    Bc2Srgb,
    /// BC3 / DXT5 (77).
    Bc3,
    /// BC3 sRGB (78).
    Bc3Srgb,
    /// BC4 unsigned / ATI1 (80).
    Bc4,
    /// BC4 signed (81).
    Bc4Snorm,
    /// BC5 unsigned / ATI2 (83).
    Bc5,
    /// BC5 signed (84).
    Bc5Snorm,
    /// BC6H unsigned float (95). Header only: not decoded to RGBA8.
    Bc6hUf16,
    /// BC6H signed float (96). Header only.
    Bc6hSf16,
    /// BC7 (98).
    Bc7,
    /// BC7 sRGB (99).
    Bc7Srgb,
    /// 32-bit R8 G8 B8 A8 in memory order (28).
    Rgba8,
    /// 32-bit RGBA sRGB (29).
    Rgba8Srgb,
    /// 32-bit B8 G8 R8 A8 in memory order (87).
    Bgra8,
    /// 32-bit BGRA sRGB (91).
    Bgra8Srgb,
    /// 32-bit B8 G8 R8 X8, alpha ignored (88).
    Bgrx8,
    /// 24-bit B8 G8 R8. Legacy only, no DXGI equivalent.
    Bgr8,
    /// 8-bit single channel (61). Also legacy luminance.
    R8,
    /// 16-bit two channel (49).
    Rg8,
    /// 8-bit alpha only (65).
    A8,
    /// A DXGI format this crate can carry in a header but not decode.
    Other(u32),
}

impl Format {
    /// True for the sRGB variants: the GPU converts their colours to linear
    /// when sampling, so writing one as its plain variant changes how
    /// bright it looks in game.
    pub fn is_srgb(self) -> bool {
        matches!(
            self,
            Format::Bc1Srgb
                | Format::Bc2Srgb
                | Format::Bc3Srgb
                | Format::Bc7Srgb
                | Format::Rgba8Srgb
                | Format::Bgra8Srgb
        )
    }

    /// The sRGB (`on`) or plain variant of this format; formats without an
    /// sRGB variant come back unchanged.
    pub fn with_srgb(self, on: bool) -> Format {
        use Format::*;
        match (self, on) {
            (Bc1 | Bc1Srgb, true) => Bc1Srgb,
            (Bc1 | Bc1Srgb, false) => Bc1,
            (Bc2 | Bc2Srgb, true) => Bc2Srgb,
            (Bc2 | Bc2Srgb, false) => Bc2,
            (Bc3 | Bc3Srgb, true) => Bc3Srgb,
            (Bc3 | Bc3Srgb, false) => Bc3,
            (Bc7 | Bc7Srgb, true) => Bc7Srgb,
            (Bc7 | Bc7Srgb, false) => Bc7,
            (Rgba8 | Rgba8Srgb, true) => Rgba8Srgb,
            (Rgba8 | Rgba8Srgb, false) => Rgba8,
            (Bgra8 | Bgra8Srgb, true) => Bgra8Srgb,
            (Bgra8 | Bgra8Srgb, false) => Bgra8,
            (f, _) => f,
        }
    }

    /// Map a `DXGI_FORMAT` number to a variant.
    pub fn from_dxgi(v: u32) -> Format {
        match v {
            71 => Format::Bc1,
            72 => Format::Bc1Srgb,
            74 => Format::Bc2,
            75 => Format::Bc2Srgb,
            77 => Format::Bc3,
            78 => Format::Bc3Srgb,
            80 => Format::Bc4,
            81 => Format::Bc4Snorm,
            83 => Format::Bc5,
            84 => Format::Bc5Snorm,
            95 => Format::Bc6hUf16,
            96 => Format::Bc6hSf16,
            98 => Format::Bc7,
            99 => Format::Bc7Srgb,
            28 => Format::Rgba8,
            29 => Format::Rgba8Srgb,
            87 => Format::Bgra8,
            91 => Format::Bgra8Srgb,
            88 => Format::Bgrx8,
            61 => Format::R8,
            49 => Format::Rg8,
            65 => Format::A8,
            other => Format::Other(other),
        }
    }

    /// The `DXGI_FORMAT` number, or `None` for the legacy-only 24-bit format.
    pub fn dxgi(self) -> Option<u32> {
        Some(match self {
            Format::Bc1 => 71,
            Format::Bc1Srgb => 72,
            Format::Bc2 => 74,
            Format::Bc2Srgb => 75,
            Format::Bc3 => 77,
            Format::Bc3Srgb => 78,
            Format::Bc4 => 80,
            Format::Bc4Snorm => 81,
            Format::Bc5 => 83,
            Format::Bc5Snorm => 84,
            Format::Bc6hUf16 => 95,
            Format::Bc6hSf16 => 96,
            Format::Bc7 => 98,
            Format::Bc7Srgb => 99,
            Format::Rgba8 => 28,
            Format::Rgba8Srgb => 29,
            Format::Bgra8 => 87,
            Format::Bgra8Srgb => 91,
            Format::Bgrx8 => 88,
            Format::R8 => 61,
            Format::Rg8 => 49,
            Format::A8 => 65,
            Format::Bgr8 => return None,
            Format::Other(v) => v,
        })
    }

    /// Bytes per 4x4 block for block-compressed formats.
    pub fn block_bytes(self) -> Option<usize> {
        match self {
            Format::Bc1 | Format::Bc1Srgb | Format::Bc4 | Format::Bc4Snorm => Some(8),
            Format::Bc2
            | Format::Bc2Srgb
            | Format::Bc3
            | Format::Bc3Srgb
            | Format::Bc5
            | Format::Bc5Snorm
            | Format::Bc6hUf16
            | Format::Bc6hSf16
            | Format::Bc7
            | Format::Bc7Srgb => Some(16),
            _ => None,
        }
    }

    /// Bytes per pixel for uncompressed formats.
    pub fn pixel_bytes(self) -> Option<usize> {
        match self {
            Format::Rgba8
            | Format::Rgba8Srgb
            | Format::Bgra8
            | Format::Bgra8Srgb
            | Format::Bgrx8 => Some(4),
            Format::Bgr8 => Some(3),
            Format::Rg8 => Some(2),
            Format::R8 | Format::A8 => Some(1),
            _ => None,
        }
    }

    /// True for block-compressed formats.
    pub fn is_compressed(self) -> bool {
        self.block_bytes().is_some()
    }

    /// True when the format can carry a meaningful alpha channel.
    pub fn has_alpha(self) -> bool {
        matches!(
            self,
            Format::Bc1 // 1-bit punch-through is possible
                | Format::Bc1Srgb
                | Format::Bc2
                | Format::Bc2Srgb
                | Format::Bc3
                | Format::Bc3Srgb
                | Format::Bc7
                | Format::Bc7Srgb
                | Format::Rgba8
                | Format::Rgba8Srgb
                | Format::Bgra8
                | Format::Bgra8Srgb
                | Format::A8
        )
    }

    /// Short stable name used in reports.
    pub fn name(self) -> String {
        match self {
            Format::Bc1 => "BC1".into(),
            Format::Bc1Srgb => "BC1_SRGB".into(),
            Format::Bc2 => "BC2".into(),
            Format::Bc2Srgb => "BC2_SRGB".into(),
            Format::Bc3 => "BC3".into(),
            Format::Bc3Srgb => "BC3_SRGB".into(),
            Format::Bc4 => "BC4".into(),
            Format::Bc4Snorm => "BC4_SNORM".into(),
            Format::Bc5 => "BC5".into(),
            Format::Bc5Snorm => "BC5_SNORM".into(),
            Format::Bc6hUf16 => "BC6H_UF16".into(),
            Format::Bc6hSf16 => "BC6H_SF16".into(),
            Format::Bc7 => "BC7".into(),
            Format::Bc7Srgb => "BC7_SRGB".into(),
            Format::Rgba8 => "RGBA8".into(),
            Format::Rgba8Srgb => "RGBA8_SRGB".into(),
            Format::Bgra8 => "BGRA8".into(),
            Format::Bgra8Srgb => "BGRA8_SRGB".into(),
            Format::Bgrx8 => "BGRX8".into(),
            Format::Bgr8 => "BGR8".into(),
            Format::R8 => "R8".into(),
            Format::Rg8 => "RG8".into(),
            Format::A8 => "A8".into(),
            Format::Other(v) => format!("DXGI_{v}"),
        }
    }

    /// Byte size of one mip level of the given dimensions.
    pub fn level_size(self, width: u32, height: u32) -> Option<usize> {
        let (w, h) = (width.max(1) as usize, height.max(1) as usize);
        if let Some(bb) = self.block_bytes() {
            Some(w.div_ceil(4) * h.div_ceil(4) * bb)
        } else {
            self.pixel_bytes().map(|pb| w * h * pb)
        }
    }
}

/// Everything a DDS header says about the texture.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DdsInfo {
    /// Width of mip 0 in pixels.
    pub width: u32,
    /// Height of mip 0 in pixels.
    pub height: u32,
    /// Number of mip levels (at least 1).
    pub mip_count: u32,
    /// Pixel format.
    pub format: Format,
    /// True for a six-face cubemap.
    pub cubemap: bool,
    /// Depth for volume textures, else 1.
    pub depth: u32,
    /// Array size from the DX10 header, else 1. For cubemaps this counts cubes.
    pub array_size: u32,
    /// True when the file carries a `DDS_HEADER_DXT10`.
    pub dx10_header: bool,
    /// Offset of the first pixel byte from the start of the file.
    pub data_offset: usize,
}

impl DdsInfo {
    /// Describe a plain 2D texture.
    pub fn new_2d(width: u32, height: u32, mip_count: u32, format: Format) -> Self {
        DdsInfo {
            width,
            height,
            mip_count: mip_count.max(1),
            format,
            cubemap: false,
            depth: 1,
            array_size: 1,
            dx10_header: false,
            data_offset: 0,
        }
    }

    /// Number of 2D surfaces per mip chain (6 for a cubemap, else 1) times array size.
    pub fn face_count(&self) -> u32 {
        self.array_size.max(1) * if self.cubemap { 6 } else { 1 }
    }

    /// Dimensions of a mip level.
    pub fn level_dims(&self, level: u32) -> (u32, u32) {
        ((self.width >> level).max(1), (self.height >> level).max(1))
    }

    /// Byte size of one full mip chain for one face.
    pub fn chain_size(&self) -> Option<usize> {
        let mut total = 0usize;
        for level in 0..self.mip_count {
            let (w, h) = self.level_dims(level);
            total += self.format.level_size(w, h)?;
        }
        Some(total)
    }

    /// Byte size of the whole pixel payload.
    pub fn payload_size(&self) -> Option<usize> {
        Some(self.chain_size()? * self.face_count() as usize)
    }

    /// Offset and length, relative to the start of the pixel payload, of one mip
    /// level of one face. DDS stores each face's full mip chain back to back.
    pub fn level_range(&self, face: u32, level: u32) -> Option<(usize, usize)> {
        if level >= self.mip_count || face >= self.face_count() {
            return None;
        }
        let mut off = self.chain_size()? * face as usize;
        for l in 0..level {
            let (w, h) = self.level_dims(l);
            off += self.format.level_size(w, h)?;
        }
        let (w, h) = self.level_dims(level);
        Some((off, self.format.level_size(w, h)?))
    }
}

/// Parse a DDS header. `bytes` only needs to cover the header (128 or 148 bytes).
pub fn parse_header(bytes: &[u8]) -> Result<DdsInfo> {
    let mut r = Reader::new(bytes);
    let magic = r.u32()?;
    if magic != DDS_MAGIC {
        return Err(Error::BadMagic {
            expected: "DDS ",
            found: format!("{magic:#010x}"),
        });
    }
    let size = r.u32()?;
    if size != 124 {
        return Err(Error::invalid(format!(
            "DDS header size is {size}, expected 124"
        )));
    }
    let _flags = r.u32()?;
    let height = r.u32()?;
    let width = r.u32()?;
    let _pitch = r.u32()?;
    let depth = r.u32()?;
    let mip_count = r.u32()?;
    r.skip(11 * 4)?;
    // DDS_PIXELFORMAT
    let pf_size = r.u32()?;
    if pf_size != 32 {
        return Err(Error::invalid(format!(
            "DDS pixel format size is {pf_size}, expected 32"
        )));
    }
    let pf_flags = r.u32()?;
    let four = r.u32()?;
    let bits = r.u32()?;
    let (rm, gm, bm, am) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
    let _caps = r.u32()?;
    let caps2 = r.u32()?;
    r.skip(3 * 4)?;

    let mut cubemap = caps2 & DDSCAPS2_CUBEMAP != 0;
    let mut array_size = 1;
    let mut dx10_header = false;
    let volume = caps2 & DDSCAPS2_VOLUME != 0;

    let format = if pf_flags & DDPF_FOURCC != 0 {
        if four == fourcc(b"DX10") {
            dx10_header = true;
            let dxgi = r.u32()?;
            let _dimension = r.u32()?;
            let misc = r.u32()?;
            array_size = r.u32()?.max(1);
            let _misc2 = r.u32()?;
            if misc & DDS_RESOURCE_MISC_TEXTURECUBE != 0 {
                cubemap = true;
            }
            Format::from_dxgi(dxgi)
        } else if four == fourcc(b"DXT1") {
            Format::Bc1
        } else if four == fourcc(b"DXT2") || four == fourcc(b"DXT3") {
            Format::Bc2
        } else if four == fourcc(b"DXT4") || four == fourcc(b"DXT5") {
            Format::Bc3
        } else if four == fourcc(b"ATI1") || four == fourcc(b"BC4U") {
            Format::Bc4
        } else if four == fourcc(b"BC4S") {
            Format::Bc4Snorm
        } else if four == fourcc(b"ATI2") || four == fourcc(b"BC5U") {
            Format::Bc5
        } else if four == fourcc(b"BC5S") {
            Format::Bc5Snorm
        } else {
            return Err(Error::unsupported(format!(
                "DDS FourCC {:?} ({four:#010x})",
                crate::reader::lossy(&four.to_le_bytes())
            )));
        }
    } else {
        legacy_masks_to_format(pf_flags, bits, rm, gm, bm, am)?
    };

    Ok(DdsInfo {
        width,
        height,
        mip_count: mip_count.max(1),
        format,
        cubemap,
        depth: if volume { depth.max(1) } else { 1 },
        array_size,
        dx10_header,
        data_offset: r.pos(),
    })
}

fn legacy_masks_to_format(
    flags: u32,
    bits: u32,
    rm: u32,
    gm: u32,
    bm: u32,
    am: u32,
) -> Result<Format> {
    let has_alpha = flags & DDPF_ALPHAPIXELS != 0;
    let rgb = flags & (DDPF_RGB | DDPF_BUMPDUDV) != 0;
    match (bits, rm, gm, bm) {
        (32, 0x00FF_0000, 0x0000_FF00, 0x0000_00FF) if rgb => {
            Ok(if has_alpha && am == 0xFF00_0000 {
                Format::Bgra8
            } else {
                Format::Bgrx8
            })
        }
        (32, 0x0000_00FF, 0x0000_FF00, 0x00FF_0000) if rgb => Ok(Format::Rgba8),
        (24, 0x00FF_0000, 0x0000_FF00, 0x0000_00FF) if rgb => Ok(Format::Bgr8),
        (16, 0x0000_00FF, 0x0000_FF00, 0) if rgb => Ok(Format::Rg8),
        (8, 0xFF, _, _) if flags & (DDPF_LUMINANCE | DDPF_RGB) != 0 => Ok(Format::R8),
        (8, _, _, _) if flags & DDPF_ALPHA != 0 && am == 0xFF => Ok(Format::A8),
        _ => Err(Error::unsupported(format!(
            "legacy DDS pixel format: flags={flags:#x} bits={bits} masks={rm:#x}/{gm:#x}/{bm:#x}/{am:#x}"
        ))),
    }
}

/// Build a DDS header (magic included) for the given description.
///
/// A legacy FourCC or mask header is written where one exists for the format,
/// since older tools read those most reliably. sRGB formats, BC6H, BC7, texture
/// arrays, or `info.dx10_header == true` force a `DDS_HEADER_DXT10`.
pub fn build_header(info: &DdsInfo) -> Result<Vec<u8>> {
    #[derive(Clone, Copy)]
    enum Pf {
        FourCc(u32),
        Masks {
            flags: u32,
            bits: u32,
            r: u32,
            g: u32,
            b: u32,
            a: u32,
        },
    }
    let legacy = match info.format {
        Format::Bc1 => Some(Pf::FourCc(fourcc(b"DXT1"))),
        Format::Bc2 => Some(Pf::FourCc(fourcc(b"DXT3"))),
        Format::Bc3 => Some(Pf::FourCc(fourcc(b"DXT5"))),
        Format::Bc4 => Some(Pf::FourCc(fourcc(b"ATI1"))),
        Format::Bc5 => Some(Pf::FourCc(fourcc(b"ATI2"))),
        Format::Bc4Snorm => Some(Pf::FourCc(fourcc(b"BC4S"))),
        Format::Bc5Snorm => Some(Pf::FourCc(fourcc(b"BC5S"))),
        Format::Bgra8 => Some(Pf::Masks {
            flags: DDPF_RGB | DDPF_ALPHAPIXELS,
            bits: 32,
            r: 0x00FF_0000,
            g: 0x0000_FF00,
            b: 0x0000_00FF,
            a: 0xFF00_0000,
        }),
        Format::Bgrx8 => Some(Pf::Masks {
            flags: DDPF_RGB,
            bits: 32,
            r: 0x00FF_0000,
            g: 0x0000_FF00,
            b: 0x0000_00FF,
            a: 0,
        }),
        Format::Rgba8 => Some(Pf::Masks {
            flags: DDPF_RGB | DDPF_ALPHAPIXELS,
            bits: 32,
            r: 0x0000_00FF,
            g: 0x0000_FF00,
            b: 0x00FF_0000,
            a: 0xFF00_0000,
        }),
        Format::Bgr8 => Some(Pf::Masks {
            flags: DDPF_RGB,
            bits: 24,
            r: 0x00FF_0000,
            g: 0x0000_FF00,
            b: 0x0000_00FF,
            a: 0,
        }),
        Format::R8 => Some(Pf::Masks {
            flags: DDPF_LUMINANCE,
            bits: 8,
            r: 0xFF,
            g: 0,
            b: 0,
            a: 0,
        }),
        Format::A8 => Some(Pf::Masks {
            flags: DDPF_ALPHA,
            bits: 8,
            r: 0,
            g: 0,
            b: 0,
            a: 0xFF,
        }),
        _ => None,
    };
    let use_dx10 = info.dx10_header || info.array_size > 1 || legacy.is_none();
    if use_dx10 && info.format.dxgi().is_none() {
        return Err(Error::unsupported(format!(
            "{} has no DXGI format for a DX10 header",
            info.format.name()
        )));
    }

    let (w, h) = (info.width.max(1), info.height.max(1));
    // Unknown DXGI formats still get a header (pitch 0) so archives holding them
    // can be extracted byte-for-byte.
    let top = info.format.level_size(w, h).unwrap_or(0);
    let mut flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT;
    let pitch_or_linear = if info.format.is_compressed() {
        flags |= DDSD_LINEARSIZE;
        top as u32
    } else {
        flags |= DDSD_PITCH;
        (top / h as usize) as u32
    };
    if info.mip_count > 1 {
        flags |= DDSD_MIPMAPCOUNT;
    }

    let mut out = Writer::new();
    out.u32(DDS_MAGIC)
        .u32(124)
        .u32(flags)
        .u32(h)
        .u32(w)
        .u32(pitch_or_linear);
    out.u32(0); // depth
    out.u32(info.mip_count.max(1));
    for _ in 0..11 {
        out.u32(0);
    }
    out.u32(32);
    match (use_dx10, legacy) {
        (false, Some(Pf::FourCc(cc))) => {
            out.u32(DDPF_FOURCC)
                .u32(cc)
                .u32(0)
                .u32(0)
                .u32(0)
                .u32(0)
                .u32(0);
        }
        (
            false,
            Some(Pf::Masks {
                flags,
                bits,
                r,
                g,
                b,
                a,
            }),
        ) => {
            out.u32(flags).u32(0).u32(bits).u32(r).u32(g).u32(b).u32(a);
        }
        _ => {
            out.u32(DDPF_FOURCC)
                .u32(fourcc(b"DX10"))
                .u32(0)
                .u32(0)
                .u32(0)
                .u32(0)
                .u32(0);
        }
    }
    let mut caps = DDSCAPS_TEXTURE;
    if info.mip_count > 1 {
        caps |= DDSCAPS_COMPLEX | DDSCAPS_MIPMAP;
    }
    let mut caps2 = 0;
    if info.cubemap {
        caps |= DDSCAPS_COMPLEX;
        caps2 |= DDSCAPS2_CUBEMAP | DDSCAPS2_CUBEMAP_ALLFACES;
    }
    out.u32(caps).u32(caps2).u32(0).u32(0).u32(0);
    if use_dx10 {
        out.u32(info.format.dxgi().unwrap_or(0))
            .u32(DDS_DIMENSION_TEXTURE2D)
            .u32(if info.cubemap {
                DDS_RESOURCE_MISC_TEXTURECUBE
            } else {
                0
            })
            .u32(info.array_size.max(1))
            .u32(0);
    }
    Ok(out.into_inner())
}

/// An RGBA8 image, rows top to bottom, 4 bytes per pixel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `width * height * 4` bytes, R G B A.
    pub data: Vec<u8>,
}

impl Image {
    /// Solid-colour image.
    pub fn filled(width: u32, height: u32, rgba: [u8; 4]) -> Self {
        let n = (width as usize) * (height as usize);
        let mut data = Vec::with_capacity(n * 4);
        for _ in 0..n {
            data.extend_from_slice(&rgba);
        }
        Image {
            width,
            height,
            data,
        }
    }

    /// Build an image by evaluating `f(x, y)` for every pixel.
    pub fn from_fn(width: u32, height: u32, mut f: impl FnMut(u32, u32) -> [u8; 4]) -> Self {
        let mut data = Vec::with_capacity(width as usize * height as usize * 4);
        for y in 0..height {
            for x in 0..width {
                data.extend_from_slice(&f(x, y));
            }
        }
        Image {
            width,
            height,
            data,
        }
    }

    /// Read one pixel. Coordinates are clamped to the image.
    pub fn get(&self, x: u32, y: u32) -> [u8; 4] {
        let x = x.min(self.width.saturating_sub(1)) as usize;
        let y = y.min(self.height.saturating_sub(1)) as usize;
        let i = (y * self.width as usize + x) * 4;
        [
            self.data[i],
            self.data[i + 1],
            self.data[i + 2],
            self.data[i + 3],
        ]
    }

    /// Write one pixel. Out-of-range coordinates are ignored.
    pub fn set(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x < self.width && y < self.height {
            let i = (y as usize * self.width as usize + x as usize) * 4;
            self.data[i..i + 4].copy_from_slice(&rgba);
        }
    }

    /// Iterate pixels as RGBA arrays.
    pub fn pixels(&self) -> impl Iterator<Item = &[u8; 4]> {
        self.data.as_chunks::<4>().0.iter()
    }

    /// Iterate pixels mutably as RGBA arrays.
    pub fn pixels_mut(&mut self) -> impl Iterator<Item = &mut [u8; 4]> {
        self.data.as_chunks_mut::<4>().0.iter_mut()
    }

    /// Bilinear resample to a new size. Used to bring maps of different
    /// resolution onto a common grid before combining channels.
    pub fn resize(&self, width: u32, height: u32) -> Image {
        if width == self.width && height == self.height {
            return self.clone();
        }
        let (sw, sh) = (self.width.max(1) as f32, self.height.max(1) as f32);
        let mut out = Image::filled(width, height, [0, 0, 0, 0]);
        for y in 0..height {
            let fy = ((y as f32 + 0.5) * sh / height as f32 - 0.5).max(0.0);
            let y0 = fy.floor() as u32;
            let ty = fy - y0 as f32;
            for x in 0..width {
                let fx = ((x as f32 + 0.5) * sw / width as f32 - 0.5).max(0.0);
                let x0 = fx.floor() as u32;
                let tx = fx - x0 as f32;
                let (a, b, c, d) = (
                    self.get(x0, y0),
                    self.get(x0 + 1, y0),
                    self.get(x0, y0 + 1),
                    self.get(x0 + 1, y0 + 1),
                );
                let mut px = [0u8; 4];
                for i in 0..4 {
                    let top = a[i] as f32 * (1.0 - tx) + b[i] as f32 * tx;
                    let bot = c[i] as f32 * (1.0 - tx) + d[i] as f32 * tx;
                    px[i] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
                }
                out.set(x, y, px);
            }
        }
        out
    }

    /// Catmull-Rom bicubic resample, for enlarging. Sharper than
    /// [`Image::resize`]; values are clamped to 0..255.
    pub fn resize_cubic(&self, width: u32, height: u32) -> Image {
        if width == self.width && height == self.height {
            return self.clone();
        }
        fn w(t: f32) -> [f32; 4] {
            let (t2, t3) = (t * t, t * t * t);
            [
                -0.5 * t3 + t2 - 0.5 * t,
                1.5 * t3 - 2.5 * t2 + 1.0,
                -1.5 * t3 + 2.0 * t2 + 0.5 * t,
                0.5 * t3 - 0.5 * t2,
            ]
        }
        let (sw, sh) = (self.width.max(1) as f32, self.height.max(1) as f32);
        let clamp = |v: i64, max: u32| v.clamp(0, max as i64 - 1) as u32;
        let mut out = Image::filled(width, height, [0, 0, 0, 0]);
        for y in 0..height {
            let fy = (y as f32 + 0.5) * sh / height as f32 - 0.5;
            let y0 = fy.floor();
            let wy = w(fy - y0);
            for x in 0..width {
                let fx = (x as f32 + 0.5) * sw / width as f32 - 0.5;
                let x0 = fx.floor();
                let wx = w(fx - x0);
                let mut acc = [0f32; 4];
                for (j, wyj) in wy.iter().enumerate() {
                    let sy = clamp(y0 as i64 - 1 + j as i64, self.height);
                    for (i, wxi) in wx.iter().enumerate() {
                        let sx = clamp(x0 as i64 - 1 + i as i64, self.width);
                        let p = self.get(sx, sy);
                        let k = wxi * wyj;
                        for c in 0..4 {
                            acc[c] += p[c] as f32 * k;
                        }
                    }
                }
                out.set(x, y, acc.map(|v| v.round().clamp(0.0, 255.0) as u8));
            }
        }
        out
    }

    /// Halve the image with a 2x2 box filter.
    pub fn downsample(&self, mode: MipFilter) -> Image {
        let (nw, nh) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let mut out = Image::filled(nw, nh, [0, 0, 0, 0]);
        for y in 0..nh {
            for x in 0..nw {
                let s = [
                    self.get(x * 2, y * 2),
                    self.get(x * 2 + 1, y * 2),
                    self.get(x * 2, y * 2 + 1),
                    self.get(x * 2 + 1, y * 2 + 1),
                ];
                let mut px = [0u8; 4];
                match mode {
                    MipFilter::Linear => {
                        for i in 0..4 {
                            px[i] = ((s[0][i] as u32
                                + s[1][i] as u32
                                + s[2][i] as u32
                                + s[3][i] as u32
                                + 2)
                                / 4) as u8;
                        }
                    }
                    MipFilter::Srgb => {
                        for i in 0..3 {
                            let lin: f32 = s
                                .iter()
                                .map(|p| srgb_to_linear(p[i] as f32 / 255.0))
                                .sum::<f32>()
                                / 4.0;
                            px[i] = (linear_to_srgb(lin) * 255.0).round().clamp(0.0, 255.0) as u8;
                        }
                        px[3] = ((s[0][3] as u32
                            + s[1][3] as u32
                            + s[2][3] as u32
                            + s[3][3] as u32
                            + 2)
                            / 4) as u8;
                    }
                    MipFilter::Normal => {
                        // Average the decoded vectors, then renormalize. Z is rebuilt
                        // from X and Y so two-channel sources work too.
                        let mut v = [0f32; 3];
                        for p in &s {
                            let nx = p[0] as f32 / 127.5 - 1.0;
                            let ny = p[1] as f32 / 127.5 - 1.0;
                            let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
                            v[0] += nx;
                            v[1] += ny;
                            v[2] += nz;
                        }
                        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
                        px[0] = ((v[0] / len + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                        px[1] = ((v[1] / len + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                        px[2] = ((v[2] / len + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                        px[3] = ((s[0][3] as u32
                            + s[1][3] as u32
                            + s[2][3] as u32
                            + s[3][3] as u32
                            + 2)
                            / 4) as u8;
                    }
                }
                out.set(x, y, px);
            }
        }
        out
    }
}

/// How to average pixels when building mip levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MipFilter {
    /// Plain average. Right for specular, gloss and other data maps.
    Linear,
    /// Average in linear light, store as sRGB. Right for diffuse and glow.
    Srgb,
    /// Average as unit vectors and renormalize. Right for tangent-space normals.
    Normal,
}

/// sRGB transfer function, encoded to linear. Input and output in 0..1.
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// sRGB transfer function, linear to encoded. Input and output in 0..1.
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// A parsed DDS file: header description plus the raw pixel payload.
#[derive(Debug, Clone)]
pub struct Dds {
    /// Header description.
    pub info: DdsInfo,
    /// Pixel payload (everything after the header or headers).
    pub data: Vec<u8>,
}

impl Dds {
    /// Parse a complete DDS file held in memory.
    pub fn parse(bytes: &[u8]) -> Result<Dds> {
        let info = parse_header(bytes)?;
        let data = bytes[info.data_offset..].to_vec();
        if let Some(need) = info.payload_size() {
            // Some exporters omit the tail of the mip chain; tolerate a short
            // payload as long as mip 0 of face 0 is present.
            let (_, top) = info.level_range(0, 0).unwrap_or((0, need));
            if data.len() < top {
                return Err(Error::invalid(format!(
                    "DDS payload is {} bytes, mip 0 alone needs {top}",
                    data.len()
                )));
            }
        }
        Ok(Dds { info, data })
    }

    /// Serialize back to a complete DDS file.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = build_header(&self.info)?;
        out.extend_from_slice(&self.data);
        Ok(out)
    }

    /// Decode one mip level of one face to RGBA8.
    ///
    /// Channel conventions for formats with fewer than four channels:
    /// BC4 and R8 fill R, G and B with the single channel and set A to 255;
    /// BC5 and RG8 fill R and G, set B to 0 and A to 255; A8 sets RGB to 0.
    pub fn decode(&self, face: u32, level: u32) -> Result<Image> {
        let (off, len) = self
            .info
            .level_range(face, level)
            .ok_or_else(|| Error::invalid(format!("no mip {level} / face {face} in this DDS")))?;
        if off + len > self.data.len() {
            return Err(Error::invalid(format!(
                "mip {level} needs bytes {off}..{} but payload is {}",
                off + len,
                self.data.len()
            )));
        }
        let (w, h) = self.info.level_dims(level);
        decode_level(self.info.format, w, h, &self.data[off..off + len])
    }

    /// Encode an RGBA8 image as a complete DDS file with a full mip chain.
    pub fn encode(image: &Image, format: Format, filter: MipFilter, mips: bool) -> Result<Vec<u8>> {
        let mut levels = vec![image.clone()];
        if mips {
            while levels
                .last()
                .map(|l| l.width > 1 || l.height > 1)
                .unwrap_or(false)
            {
                let next = levels.last().unwrap().downsample(filter);
                levels.push(next);
            }
        }
        let info = DdsInfo::new_2d(image.width, image.height, levels.len() as u32, format);
        let mut out = build_header(&info)?;
        for level in &levels {
            out.extend_from_slice(&encode_level(format, level)?);
        }
        Ok(out)
    }
}

fn decode_level(format: Format, w: u32, h: u32, src: &[u8]) -> Result<Image> {
    let (wu, hu) = (w as usize, h as usize);
    let mut out = vec![0u8; wu * hu * 4];
    if let Some(bb) = format.block_bytes() {
        let (bw, bh) = (wu.div_ceil(4), hu.div_ceil(4));
        if src.len() < bw * bh * bb {
            return Err(Error::invalid(
                "block data shorter than the mip level needs",
            ));
        }
        for by in 0..bh {
            for bx in 0..bw {
                let block = &src[(by * bw + bx) * bb..][..bb];
                let mut px = [0u8; 64];
                match format {
                    Format::Bc1 | Format::Bc1Srgb => bcdec_rs::bc1(block, &mut px, 16),
                    Format::Bc2 | Format::Bc2Srgb => bcdec_rs::bc2(block, &mut px, 16),
                    Format::Bc3 | Format::Bc3Srgb => bcdec_rs::bc3(block, &mut px, 16),
                    Format::Bc7 | Format::Bc7Srgb => bcdec_rs::bc7(block, &mut px, 16),
                    Format::Bc4 | Format::Bc4Snorm => {
                        let mut r = [0u8; 16];
                        bcdec_rs::bc4(block, &mut r, 4, format == Format::Bc4Snorm);
                        for i in 0..16 {
                            let v = if format == Format::Bc4Snorm {
                                snorm_to_unorm(r[i])
                            } else {
                                r[i]
                            };
                            px[i * 4..i * 4 + 4].copy_from_slice(&[v, v, v, 255]);
                        }
                    }
                    Format::Bc5 | Format::Bc5Snorm => {
                        let mut rg = [0u8; 32];
                        bcdec_rs::bc5(block, &mut rg, 8, format == Format::Bc5Snorm);
                        for i in 0..16 {
                            let (mut r, mut g) = (rg[i * 2], rg[i * 2 + 1]);
                            if format == Format::Bc5Snorm {
                                r = snorm_to_unorm(r);
                                g = snorm_to_unorm(g);
                            }
                            px[i * 4..i * 4 + 4].copy_from_slice(&[r, g, 0, 255]);
                        }
                    }
                    _ => {
                        return Err(Error::unsupported(format!(
                            "decoding {} to RGBA8",
                            format.name()
                        )));
                    }
                }
                for y in 0..4 {
                    let dy = by * 4 + y;
                    if dy >= hu {
                        break;
                    }
                    for x in 0..4 {
                        let dx = bx * 4 + x;
                        if dx >= wu {
                            break;
                        }
                        let s = (y * 4 + x) * 4;
                        let d = (dy * wu + dx) * 4;
                        out[d..d + 4].copy_from_slice(&px[s..s + 4]);
                    }
                }
            }
        }
    } else if let Some(pb) = format.pixel_bytes() {
        if src.len() < wu * hu * pb {
            return Err(Error::invalid(
                "pixel data shorter than the mip level needs",
            ));
        }
        for (i, p) in src.chunks_exact(pb).take(wu * hu).enumerate() {
            let rgba = match format {
                Format::Rgba8 | Format::Rgba8Srgb => [p[0], p[1], p[2], p[3]],
                Format::Bgra8 | Format::Bgra8Srgb => [p[2], p[1], p[0], p[3]],
                Format::Bgrx8 => [p[2], p[1], p[0], 255],
                Format::Bgr8 => [p[2], p[1], p[0], 255],
                Format::Rg8 => [p[0], p[1], 0, 255],
                Format::R8 => [p[0], p[0], p[0], 255],
                Format::A8 => [0, 0, 0, p[0]],
                _ => unreachable!("pixel_bytes covers only the formats above"),
            };
            out[i * 4..i * 4 + 4].copy_from_slice(&rgba);
        }
    } else {
        return Err(Error::unsupported(format!(
            "decoding {} to RGBA8",
            format.name()
        )));
    }
    Ok(Image {
        width: w,
        height: h,
        data: out,
    })
}

/// bcdec returns signed channels as the raw two's-complement byte. Map -127..127
/// onto 0..255 so every decoded image uses the same unsigned convention.
fn snorm_to_unorm(v: u8) -> u8 {
    let s = (v as i8).max(-127) as f32 / 127.0;
    ((s * 0.5 + 0.5) * 255.0).round() as u8
}

fn encode_level(format: Format, img: &Image) -> Result<Vec<u8>> {
    let (w, h) = (img.width as usize, img.height as usize);
    let tex = |f: texpresso::Format| -> Vec<u8> {
        let mut out = vec![0u8; f.compressed_size(w, h)];
        let params = texpresso::Params {
            algorithm: texpresso::Algorithm::ClusterFit,
            weights: texpresso::COLOUR_WEIGHTS_PERCEPTUAL,
            weigh_colour_by_alpha: false,
        };
        f.compress(&img.data, w, h, params, &mut out);
        out
    };
    Ok(match format {
        Format::Bc1 | Format::Bc1Srgb => tex(texpresso::Format::Bc1),
        Format::Bc2 | Format::Bc2Srgb => tex(texpresso::Format::Bc2),
        Format::Bc3 | Format::Bc3Srgb => tex(texpresso::Format::Bc3),
        Format::Bc4 => tex(texpresso::Format::Bc4),
        Format::Bc5 => tex(texpresso::Format::Bc5),
        Format::Rgba8 | Format::Rgba8Srgb => img.data.clone(),
        Format::Bgra8 | Format::Bgra8Srgb | Format::Bgrx8 => img
            .pixels()
            .flat_map(|p| [p[2], p[1], p[0], p[3]])
            .collect(),
        Format::Bgr8 => img.pixels().flat_map(|p| [p[2], p[1], p[0]]).collect(),
        Format::Rg8 => img.pixels().flat_map(|p| [p[0], p[1]]).collect(),
        Format::R8 => img.pixels().map(|p| p[0]).collect(),
        Format::A8 => img.pixels().map(|p| p[3]).collect(),
        other => {
            return Err(Error::unsupported(format!(
                "encoding to {} (supported: BC1, BC2, BC3, BC4, BC5 and uncompressed)",
                other.name()
            )));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: u32, h: u32) -> Image {
        Image::from_fn(w, h, |x, y| {
            [
                (x * 255 / w.max(2).saturating_sub(1)) as u8,
                (y * 255 / h.max(2).saturating_sub(1)) as u8,
                128,
                255,
            ]
        })
    }

    #[test]
    fn header_round_trip_legacy_and_dx10() {
        for (fmt, expect_dx10, expect_len) in [
            (Format::Bc1, false, 128),
            (Format::Bc3, false, 128),
            (Format::Bc5, false, 128),
            (Format::Bgra8, false, 128),
            (Format::Bc7, true, 148),
            (Format::Bc1Srgb, true, 148),
            (Format::Rg8, true, 148),
        ] {
            let info = DdsInfo::new_2d(256, 128, 9, fmt);
            let hdr = build_header(&info).unwrap();
            assert_eq!(hdr.len(), expect_len, "{fmt:?}");
            let back = parse_header(&hdr).unwrap();
            assert_eq!(back.format, fmt);
            assert_eq!((back.width, back.height, back.mip_count), (256, 128, 9));
            assert_eq!(back.dx10_header, expect_dx10);
            assert_eq!(back.data_offset, expect_len);
        }
    }

    #[test]
    fn cubemap_flag_survives_both_header_styles() {
        let mut info = DdsInfo::new_2d(64, 64, 7, Format::Bc1);
        info.cubemap = true;
        let back = parse_header(&build_header(&info).unwrap()).unwrap();
        assert!(back.cubemap);
        assert_eq!(back.face_count(), 6);
        info.format = Format::Bc7;
        let back = parse_header(&build_header(&info).unwrap()).unwrap();
        assert!(back.cubemap && back.dx10_header);
    }

    #[test]
    fn level_sizes_match_block_math() {
        // 4x4 BC1 is one 8-byte block; 1x1 still occupies a whole block.
        assert_eq!(Format::Bc1.level_size(4, 4), Some(8));
        assert_eq!(Format::Bc1.level_size(1, 1), Some(8));
        assert_eq!(Format::Bc3.level_size(5, 5), Some(64));
        assert_eq!(Format::Bgra8.level_size(3, 2), Some(24));
        let info = DdsInfo::new_2d(8, 8, 4, Format::Bc1);
        // 8x8=4 blocks, 4x4=1, 2x2=1, 1x1=1 => 7 blocks * 8 bytes
        assert_eq!(info.chain_size(), Some(56));
        assert_eq!(info.level_range(0, 1), Some((32, 8)));
        assert_eq!(info.level_range(0, 4), None);
    }

    #[test]
    fn uncompressed_round_trip_is_exact() {
        let img = gradient(7, 5);
        for fmt in [Format::Rgba8, Format::Bgra8] {
            let bytes = Dds::encode(&img, fmt, MipFilter::Linear, true).unwrap();
            let dds = Dds::parse(&bytes).unwrap();
            assert_eq!(dds.info.mip_count, 3); // 7x5 -> 3x2 -> 1x1
            assert_eq!(dds.decode(0, 0).unwrap(), img);
            assert_eq!(dds.decode(0, 2).unwrap().width, 1);
        }
    }

    #[test]
    fn bc_round_trip_is_close() {
        // A gentle gradient: BC1 fits each 4x4 block to a line in colour space,
        // so steep two-axis gradients legitimately lose more than this tolerance.
        let img = gradient(64, 64);
        for (fmt, channels, tol) in [
            (Format::Bc1, 3, 12),
            (Format::Bc3, 4, 12),
            (Format::Bc5, 2, 4),
            (Format::Bc4, 1, 4),
        ] {
            let bytes = Dds::encode(&img, fmt, MipFilter::Linear, false).unwrap();
            let back = Dds::parse(&bytes).unwrap().decode(0, 0).unwrap();
            for (a, b) in img.pixels().zip(back.pixels()) {
                for c in 0..channels {
                    let d = (a[c] as i32 - b[c] as i32).abs();
                    assert!(d <= tol, "{fmt:?} channel {c}: {} vs {}", a[c], b[c]);
                }
            }
        }
    }

    #[test]
    fn non_multiple_of_four_dimensions_decode() {
        let img = gradient(6, 10);
        let bytes = Dds::encode(&img, Format::Bc3, MipFilter::Linear, true).unwrap();
        let dds = Dds::parse(&bytes).unwrap();
        let back = dds.decode(0, 0).unwrap();
        assert_eq!((back.width, back.height), (6, 10));
        assert_eq!(dds.decode(0, 1).unwrap().width, 3);
    }

    #[test]
    fn normal_mip_filter_keeps_unit_length() {
        // A flat normal map must stay flat (128,128,255) at every level.
        let flat = Image::filled(8, 8, [128, 128, 255, 255]);
        let half = flat.downsample(MipFilter::Normal);
        for p in half.pixels() {
            assert!((p[0] as i32 - 128).abs() <= 1 && (p[1] as i32 - 128).abs() <= 1);
            assert!(p[2] >= 254);
        }
    }

    #[test]
    fn srgb_helpers_invert_each_other() {
        for i in 0..=255u32 {
            let c = i as f32 / 255.0;
            let back = linear_to_srgb(srgb_to_linear(c));
            assert!((back - c).abs() < 1e-4, "{i}");
        }
    }

    #[test]
    fn rejects_non_dds_and_truncated_payload() {
        assert!(matches!(parse_header(b"NOPE"), Err(Error::BadMagic { .. })));
        let img = gradient(8, 8);
        let mut bytes = Dds::encode(&img, Format::Bc1, MipFilter::Linear, false).unwrap();
        bytes.truncate(128 + 8);
        assert!(Dds::parse(&bytes).is_err());
    }

    #[test]
    fn resize_preserves_flat_colour() {
        let img = Image::filled(4, 4, [10, 20, 30, 40]);
        let big = img.resize(9, 7);
        assert!(big.pixels().all(|p| *p == [10, 20, 30, 40]));
    }
}
