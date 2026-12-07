//! Bounds-checked little-endian cursor over a byte slice, plus a matching writer.
//!
//! Every Bethesda format handled here is little-endian on PC. Reads never panic:
//! running off the end yields [`Error::UnexpectedEof`].

use crate::error::{Error, Result};

/// Little-endian reader over a borrowed buffer.
#[derive(Debug, Clone)]
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

macro_rules! read_num {
    ($name:ident, $ty:ty) => {
        /// Read one little-endian value and advance.
        pub fn $name(&mut self) -> Result<$ty> {
            const N: usize = std::mem::size_of::<$ty>();
            let b = self.bytes(N)?;
            let mut a = [0u8; N];
            a.copy_from_slice(b);
            Ok(<$ty>::from_le_bytes(a))
        }
    };
}

impl<'a> Reader<'a> {
    /// Wrap a buffer, starting at offset 0.
    pub fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    /// Current offset from the start of the buffer.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Total buffer length.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// True when the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Bytes left after the cursor.
    pub fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    /// Move the cursor to an absolute offset (may equal the length, not exceed it).
    pub fn seek(&mut self, pos: usize) -> Result<()> {
        if pos > self.buf.len() {
            return Err(Error::UnexpectedEof {
                at: pos,
                wanted: 0,
                available: 0,
            });
        }
        self.pos = pos;
        Ok(())
    }

    /// Advance the cursor by `n` bytes.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.bytes(n).map(|_| ())
    }

    /// Borrow the next `n` bytes and advance.
    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let available = self.remaining();
        if n > available {
            return Err(Error::UnexpectedEof {
                at: self.pos,
                wanted: n,
                available,
            });
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    /// Borrow everything after the cursor without advancing.
    pub fn rest(&self) -> &'a [u8] {
        &self.buf[self.pos.min(self.buf.len())..]
    }

    read_num!(u8, u8);
    read_num!(u16, u16);
    read_num!(u32, u32);
    read_num!(u64, u64);
    read_num!(i16, i16);
    read_num!(i32, i32);
    read_num!(f32, f32);

    /// Read a one-byte boolean (any non-zero value is true).
    pub fn bool8(&mut self) -> Result<bool> {
        Ok(self.u8()? != 0)
    }

    /// Read three consecutive floats.
    pub fn vec3(&mut self) -> Result<[f32; 3]> {
        Ok([self.f32()?, self.f32()?, self.f32()?])
    }

    /// Read a string with a `u32` byte-length prefix. Trailing NULs are dropped.
    ///
    /// `max` bounds the length so a corrupt prefix cannot trigger a huge allocation.
    pub fn sized_string_u32(&mut self, max: usize) -> Result<String> {
        let at = self.pos;
        let len = self.u32()? as usize;
        if len > max {
            return Err(Error::invalid(format!(
                "string length {len} at offset {at:#x} exceeds limit {max}"
            )));
        }
        Ok(lossy_trim(self.bytes(len)?))
    }

    /// Read a string with a `u16` byte-length prefix.
    pub fn sized_string_u16(&mut self) -> Result<String> {
        let len = self.u16()? as usize;
        Ok(lossy_trim(self.bytes(len)?))
    }

    /// Read a string with a `u8` byte-length prefix.
    pub fn sized_string_u8(&mut self) -> Result<String> {
        let len = self.u8()? as usize;
        Ok(lossy_trim(self.bytes(len)?))
    }

    /// Read a NUL-terminated string and consume the terminator.
    pub fn zstring(&mut self) -> Result<String> {
        let rest = self.rest();
        match rest.iter().position(|&b| b == 0) {
            Some(n) => {
                let s = lossy(&rest[..n]);
                self.pos += n + 1;
                Ok(s)
            }
            None => Err(Error::UnexpectedEof {
                at: self.pos,
                wanted: rest.len() + 1,
                available: rest.len(),
            }),
        }
    }
}

/// Decode bytes as Windows-1252-ish text. Game paths are ASCII in practice; any
/// high byte maps to the Unicode code point of the same value so nothing is lost.
pub fn lossy(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| b as char).collect()
}

/// [`lossy`] after removing trailing NUL bytes.
pub fn lossy_trim(bytes: &[u8]) -> String {
    let end = bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    lossy(&bytes[..end])
}

/// Encode text back to single bytes, the inverse of [`lossy`]. Code points above
/// 0xFF become `?`.
pub fn to_bytes(s: &str) -> Vec<u8> {
    s.chars()
        .map(|c| {
            if (c as u32) <= 0xFF {
                c as u32 as u8
            } else {
                b'?'
            }
        })
        .collect()
}

/// Growable little-endian writer.
#[derive(Debug, Default, Clone)]
pub struct Writer {
    buf: Vec<u8>,
}

macro_rules! write_num {
    ($name:ident, $ty:ty) => {
        /// Append one little-endian value.
        pub fn $name(&mut self, v: $ty) -> &mut Self {
            self.buf.extend_from_slice(&v.to_le_bytes());
            self
        }
    };
}

impl Writer {
    /// Empty writer.
    pub fn new() -> Self {
        Writer::default()
    }

    /// Bytes written so far.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// True when nothing has been written.
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Consume the writer and return its buffer.
    pub fn into_inner(self) -> Vec<u8> {
        self.buf
    }

    /// Append raw bytes.
    pub fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.buf.extend_from_slice(b);
        self
    }

    write_num!(u8, u8);
    write_num!(u16, u16);
    write_num!(u32, u32);
    write_num!(u64, u64);
    write_num!(i32, i32);
    write_num!(f32, f32);

    /// Append a one-byte boolean.
    pub fn bool8(&mut self, v: bool) -> &mut Self {
        self.u8(v as u8)
    }

    /// Append three floats.
    pub fn vec3(&mut self, v: [f32; 3]) -> &mut Self {
        self.f32(v[0]).f32(v[1]).f32(v[2])
    }

    /// Append a `u32`-prefixed string. With `nul` the terminator is written and counted.
    pub fn sized_string_u32(&mut self, s: &str, nul: bool) -> &mut Self {
        let b = to_bytes(s);
        self.u32((b.len() + nul as usize) as u32);
        self.bytes(&b);
        if nul {
            self.u8(0);
        }
        self
    }

    /// Overwrite 4 bytes at `at` with a little-endian `u32`.
    pub fn patch_u32(&mut self, at: usize, v: u32) {
        self.buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    /// Overwrite 8 bytes at `at` with a little-endian `u64`.
    pub fn patch_u64(&mut self, at: usize, v: u64) {
        self.buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_numbers_and_reports_eof() {
        let data = [1u8, 0, 0, 0, 0x34, 0x12, 0xFF];
        let mut r = Reader::new(&data);
        assert_eq!(r.u32().unwrap(), 1);
        assert_eq!(r.u16().unwrap(), 0x1234);
        assert_eq!(r.remaining(), 1);
        match r.u32() {
            Err(Error::UnexpectedEof {
                at,
                wanted,
                available,
            }) => {
                assert_eq!((at, wanted, available), (6, 4, 1));
            }
            other => panic!("expected eof, got {other:?}"),
        }
        // A failed read must not move the cursor.
        assert_eq!(r.u8().unwrap(), 0xFF);
    }

    #[test]
    fn string_helpers_round_trip() {
        let mut w = Writer::new();
        w.sized_string_u32("textures\\a_d.dds", true);
        let buf = w.into_inner();
        assert_eq!(buf.len(), 4 + 16 + 1);
        let mut r = Reader::new(&buf);
        assert_eq!(r.sized_string_u32(1024).unwrap(), "textures\\a_d.dds");
        assert_eq!(r.remaining(), 0);
    }

    #[test]
    fn oversized_string_is_rejected_not_allocated() {
        let data = [0xFF, 0xFF, 0xFF, 0x7F];
        let mut r = Reader::new(&data);
        assert!(matches!(r.sized_string_u32(4096), Err(Error::Invalid(_))));
    }

    #[test]
    fn zstring_requires_terminator() {
        let mut r = Reader::new(b"abc\0def");
        assert_eq!(r.zstring().unwrap(), "abc");
        assert!(r.zstring().is_err());
    }
}
