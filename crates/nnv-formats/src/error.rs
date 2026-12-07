//! Error type shared by every format reader in this crate.

use std::io;

/// Result alias used across the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong while reading or writing a game file.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Underlying I/O failure.
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),

    /// The buffer ended before a field could be read.
    #[error(
        "unexpected end of data at offset {at:#x}: wanted {wanted} more byte(s), {available} available"
    )]
    UnexpectedEof {
        /// Offset at which the read was attempted.
        at: usize,
        /// Number of bytes the read needed.
        wanted: usize,
        /// Number of bytes that were left.
        available: usize,
    },

    /// The file does not start with the expected signature.
    #[error("bad magic: expected {expected}, found {found}")]
    BadMagic {
        /// Human readable expected signature.
        expected: &'static str,
        /// What was actually there.
        found: String,
    },

    /// The file is valid but uses a version or feature this crate does not handle.
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// The file contradicts its own format.
    #[error("invalid data: {0}")]
    Invalid(String),

    /// Decompression failed.
    #[error("decompression failed: {0}")]
    Decompress(String),

    /// A named entry does not exist in an archive.
    #[error("no such entry: {0}")]
    NotFound(String),
}

impl Error {
    /// Shorthand for [`Error::Invalid`].
    pub fn invalid(msg: impl Into<String>) -> Self {
        Error::Invalid(msg.into())
    }

    /// Shorthand for [`Error::Unsupported`].
    pub fn unsupported(msg: impl Into<String>) -> Self {
        Error::Unsupported(msg.into())
    }
}
