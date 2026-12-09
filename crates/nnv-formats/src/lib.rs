//! Readers and writers for the Bethesda file formats the New New Vegas tools
//! touch: `.ba2` and `.bsa` archives, `.dds` textures, `.bgsm`/`.bgem` material
//! files, `.nif` meshes and `.esm`/`.esp` plugins.
//!
//! Every parser is bounds-checked and returns [`Error`] instead of panicking on
//! malformed input. Layouts are taken from community documentation (NifTools
//! `nif.xml`, xEdit, ousnius' Material Editor, fo76utils, the `bsa` library);
//! each module names the source it follows.

#![warn(missing_docs)]

pub mod ba2;
pub mod bgsm;
pub mod bsa;
pub mod collision;
pub mod dds;
pub mod error;
pub mod esp;
#[doc(hidden)]
pub mod fixtures;
pub mod geometry;
pub mod material_json;
pub mod nif;
pub mod paths;
pub mod plugin_write;
pub mod reader;
pub mod shader;
pub mod source;
pub mod terrain;

pub use error::{Error, Result};
