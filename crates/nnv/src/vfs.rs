//! A game Data folder seen the way the game sees it: loose files plus the
//! contents of every `.ba2`/`.bsa` inside it, with loose files winning.

use anyhow::{Context, Result, bail};
use nnv_formats::{ba2::Ba2, bsa::Bsa, paths};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Where one file's bytes live.
#[derive(Debug, Clone)]
pub enum Location {
    /// A loose file on disk.
    Loose(PathBuf),
    /// Entry `entry` of archive `archive` in [`DataSource::archives`].
    Archive { archive: usize, entry: usize },
}

/// An opened archive.
pub enum Archive {
    /// Fallout 4 / 76 archive.
    Ba2(Ba2),
    /// Fallout 3 / New Vegas archive.
    Bsa(Bsa),
}

impl Archive {
    fn extract(&self, entry: usize) -> nnv_formats::Result<Vec<u8>> {
        match self {
            Archive::Ba2(a) => a.extract(entry),
            Archive::Bsa(a) => a.extract(entry),
        }
    }
}

/// One indexed file.
#[derive(Debug, Clone)]
pub struct FileRef {
    /// Canonical path (`textures/foo/bar_d.dds`).
    pub path: String,
    /// Where it lives.
    pub location: Location,
    /// Size on disk or stored size in the archive.
    pub stored_size: u64,
    /// Archive file name, or empty for loose files.
    pub container: String,
}

/// A labelled data folder (or a single archive) and its index.
pub struct DataSource {
    /// Label used in reports: `fo34`, `fo4`, `fo76`, `fanmade:<id>`.
    pub label: String,
    /// Folder or archive path.
    pub root: PathBuf,
    /// Opened archives, in the order they were indexed.
    pub archives: Vec<(String, Archive)>,
    /// Canonical path to file.
    pub files: BTreeMap<String, FileRef>,
    /// Archives that failed to open, with the error.
    pub errors: Vec<String>,
}

impl DataSource {
    /// Index a Data folder, or a single `.ba2`/`.bsa` file. Archives are
    /// indexed in name order, later ones overriding earlier ones (a stand-in for
    /// plugin load order, which decides archive priority in game); loose files
    /// override every archive.
    ///
    /// `skip_plugins` drops `.esp/.esm/.esl` from the index; fan-made sources use
    /// it so their plugins are never picked up.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn open(label: &str, root: &Path, skip_plugins: bool) -> Result<DataSource> {
        Self::open_with(label, root, skip_plugins, false)
    }

    /// [`DataSource::open`] that can ignore loose files other than plugins.
    /// Fallout 4's own assets all ship in archives, while mod managers
    /// (Vortex deploys Fallout 34 this way) put mods there as loose files, so
    /// a reference "what Fallout 4 has" must not see them.
    pub fn open_with(
        label: &str,
        root: &Path,
        skip_plugins: bool,
        archives_only: bool,
    ) -> Result<DataSource> {
        let mut ds = DataSource {
            label: label.to_string(),
            root: root.to_path_buf(),
            archives: Vec::new(),
            files: BTreeMap::new(),
            errors: Vec::new(),
        };
        if root.is_file() {
            ds.add_archive(root)?;
            return Ok(ds);
        }
        if !root.is_dir() {
            bail!("{} is neither a folder nor an archive", root.display());
        }
        let mut archives = Vec::new();
        let mut loose = Vec::new();
        for entry in walkdir::WalkDir::new(root).follow_links(false) {
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    ds.errors.push(format!("walk: {e}"));
                    continue;
                }
            };
            if !entry.file_type().is_file() {
                continue;
            }
            let p = entry.path();
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let rel = p.strip_prefix(root).unwrap_or(p);
            let depth = rel.components().count();
            let plugin = matches!(ext.as_str(), "esp" | "esm" | "esl");
            if (ext == "ba2" || ext == "bsa") && depth == 1 {
                archives.push(p.to_path_buf());
            } else if archives_only && !(plugin && depth == 1) {
                continue;
            } else if !(skip_plugins && matches!(ext.as_str(), "esp" | "esm" | "esl")) {
                loose.push((
                    rel.to_string_lossy().to_string(),
                    p.to_path_buf(),
                    entry.metadata().map(|m| m.len()).unwrap_or(0),
                ));
            }
        }
        archives.sort_by_key(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase())
        });
        for a in archives {
            if let Err(e) = ds.add_archive(&a) {
                ds.errors.push(format!("{}: {e:#}", a.display()));
            }
        }
        for (rel, full, size) in loose {
            let path = paths::normalize(&rel);
            ds.files.insert(
                path.clone(),
                FileRef {
                    path,
                    location: Location::Loose(full),
                    stored_size: size,
                    container: String::new(),
                },
            );
        }
        Ok(ds)
    }

    fn add_archive(&mut self, path: &Path) -> Result<()> {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let idx = self.archives.len();
        let archive = match ext.as_str() {
            "ba2" => Archive::Ba2(
                Ba2::open(path).with_context(|| format!("opening {}", path.display()))?,
            ),
            "bsa" => Archive::Bsa(
                Bsa::open(path).with_context(|| format!("opening {}", path.display()))?,
            ),
            other => bail!("unknown archive type .{other}"),
        };
        match &archive {
            Archive::Ba2(a) => {
                for (i, e) in a.entries().iter().enumerate() {
                    let p = paths::normalize(&e.name);
                    self.files.insert(
                        p.clone(),
                        FileRef {
                            path: p,
                            location: Location::Archive {
                                archive: idx,
                                entry: i,
                            },
                            stored_size: e.stored_size(),
                            container: name.clone(),
                        },
                    );
                }
            }
            Archive::Bsa(a) => {
                for (i, e) in a.entries().iter().enumerate() {
                    let p = paths::normalize(&e.name);
                    self.files.insert(
                        p.clone(),
                        FileRef {
                            path: p,
                            location: Location::Archive {
                                archive: idx,
                                entry: i,
                            },
                            stored_size: e.size as u64,
                            container: name.clone(),
                        },
                    );
                }
            }
        }
        self.archives.push((name, archive));
        Ok(())
    }

    /// True when the canonical path exists in this source.
    pub fn contains(&self, path: &str) -> bool {
        self.files.contains_key(&paths::normalize(path))
    }

    /// Read a whole file.
    pub fn read(&self, path: &str) -> Result<Vec<u8>> {
        let f = self
            .files
            .get(&paths::normalize(path))
            .with_context(|| format!("{path} not found in {}", self.label))?;
        self.read_ref(f)
    }

    /// Read a file by its index entry.
    pub fn read_ref(&self, f: &FileRef) -> Result<Vec<u8>> {
        match &f.location {
            Location::Loose(p) => {
                std::fs::read(p).with_context(|| format!("reading {}", p.display()))
            }
            Location::Archive { archive, entry } => {
                let (name, a) = &self.archives[*archive];
                a.extract(*entry)
                    .with_context(|| format!("extracting {} from {name}", f.path))
            }
        }
    }

    /// Read just enough of a file to sniff its header. For DX10 archive textures
    /// this returns the synthesized DDS header without touching pixel data.
    pub fn read_prefix(&self, f: &FileRef, n: usize) -> Result<Vec<u8>> {
        match &f.location {
            Location::Loose(p) => {
                use std::io::Read;
                let mut buf = Vec::with_capacity(n);
                std::fs::File::open(p)?
                    .take(n as u64)
                    .read_to_end(&mut buf)?;
                Ok(buf)
            }
            Location::Archive { archive, entry } => match &self.archives[*archive].1 {
                Archive::Ba2(a) => Ok(a.read_prefix(*entry, n)?),
                Archive::Bsa(a) => {
                    let mut v = a.extract(*entry)?;
                    v.truncate(n);
                    Ok(v)
                }
            },
        }
    }
}

/// Write `root/rel` through a temporary file and a rename, so a crash or a
/// full disk never leaves a half-written file where the game or the next
/// step would read it.
pub fn write_atomic(root: &Path, rel: &str, bytes: &[u8]) -> Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let p = root.join(rel);
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    let name = p
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = p.with_file_name(format!(
        "{name}.nnv-tmp-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, &p).map_err(|e| {
        std::fs::remove_file(&tmp).ok();
        anyhow::Error::from(e).context(format!("writing {}", p.display()))
    })
}

/// Read `path` from the mod folder `out` when an earlier step (or an
/// earlier run) wrote it there, else from `src`. Steps that change Fallout
/// 34's files read this way, so their fixes stack instead of each one
/// starting again from the original. The flag is true for the mod copy.
pub fn read_mod_first(out: &Path, src: &DataSource, path: &str) -> Result<(Vec<u8>, bool)> {
    read_mod_first_older(out, src, path, None)
}

/// [`read_mod_first`], but a mod copy modified at or after `started` (one
/// this same run wrote, for a file several items share) is ignored, so
/// what each item sees does not depend on thread timing.
pub fn read_mod_first_older(
    out: &Path,
    src: &DataSource,
    path: &str,
    started: Option<std::time::SystemTime>,
) -> Result<(Vec<u8>, bool)> {
    let p = out.join(path);
    if let Some(t) = started
        && std::fs::metadata(&p)
            .and_then(|m| m.modified())
            .is_ok_and(|m| m >= t)
    {
        return Ok((src.read(path)?, false));
    }
    match std::fs::read(&p) {
        Ok(b) => Ok((b, true)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok((src.read(path)?, false)),
        Err(e) => Err(e).with_context(|| format!("reading {}", p.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime};

    #[test]
    fn archives_only_keeps_plugins_and_drops_loose_mods() {
        let root = crate::testutil::tempdir();
        std::fs::create_dir_all(root.join("materials")).unwrap();
        std::fs::write(root.join("materials/a.bgsm"), "{}").unwrap();
        std::fs::write(root.join("Fallout4.esm"), "x").unwrap();
        let all = DataSource::open_with("fo4", &root, false, false).unwrap();
        assert!(all.contains("materials/a.bgsm") && all.contains("fallout4.esm"));
        let base = DataSource::open_with("fo4", &root, false, true).unwrap();
        assert!(!base.contains("materials/a.bgsm"));
        assert!(base.contains("fallout4.esm"));
    }

    #[test]
    fn mod_copy_first_unless_this_run_wrote_it() {
        let root = crate::testutil::tempdir();
        let (data, out) = (root.join("data"), root.join("mod"));
        for (dir, body) in [(&data, "orig"), (&out, "mod")] {
            std::fs::create_dir_all(dir.join("textures")).unwrap();
            std::fs::write(dir.join("textures/a.dds"), body).unwrap();
        }
        let src = DataSource::open("t", &data, true).unwrap();
        let read = |started| {
            let (b, from_mod) =
                read_mod_first_older(&out, &src, "textures/a.dds", started).unwrap();
            (String::from_utf8(b).unwrap(), from_mod)
        };
        assert_eq!(read(None), ("mod".into(), true));
        // Written before this run started: used.
        let later = SystemTime::now() + Duration::from_secs(3600);
        assert_eq!(read(Some(later)), ("mod".into(), true));
        // Written at or after the run started: ignored.
        let earlier = SystemTime::now() - Duration::from_secs(3600);
        assert_eq!(read(Some(earlier)), ("orig".into(), false));
        // Not in the mod folder at all.
        std::fs::remove_file(out.join("textures/a.dds")).unwrap();
        assert_eq!(read(None), ("orig".into(), false));
    }
}
