//! Game path normalization.
//!
//! Bethesda games treat data paths case-insensitively with backslashes. Every
//! tool here compares paths in one canonical form: lowercase, forward slashes,
//! no leading slash, no leading `data/`.

/// Canonical form of a data path, e.g. `Textures\Foo\Bar_D.DDS` -> `textures/foo/bar_d.dds`.
pub fn normalize(path: &str) -> String {
    let mut s: String = path
        .trim()
        .chars()
        .map(|c| {
            if c == '\\' {
                '/'
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect();
    while s.contains("//") {
        s = s.replace("//", "/");
    }
    let mut t = s
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_string();
    if let Some(rest) = t.strip_prefix("data/") {
        t = rest.to_string();
    }
    t
}

/// Canonicalize a path stored inside a game file that is implicitly relative to
/// a root folder. Material and model references often omit the root
/// (`Architecture\Foo.nif` in a plugin means `meshes/architecture/foo.nif`).
pub fn under_root(path: &str, root: &str) -> String {
    let n = normalize(path);
    if n.is_empty() {
        return n;
    }
    let root = root.trim_end_matches('/');
    if n.starts_with(&format!("{root}/")) {
        n
    } else {
        format!("{root}/{n}")
    }
}

/// The extension of a path, lowercase, without the dot.
pub fn extension(path: &str) -> &str {
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
    match file.rfind('.') {
        Some(i) => &file[i + 1..],
        None => "",
    }
}

/// File stem (name without extension).
pub fn stem(path: &str) -> &str {
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
    match file.rfind('.') {
        Some(i) => &file[..i],
        None => file,
    }
}

/// Convert a canonical path to the backslash form games write into archives.
pub fn to_game(path: &str) -> String {
    normalize(path).replace('/', "\\")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_case_slashes_and_data_prefix() {
        assert_eq!(
            normalize("Data\\Textures\\Foo\\Bar_D.DDS"),
            "textures/foo/bar_d.dds"
        );
        assert_eq!(normalize("/meshes//a.nif"), "meshes/a.nif");
        assert_eq!(normalize("  Materials\\X.BGSM "), "materials/x.bgsm");
    }

    #[test]
    fn roots_relative_references() {
        assert_eq!(
            under_root("Architecture\\Foo.nif", "meshes"),
            "meshes/architecture/foo.nif"
        );
        assert_eq!(
            under_root("Meshes\\Architecture\\Foo.nif", "meshes"),
            "meshes/architecture/foo.nif"
        );
        assert_eq!(under_root("", "meshes"), "");
    }

    #[test]
    fn splits_names() {
        assert_eq!(extension("textures/a.b/c_d.DDS"), "DDS");
        assert_eq!(stem("textures/a.b/c_d.dds"), "c_d");
        assert_eq!(extension("noext"), "");
        assert_eq!(to_game("Textures/A.dds"), "textures\\a.dds");
    }
}
