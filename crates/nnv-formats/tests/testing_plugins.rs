//! Checks against real archives and plugins made by Bethesda's tools, from
//! the MIT-licensed LOOT test repository (github.com/Ortham/testing-plugins).
//! Clone it and set `NNV_TESTING_PLUGINS` to the clone to run these; they
//! skip otherwise. Nothing from it is committed here.
//!
//! The repository has no Fallout 3/NV files, but its Skyrim `.bsa` is the
//! same version 104 format, and Skyrim plugins share the record framing.

use nnv_formats::{ba2::Ba2, bsa::Bsa, dds, esp};
use std::path::PathBuf;

fn root() -> Option<PathBuf> {
    std::env::var_os("NNV_TESTING_PLUGINS").map(PathBuf::from)
}

fn license_text(root: &std::path::Path) -> Vec<u8> {
    std::fs::read(root.join("LICENSE")).unwrap()
}

fn same_text(a: &[u8], b: &[u8]) -> bool {
    let strip = |x: &[u8]| {
        x.iter()
            .copied()
            .filter(|&c| c != b'\r')
            .collect::<Vec<u8>>()
    };
    strip(a) == strip(b)
}

#[test]
fn real_ba2_general_and_texture_archives() {
    let Some(r) = root() else { return };
    let main = Ba2::open(r.join("Fallout 4/Data/Blank - Main.ba2")).unwrap();
    assert_eq!(main.entries().len(), 1);
    let lic = main.extract(0).unwrap();
    assert!(same_text(&lic, &license_text(&r)));

    let tex = Ba2::open(r.join("Fallout 4/Data/Blank - Textures.ba2")).unwrap();
    let out = tex.extract(0).unwrap();
    let orig = std::fs::read(r.join("Fallout 4/Data/Blank.dds")).unwrap();
    let (a, b) = (
        dds::Dds::parse(&out).unwrap(),
        dds::Dds::parse(&orig).unwrap(),
    );
    assert_eq!(
        (a.info.width, a.info.height, a.info.mip_count, a.info.format),
        (800, 600, 10, dds::Format::Bc1)
    );
    assert_eq!(
        a.data, b.data,
        "texture payload rebuilt from chunks must match the loose original"
    );
}

#[test]
fn real_bsa_versions_103_104_105() {
    let Some(r) = root() else { return };
    for (game, version) in [("Oblivion", 103), ("Skyrim", 104), ("SkyrimSE", 105)] {
        let a = Bsa::open(r.join(game).join("Data/Blank.bsa")).unwrap();
        assert_eq!(a.version, version);
        assert_eq!(a.entries().len(), 1, "{game}");
        assert!(
            same_text(&a.extract(0).unwrap(), &license_text(&r)),
            "{game}"
        );
    }
}

#[test]
fn real_plugins_parse() {
    let Some(r) = root() else { return };
    let p = esp::Plugin::parse(
        "Blank.esp",
        &std::fs::read(r.join("Fallout 4/Data/Blank.esp")).unwrap(),
    )
    .unwrap();
    assert_eq!(p.masters, vec!["fallout4.esm"]);
    for game in ["Skyrim", "SkyrimSE"] {
        let p = esp::Plugin::parse(
            "Blank.esm",
            &std::fs::read(r.join(game).join("Data/Blank.esm")).unwrap(),
        )
        .unwrap();
        assert!(p.is_master());
        // Counts cross-checked with an independent parser; one record is compressed.
        assert_eq!(p.record_counts.get("BPTD"), Some(&9), "{game}");
        assert_eq!(p.record_counts.get("CELL"), Some(&1), "{game}");
        let d = esp::Plugin::parse(
            "Blank - Different Master Dependent.esp",
            &std::fs::read(
                r.join(game)
                    .join("Data/Blank - Different Master Dependent.esp"),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(d.masters, vec!["blank - different.esm"]);
    }
}
