//! End-to-end run of the `nnv` binary on small synthetic data folders: pack
//! archives, profile FO4, convert a FO76 material, retarget a mesh, inventory,
//! match and lightfix. No game files involved.

use nnv_formats::bgsm::{Bgsm, Material};
use nnv_formats::dds::{Dds, Format, Image, MipFilter};
use nnv_formats::fixtures;
use std::path::{Path, PathBuf};
use std::process::Command;

fn tmp() -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "nnv-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn put(root: &Path, rel: &str, bytes: &[u8]) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, bytes).unwrap();
}

fn nnv(args: &[&dyn AsRef<std::ffi::OsStr>]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_nnv"))
        .args(args)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "nnv {:?} failed:\n{err}",
        args.iter()
            .map(|a| a.as_ref().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
    );
    String::from_utf8(out.stdout).unwrap()
}

fn dds(img: &Image, f: Format, filter: MipFilter) -> Vec<u8> {
    Dds::encode(img, f, filter, true).unwrap()
}

#[test]
fn whole_pipeline_on_synthetic_data() {
    let dir = tmp();

    // --- A small "Fallout 4" Data folder, packed into two BA2s by nnv itself.
    let stage = dir.join("fo4-stage");
    for i in 0..6u8 {
        let mut m = Bgsm::new(2);
        m.diffuse_texture = format!("SetDressing\\MetalPanel{i}_d.dds");
        m.normal_texture = format!("SetDressing\\MetalPanel{i}_n.dds");
        m.smooth_spec_texture = format!("SetDressing\\MetalPanel{i}_s.dds");
        m.base.environment_mapping = true;
        m.envmap_texture = "Shared\\Cubemaps\\TestCube.dds".into();
        put(
            &stage,
            &format!("materials/setdressing/metalpanel{i}.bgsm"),
            &Material::Bgsm(Box::new(m)).to_bytes(),
        );
        let g = 70 + i * 10;
        put(
            &stage,
            &format!("textures/setdressing/metalpanel{i}_d.dds"),
            &dds(
                &Image::filled(64, 64, [g, g, g, 255]),
                Format::Bc1,
                MipFilter::Srgb,
            ),
        );
        put(
            &stage,
            &format!("textures/setdressing/metalpanel{i}_n.dds"),
            &dds(
                &Image::filled(64, 64, [128, 128, 255, 255]),
                Format::Bc5,
                MipFilter::Normal,
            ),
        );
        put(
            &stage,
            &format!("textures/setdressing/metalpanel{i}_s.dds"),
            &dds(
                &Image::filled(64, 64, [90 + i * 10, 110 + i * 10, 0, 255]),
                Format::Bc5,
                MipFilter::Linear,
            ),
        );
    }
    put(
        &stage,
        "meshes/setdressing/metalbarrel01.nif",
        &fixtures::fo4_mesh(),
    );
    let fo4 = dir.join("fo4");
    std::fs::create_dir_all(&fo4).unwrap();
    nnv(&[&"ba2", &"pack", &stage, &fo4.join("Fallout4 - Main.ba2")]);
    nnv(&[
        &"ba2",
        &"pack",
        &stage,
        &fo4.join("Fallout4 - Textures1.ba2"),
        &"--textures",
    ]);
    let listing = nnv(&[&"ba2", &"list", &fo4.join("Fallout4 - Textures1.ba2")]);
    assert_eq!(listing.lines().count(), 18, "{listing}");

    // Archive round trip: extracted textures decode to the same pixels.
    let x = dir.join("extracted");
    nnv(&[
        &"ba2",
        &"extract",
        &fo4.join("Fallout4 - Textures1.ba2"),
        &x,
        &"--filter",
        &"metalpanel3_s",
    ]);
    let a = Dds::parse(&std::fs::read(x.join("textures/setdressing/metalpanel3_s.dds")).unwrap())
        .unwrap();
    let b =
        Dds::parse(&std::fs::read(stage.join("textures/setdressing/metalpanel3_s.dds")).unwrap())
            .unwrap();
    assert_eq!(a.decode(0, 0).unwrap().data, b.decode(0, 0).unwrap().data);
    assert_eq!(a.info.mip_count, b.info.mip_count);

    // --- Profile from the archives.
    let prof = dir.join("profile.json");
    nnv(&[&"profile", &"--data", &fo4, &"--out", &prof]);
    let p: serde_json::Value = serde_json::from_slice(&std::fs::read(&prof).unwrap()).unwrap();
    assert_eq!(p["classes"]["metal"]["materials"], 6, "{p}");
    assert!(
        std::fs::read_to_string(prof.with_extension("md"))
            .unwrap()
            .contains("| metal | 6 |")
    );

    // --- A "Fallout 76" material with _l and _r maps.
    let fo76 = dir.join("fo76");
    let mut m = Bgsm::new(21);
    m.diffuse_texture = "SetDressing\\Barrels\\MetalBarrel_d.dds".into();
    m.normal_texture = "SetDressing\\Barrels\\MetalBarrel_n.dds".into();
    m.lighting_texture = "SetDressing\\Barrels\\MetalBarrel_l.dds".into();
    m.specular_texture = "SetDressing\\Barrels\\MetalBarrel_r.dds".into();
    put(
        &fo76,
        "materials/setdressing/barrels/metalbarrel.bgsm",
        &Material::Bgsm(Box::new(m)).to_bytes(),
    );
    put(
        &fo76,
        "textures/setdressing/barrels/metalbarrel_d.dds",
        &dds(
            &Image::filled(64, 64, [200, 190, 180, 255]),
            Format::Rgba8,
            MipFilter::Srgb,
        ),
    );
    put(
        &fo76,
        "textures/setdressing/barrels/metalbarrel_n.dds",
        &dds(
            &Image::filled(64, 64, [128, 128, 255, 255]),
            Format::Bc5,
            MipFilter::Normal,
        ),
    );
    put(
        &fo76,
        "textures/setdressing/barrels/metalbarrel_l.dds",
        &dds(
            &Image::filled(64, 64, [180, 255, 0, 255]),
            Format::Rgba8,
            MipFilter::Linear,
        ),
    );
    put(
        &fo76,
        "textures/setdressing/barrels/metalbarrel_r.dds",
        &dds(
            &Image::filled(64, 64, [230, 230, 230, 255]),
            Format::Rgba8,
            MipFilter::Linear,
        ),
    );
    let conv = dir.join("converted");
    nnv(&[
        &"convert76",
        &"--fo76",
        &fo76,
        &"--out",
        &conv,
        &"--filter",
        &"barrel",
        &"--profile",
        &prof,
    ]);
    let report = std::fs::read_to_string(conv.join("convert76-report.jsonl")).unwrap();
    assert_eq!(report.lines().count(), 1);
    let row: serde_json::Value = serde_json::from_str(report.lines().next().unwrap()).unwrap();
    assert!(row.get("error").is_none(), "{row}");
    let out_mat = conv.join("materials/nnv76/setdressing/barrels/metalbarrel.bgsm");
    let info: serde_json::Value =
        serde_json::from_str(&nnv(&[&"material", &"info", &out_mat])).unwrap();
    assert_eq!(info["Bgsm"]["base"]["version"], 2, "{info}");
    assert_eq!(
        info["Bgsm"]["smooth_spec_texture"],
        "nnv76\\setdressing\\barrels\\metalbarrel_s.dds"
    );
    // Profile says 100% of FO4 metal uses this cubemap.
    assert_eq!(
        info["Bgsm"]["envmap_texture"],
        "shared\\cubemaps\\testcube.dds"
    );
    for f in [
        "metalbarrel_d.dds",
        "metalbarrel_s.dds",
        "metalbarrel_n.dds",
    ] {
        assert!(
            conv.join("textures/nnv76/setdressing/barrels")
                .join(f)
                .is_file(),
            "{f}"
        );
    }

    // Material JSON round trip through from-json.
    let j = dir.join("m.json");
    std::fs::write(&j, serde_json::to_vec(&info).unwrap()).unwrap();
    nnv(&[&"material", &"from-json", &j, &dir.join("m.bgsm")]);
    assert_eq!(
        std::fs::read(dir.join("m.bgsm")).unwrap(),
        std::fs::read(&out_mat).unwrap()
    );

    // --- Retarget a FO4-format mesh at a converted material.
    put(&conv, "materials/nnv76/clutter/can01.bgsm", b"stand-in");
    let meshes_in = dir.join("meshes-in");
    put(&meshes_in, "clutter/can01.nif", &fixtures::fo4_mesh());
    let meshes_out = dir.join("meshes-out");
    nnv(&[
        &"nif",
        &"retarget",
        &meshes_in,
        &meshes_out,
        &"--converted",
        &conv,
    ]);
    let s: serde_json::Value = serde_json::from_str(&nnv(&[
        &"nif",
        &"info",
        &meshes_out.join("clutter/can01.nif"),
    ]))
    .unwrap();
    assert_eq!(
        s["materials"][0], "materials\\nnv76\\clutter\\can01.bgsm",
        "{s}"
    );
    // Textures that were not converted keep their old paths.
    assert_eq!(s["textures"][0], "textures\\clutter\\can01_d.dds");

    // --- Inventory of a "Fallout 34" folder with an FNV-era mesh.
    let fo34 = dir.join("fo34");
    put(
        &fo34,
        "meshes/fallout34/clutter/metalbarrel01.nif",
        &fixtures::fnv_mesh(),
    );
    put(
        &fo34,
        "textures/fallout34/clutter/barrel01_d.dds",
        &dds(
            &Image::filled(128, 128, [90, 80, 70, 255]),
            Format::Bc1,
            MipFilter::Srgb,
        ),
    );
    let inv = dir.join("inventory");
    nnv(&[
        &"inventory",
        &"--data",
        &fo34,
        &"--fallback",
        &fo4,
        &"--out",
        &inv,
    ]);
    let csv = std::fs::read_to_string(inv.join("inventory.csv")).unwrap();
    let line = csv
        .lines()
        .find(|l| l.starts_with("meshes/fallout34/clutter/metalbarrel01.nif"))
        .expect("mesh row");
    assert!(line.contains("stream_fo3_fnv"), "{line}");
    assert!(
        std::fs::read_to_string(inv.join("summary.md"))
            .unwrap()
            .contains("metalbarrel01")
    );

    // --- Upscale the inventory's low-res textures (bicubic: no AI here).
    let up = dir.join("upscaled");
    nnv(&[
        &"upscale",
        &"--data",
        &fo34,
        &"--list",
        &inv.join("inventory.csv"),
        &"--out",
        &up,
        &"--report",
        &dir.join("up.csv"),
    ]);
    let t =
        Dds::parse(&std::fs::read(up.join("textures/fallout34/clutter/barrel01_d.dds")).unwrap())
            .unwrap();
    assert_eq!((t.info.width, t.info.format), (256, Format::Bc1));
    // Running it again starts from the mod folder's copy and does not
    // upscale twice.
    nnv(&[
        &"upscale",
        &"--data",
        &fo34,
        &"--list",
        &inv.join("inventory.csv"),
        &"--out",
        &up,
        &"--report",
        &dir.join("up2.csv"),
    ]);
    let again = std::fs::read_to_string(dir.join("up2.csv")).unwrap();
    assert!(
        again.contains("already upscaled in the mod folder"),
        "{again}"
    );
    let t =
        Dds::parse(&std::fs::read(up.join("textures/fallout34/clutter/barrel01_d.dds")).unwrap())
            .unwrap();
    assert_eq!(t.info.width, 256);

    // --- Polygon increase on a FO4-format barrel; an FNV-era mesh is
    // reported, not touched. (Own folder, so the match below sees one mesh.)
    let fo34b = dir.join("fo34-sub");
    put(
        &fo34b,
        "meshes/fallout34/clutter/barrel02.nif",
        &fixtures::fo4_cylinder(12),
    );
    put(
        &fo34b,
        "meshes/fallout34/clutter/metalbarrel01.nif",
        &fixtures::fnv_mesh(),
    );
    let sub_list = dir.join("subdivide.txt");
    std::fs::write(
        &sub_list,
        "fallout34\\clutter\\barrel02.nif\nmeshes\\fallout34\\clutter\\metalbarrel01.nif\n",
    )
    .unwrap();
    let sub = dir.join("subdivided");
    let sub_report = dir.join("subdivide.csv");
    nnv(&[
        &"subdivide",
        &"--data",
        &fo34b,
        &"--list",
        &sub_list,
        &"--out",
        &sub,
        &"--report",
        &sub_report,
    ]);
    let n = nnv_formats::nif::Nif::parse(
        &std::fs::read(sub.join("meshes/fallout34/clutter/barrel02.nif")).unwrap(),
    )
    .unwrap();
    let s = nnv_formats::geometry::parse(&n, 1).unwrap();
    assert_eq!(s.triangles.len(), 48 * 4);
    let report = std::fs::read_to_string(&sub_report).unwrap();
    assert!(report.contains(",subdivided"), "{report}");
    assert!(report.contains("not a Fallout 4 mesh"), "{report}");
    assert!(
        !sub.join("meshes/fallout34/clutter/metalbarrel01.nif")
            .exists()
    );
    // A second run reads the mod folder's copy and leaves it alone.
    nnv(&[
        &"subdivide",
        &"--data",
        &fo34b,
        &"--list",
        &sub_list,
        &"--out",
        &sub,
        &"--report",
        &sub_report,
    ]);
    let report = std::fs::read_to_string(&sub_report).unwrap();
    assert!(
        report.contains("already subdivided in the mod folder"),
        "{report}"
    );
    let n = nnv_formats::nif::Nif::parse(
        &std::fs::read(sub.join("meshes/fallout34/clutter/barrel02.nif")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        nnv_formats::geometry::parse(&n, 1).unwrap().triangles.len(),
        48 * 4
    );

    // --- Tangent repair, on the same mod folder: it starts from the
    // subdivided copy (the fixture stores zero bitangents) and keeps it.
    let tan_report = dir.join("tangents.csv");
    nnv(&[
        &"tangents",
        &"--data",
        &fo34b,
        &"--out",
        &sub,
        &"--report",
        &tan_report,
    ]);
    let report = std::fs::read_to_string(&tan_report).unwrap();
    assert!(report.contains(",fixed"), "{report}");
    assert!(report.contains("not a Fallout 4 mesh"), "{report}");
    let bytes = std::fs::read(sub.join("meshes/fallout34/clutter/barrel02.nif")).unwrap();
    let n = nnv_formats::nif::Nif::parse(&bytes).unwrap();
    let s = nnv_formats::geometry::parse(&n, 1).unwrap();
    assert_eq!(s.triangles.len(), 48 * 4);
    for v in &s.vertices {
        let b = [s.bitangent_x(v), v.bitangent_y, v.bitangent_z];
        assert!(
            b.iter().map(|c| c * c).sum::<f32>() > 0.5,
            "bitangent {b:?}"
        );
    }
    nnv(&[
        &"tangents",
        &"--data",
        &fo34b,
        &"--out",
        &sub,
        &"--report",
        &tan_report,
    ]);
    let report = std::fs::read_to_string(&tan_report).unwrap();
    assert!(
        report.contains(",ok") && !report.contains(",fixed"),
        "{report}"
    );
    assert_eq!(
        std::fs::read(sub.join("meshes/fallout34/clutter/barrel02.nif")).unwrap(),
        bytes
    );

    // --- Test cell: the changed barrel next to Fallout 34's original. A
    // FO4 replacement for an FNV-format mesh is shown alone: Fallout 4
    // cannot show the original.
    put(
        &sub,
        "meshes/fallout34/clutter/metalbarrel01.nif",
        &fixtures::fo4_cylinder(8),
    );
    let cell = dir.join("testcell");
    nnv(&[
        &"testcell",
        &"--data",
        &fo34b,
        &"--mod",
        &sub,
        &"--out",
        &cell,
    ]);
    let esp = std::fs::read(cell.join("NNVTestCell.esp")).unwrap();
    let p = nnv_formats::esp::Plugin::parse("NNVTestCell.esp", &esp).unwrap();
    assert_eq!(p.record_counts.get("REFR"), Some(&3));
    let uses = nnv_formats::esp::model_placements(&[p]);
    assert!(
        uses.contains_key("meshes/fallout34/clutter/barrel02.nif"),
        "{uses:?}"
    );
    assert!(uses.contains_key("meshes/nnvtest/original/fallout34/clutter/barrel02.nif"));
    assert_eq!(
        std::fs::read(cell.join("meshes/nnvtest/original/fallout34/clutter/barrel02.nif")).unwrap(),
        fixtures::fo4_cylinder(12)
    );
    let index = std::fs::read_to_string(cell.join("nnvtest-index.csv")).unwrap();
    assert!(
        index.contains("meshes/fallout34/clutter/barrel02.nif"),
        "{index}"
    );
    // Subdividing kept the flat bottom where it was.
    assert!(index.contains(",0.0,"), "{index}");
    assert!(
        index.contains("original is not a Fallout 4 mesh"),
        "{index}"
    );
    assert!(
        !cell
            .join("meshes/nnvtest/original/fallout34/clutter/metalbarrel01.nif")
            .exists()
    );

    // --- Match it against FO4.
    let m = dir.join("match");
    nnv(&[&"match", &"--data", &fo34, &"--fo4", &fo4, &"--out", &m]);
    let csv = std::fs::read_to_string(m.join("matches.csv")).unwrap();
    let row = csv.lines().nth(1).unwrap();
    assert!(
        row.contains(",fo4,") && row.contains("meshes/setdressing/metalbarrel01.nif"),
        "{csv}"
    );
    assert_eq!(
        std::fs::read_to_string(m.join("review.jsonl"))
            .unwrap()
            .lines()
            .count(),
        1
    );

    // --- A language model's review answer overrules the proposal.
    let answers = dir.join("answers.jsonl");
    std::fs::write(
        &answers,
        r#"{"asset":"meshes/fallout34/clutter/metalbarrel01.nif","answer":"none","why":"test"}"#,
    )
    .unwrap();
    nnv(&[
        &"review",
        &"--matches",
        &m.join("matches.csv"),
        &"--answers",
        &answers,
    ]);
    let reviewed = std::fs::read_to_string(m.join("matches-reviewed.csv")).unwrap();
    let row = reviewed.lines().nth(1).unwrap();
    assert!(
        row.contains(",upscale,") && row.ends_with(",changed"),
        "{reviewed}"
    );

    // --- Extract by list from archives.
    let lst = dir.join("list.txt");
    std::fs::write(
        &lst,
        "materials/setdressing/metalpanel2.bgsm\ntextures/setdressing/metalpanel2_s.dds\n",
    )
    .unwrap();
    nnv(&[
        &"extract",
        &"--data",
        &fo4,
        &"--list",
        &lst,
        &"--out",
        &dir.join("ex"),
    ]);
    assert_eq!(
        std::fs::read(dir.join("ex/materials/setdressing/metalpanel2.bgsm")).unwrap(),
        std::fs::read(stage.join("materials/setdressing/metalpanel2.bgsm")).unwrap()
    );
    assert!(
        dir.join("ex/textures/setdressing/metalpanel2_s.dds")
            .is_file()
    );

    // --- Apply the accepted FO4 replacement at the Fallout 34 path.
    let modd = dir.join("mod");
    let rep = dir.join("apply.csv");
    nnv(&[
        &"apply",
        &"--matches",
        &m.join("matches.csv"),
        &"--fo4",
        &fo4,
        &"--fo34",
        &fo34,
        &"--out",
        &modd,
        &"--report",
        &rep,
    ]);
    assert_eq!(
        std::fs::read(modd.join("meshes/fallout34/clutter/metalbarrel01.nif")).unwrap(),
        fixtures::fo4_mesh()
    );
    assert!(std::fs::read_to_string(&rep).unwrap().contains(",written,"));

    // --- Lightfix over the FO4 materials themselves. With six samples the
    // darkest diffuse sits below its own p10, so it gets a diffuse scale;
    // that is a texture change, so no material file is written for it.
    let lf = dir.join("lightfix.jsonl");
    let fixed = dir.join("fixed");
    nnv(&[
        &"lightfix",
        &"--data",
        &fo4,
        &"--profile",
        &prof,
        &"--out",
        &lf,
        &"--apply",
        &fixed,
    ]);
    let lines: Vec<serde_json::Value> = std::fs::read_to_string(&lf)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 6);
    for l in &lines {
        assert!(l.get("error").is_none(), "{l}");
        let fix = &l["assessment"]["fix"];
        assert!(
            fix.get("specular_mult").is_none() && fix.get("smoothness").is_none(),
            "{l}"
        );
    }
    assert!(!fixed.join("materials").exists());
    nnv(&[
        &"lightfix",
        &"--data",
        &fo4,
        &"--profile",
        &prof,
        &"--out",
        &lf,
        &"--apply",
        &fixed,
        &"--rewrite-textures",
    ]);
    assert!(
        fixed
            .join("textures/setdressing/metalpanel0_d.dds")
            .is_file()
    );

    // --- Inline shader (no .bgsm) in a mesh: lightfix --meshes patches it.
    let inl = dir.join("inline");
    let mut n = nnv_formats::nif::Nif::parse(&fixtures::fo4_mesh()).unwrap();
    n.rewrite_strings(|s| {
        s.to_ascii_lowercase()
            .ends_with(".bgsm")
            .then(|| "Can01:Shader".to_string())
    });
    let mut slot = 0;
    n.rewrite_texture_sets(|_| {
        slot += 1;
        (slot == 8).then(|| "textures\\clutter\\can01_s.dds".to_string())
    })
    .unwrap();
    put(&inl, "meshes/clutter/can01.nif", &n.to_bytes());
    put(
        &inl,
        "textures/clutter/can01_d.dds",
        &dds(
            &Image::filled(64, 64, [100, 100, 100, 255]),
            Format::Bc1,
            MipFilter::Srgb,
        ),
    );
    put(
        &inl,
        "textures/clutter/can01_n.dds",
        &dds(
            &Image::filled(64, 64, [128, 128, 255, 255]),
            Format::Bc5,
            MipFilter::Normal,
        ),
    );
    put(
        &inl,
        "textures/clutter/can01_s.dds",
        &dds(
            &Image::filled(64, 64, [51, 160, 0, 255]),
            Format::Bc5,
            MipFilter::Linear,
        ),
    );
    let lfm = dir.join("lightfix-meshes.jsonl");
    let patched = dir.join("patched");
    nnv(&[
        &"lightfix",
        &"--meshes",
        &"--data",
        &inl,
        &"--profile",
        &prof,
        &"--out",
        &lfm,
        &"--apply",
        &patched,
    ]);
    let row: serde_json::Value = serde_json::from_str(
        std::fs::read_to_string(&lfm)
            .unwrap()
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(row["patched"], true, "{row}");
    let after: serde_json::Value = serde_json::from_str(&nnv(&[
        &"nif",
        &"info",
        &patched.join("meshes/clutter/can01.nif"),
    ]))
    .unwrap();
    assert_eq!(after["blocks"], 4, "{after}");
    let inv2 = dir.join("inventory2");
    nnv(&[&"inventory", &"--data", &inl, &"--out", &inv2]);
    assert!(
        std::fs::read_to_string(inv2.join("inventory.csv"))
            .unwrap()
            .contains("inline_shader:1")
    );

    // --- Selftest over the synthetic FO4 folder.
    let st = dir.join("selftest.md");
    nnv(&[&"selftest", &"--fo4", &fo4, &"--out", &st]);
    let r = std::fs::read_to_string(&st).unwrap();
    for line in [
        "**archives open**: PASS (2 ok",
        "**NIF byte-exact round trip**: PASS",
        "**material byte-exact round trip**: PASS (6 ok",
        "**DDS header and size (18 sampled)**: PASS",
    ] {
        assert!(r.contains(line), "missing {line:?} in\n{r}");
    }
}
