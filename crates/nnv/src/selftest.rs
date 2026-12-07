//! `nnv selftest`: run every reader against real game folders and report
//! what parses, what round-trips byte for byte and what fails. The readers
//! were built from format documentation and tested on synthetic files; this
//! is the check that they hold on the real data. Nothing is written except
//! the report.

use crate::vfs::{DataSource, Location};
use nnv_formats::bgsm::Material;
use nnv_formats::{collision, dds, esp, geometry, nif, shader};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

/// Outcome counts for one check.
#[derive(Default)]
struct Check {
    pass: usize,
    fail: usize,
    examples: Vec<String>,
    notes: BTreeMap<String, usize>,
}

impl Check {
    fn ok(&mut self) {
        self.pass += 1;
    }
    fn bad(&mut self, what: String) {
        self.fail += 1;
        if self.examples.len() < 8 {
            self.examples.push(what);
        }
    }
    fn note(&mut self, k: impl Into<String>) {
        *self.notes.entry(k.into()).or_insert(0) += 1;
    }
    fn merge(&mut self, o: Check) {
        self.pass += o.pass;
        self.fail += o.fail;
        for e in o.examples {
            if self.examples.len() < 8 {
                self.examples.push(e);
            }
        }
        for (k, v) in o.notes {
            *self.notes.entry(k).or_insert(0) += v;
        }
    }
}

/// Evenly spaced sample of up to `n` paths with one of the extensions.
fn pick<'a>(src: &'a DataSource, exts: &[&str], n: usize) -> Vec<&'a String> {
    let all: Vec<&String> = src
        .files
        .keys()
        .filter(|p| exts.iter().any(|e| p.ends_with(e)))
        .collect();
    if all.len() <= n {
        return all;
    }
    let step = all.len() as f64 / n as f64;
    (0..n).map(|i| all[(i as f64 * step) as usize]).collect()
}

fn where_from(src: &DataSource, p: &str) -> String {
    match src.files.get(p).map(|f| &f.location) {
        Some(Location::Archive { archive, .. }) => src.archives[*archive].0.clone(),
        _ => "loose".into(),
    }
}

type NifChecks = (Check, Check, Check, Check);

fn check_nifs(src: &DataSource, paths: &[&String]) -> NifChecks {
    let parts: Vec<NifChecks> = paths
        .par_iter()
        .map(|p| {
            let (mut parse, mut trip, mut shade, mut geo) = (
                Check::default(),
                Check::default(),
                Check::default(),
                Check::default(),
            );
            match src.read(p).and_then(|b| {
                let n = nif::Nif::parse(&b)?;
                Ok((n, b))
            }) {
                Ok((n, b)) => {
                    parse.ok();
                    let s = n.summary();
                    parse.note(format!("stream {} ({:?})", s.bs_version, s.game));
                    for w in s.warnings.iter().take(1) {
                        parse.note(format!(
                            "decode warning: {}",
                            w.split(':').next().unwrap_or(w)
                        ));
                    }
                    if n.to_bytes() == b {
                        trip.ok();
                    } else {
                        trip.bad(format!("{p} [{}]", where_from(src, p)));
                    }
                    if n.bs_version() == 130 {
                        for (i, r) in shader::fo4_shaders(&n) {
                            match r {
                                Ok(s) if s.shader_type <= 1 && s.trailing != 0 => {
                                    shade.bad(format!(
                                        "{p} block {i}: {} bytes left after type {} fields",
                                        s.trailing, s.shader_type
                                    ))
                                }
                                Ok(s) => {
                                    shade.ok();
                                    shade.note(if s.uses_material_file() {
                                        "uses material file"
                                    } else {
                                        "inline values"
                                    });
                                    shade.note(format!("shader type {}", s.shader_type));
                                }
                                Err(e) => shade.bad(format!("{p} block {i}: {e:#}")),
                            }
                        }
                        // Vertex data must decode and encode back unchanged,
                        // or nnv subdivide cannot be trusted with the mesh.
                        for (i, r) in geometry::shapes(&n) {
                            match r.and_then(|g| Ok((g.to_block()?, g))) {
                                Ok((bytes, g)) if bytes == n.blocks[i] => {
                                    geo.ok();
                                    geo.note(n.block_type(i).to_string());
                                    if g.is_skinned() {
                                        geo.note("skinned");
                                    }
                                    if g.attributes() & geometry::attr::FULL_PRECISION != 0 {
                                        geo.note("full precision");
                                    }
                                }
                                Ok(_) => {
                                    geo.bad(format!("{p} block {i}: written back differently"))
                                }
                                Err(e) => geo.bad(format!("{p} block {i}: {e:#}")),
                            }
                        }
                        // What nnv tangents would do with Bethesda's own
                        // frames: on game meshes nearly all should be "ok",
                        // which checks the tangent convention it assumes.
                        let mut copy = n.clone();
                        for r in crate::tangents::mesh(&mut copy, &Default::default()) {
                            geo.note(match r.result.as_str() {
                                "ok" => "tangents ok".to_string(),
                                "fixed" => "tangents would be rebuilt".to_string(),
                                other => format!(
                                    "tangents: {}",
                                    other.split(" (").next().unwrap_or(other)
                                ),
                            });
                        }
                        // Whether nnv apply could reuse this mesh's collision
                        // on a port that has none (Fallout 34's meshes are
                        // the originals it takes it from).
                        geo.note(match collision::take(&n) {
                            Ok(None) => "collision: none".to_string(),
                            Ok(Some(_)) => "collision: reusable".to_string(),
                            // One note per reason, not per offset or count.
                            Err(nnv_formats::Error::Invalid(e)) => {
                                if e.ends_with("collision objects") {
                                    "collision: several objects".to_string()
                                } else {
                                    format!("collision: {e}")
                                }
                            }
                            Err(_) => "collision: unreadable".to_string(),
                        });
                    }
                }
                Err(e) => parse.bad(format!("{p} [{}]: {e:#}", where_from(src, p))),
            }
            (parse, trip, shade, geo)
        })
        .collect();
    let (mut a, mut b, mut c, mut d) = (
        Check::default(),
        Check::default(),
        Check::default(),
        Check::default(),
    );
    for (x, y, z, w) in parts {
        a.merge(x);
        b.merge(y);
        c.merge(z);
        d.merge(w);
    }
    (a, b, c, d)
}

fn check_materials(src: &DataSource, paths: &[&String]) -> (Check, Check) {
    let parts: Vec<(Check, Check)> = paths
        .par_iter()
        .map(|p| {
            let (mut parse, mut trip) = (Check::default(), Check::default());
            match src.read(p).and_then(|b| {
                let m = Material::parse(&b)?;
                Ok((m, b))
            }) {
                Ok((m, b)) => {
                    parse.ok();
                    let kind = if matches!(m, Material::Bgsm(_)) {
                        "bgsm"
                    } else {
                        "bgem"
                    };
                    let json = nnv_formats::material_json::is_json(&b);
                    parse.note(if json {
                        format!("{kind} JSON")
                    } else {
                        format!("{kind} v{}", m.version())
                    });
                    // Lighting switches worth comparing between games.
                    if let Material::Bgsm(s) = &m {
                        if !s.receive_shadows {
                            parse.note("bgsm: receives no shadows");
                        }
                        if !s.specular_enabled || s.specular_mult == 0.0 {
                            parse.note("bgsm: specular off");
                        }
                    }
                    // JSON round trips through our JSON writer: same material back.
                    let same = if json {
                        nnv_formats::material_json::write(&m)
                            .and_then(|t| Material::parse(&t))
                            .is_ok_and(|again| again == m)
                    } else {
                        m.to_bytes() == b
                    };
                    if same {
                        trip.ok();
                    } else {
                        trip.bad(format!("{p} (v{})", m.version()));
                    }
                }
                Err(e) => parse.bad(format!("{p} [{}]: {e:#}", where_from(src, p))),
            }
            (parse, trip)
        })
        .collect();
    let (mut a, mut b) = (Check::default(), Check::default());
    for (x, y) in parts {
        a.merge(x);
        b.merge(y);
    }
    (a, b)
}

fn check_textures(src: &DataSource, paths: &[&String]) -> (Check, Check) {
    let parts: Vec<(Check, Check)> = paths
        .par_iter()
        .map(|p| {
            let (mut header, mut decode) = (Check::default(), Check::default());
            let bytes = match src.read(p) {
                Ok(b) => b,
                Err(e) => {
                    header.bad(format!("{p} [{}]: {e:#}", where_from(src, p)));
                    return (header, decode);
                }
            };
            match dds::Dds::parse(&bytes) {
                Ok(d) => {
                    // The payload must hold exactly the declared mip chain;
                    // for BA2 textures this checks the rebuilt header.
                    match d.info.payload_size() {
                        Some(n) if n == d.data.len() => header.ok(),
                        Some(n) => header.bad(format!(
                            "{p} [{}]: payload {} bytes, header implies {n} ({} {}x{} mips {})",
                            where_from(src, p),
                            d.data.len(),
                            d.info.format.name(),
                            d.info.width,
                            d.info.height,
                            d.info.mip_count
                        )),
                        None => {
                            header.ok();
                            header.note(format!("unsized format {}", d.info.format.name()));
                        }
                    }
                    header.note(d.info.format.name());
                    if d.info.cubemap {
                        header.note("cubemap");
                        return (header, decode);
                    }
                    let last = d.info.mip_count.max(1) - 1;
                    match d.decode(0, last) {
                        Ok(_) => decode.ok(),
                        Err(e) => {
                            if d.info.format.is_compressed()
                                || d.info.format.pixel_bytes().is_some()
                            {
                                decode.bad(format!("{p}: {} {e:#}", d.info.format.name()));
                            } else {
                                decode.note(format!("not decodable: {}", d.info.format.name()));
                            }
                        }
                    }
                }
                Err(e) => header.bad(format!("{p} [{}]: {e:#}", where_from(src, p))),
            }
            (header, decode)
        })
        .collect();
    let (mut a, mut b) = (Check::default(), Check::default());
    for (x, y) in parts {
        a.merge(x);
        b.merge(y);
    }
    (a, b)
}

fn section(out: &mut String, title: &str, c: &Check) {
    let verdict = if c.fail == 0 && c.pass > 0 {
        "PASS"
    } else if c.pass == 0 && c.fail == 0 {
        "n/a"
    } else {
        "FAIL"
    };
    let _ = writeln!(
        out,
        "- **{title}**: {verdict} ({} ok, {} failed)",
        c.pass, c.fail
    );
    if !c.notes.is_empty() {
        let mut v: Vec<_> = c.notes.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        let s: Vec<String> = v
            .iter()
            .take(12)
            .map(|(k, n)| format!("{k}: {n}"))
            .collect();
        let _ = writeln!(out, "  - seen: {}", s.join(", "));
    }
    for e in &c.examples {
        let _ = writeln!(out, "  - `{e}`");
    }
}

/// Run all checks on one game folder and append a Markdown section.
pub fn run_one(label: &str, data: &Path, per_type: usize, plugins: &[&str], out: &mut String) {
    let _ = writeln!(out, "\n## {label}: `{}`\n", data.display());
    let t = Instant::now();
    // Fallout 4's loose files are mods (see `DataSource::open_with`).
    let src = match DataSource::open_with(label, data, false, label == "fo4") {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(out, "- **open**: FAIL `{e:#}`");
            return;
        }
    };
    let mut archives = Check::default();
    for (name, _) in &src.archives {
        archives.ok();
        archives.note(if name.to_ascii_lowercase().ends_with(".ba2") {
            "ba2"
        } else {
            "bsa"
        });
    }
    for e in &src.errors {
        archives.bad(e.clone());
    }
    let _ = writeln!(
        out,
        "{} files indexed from {} archives {} in {:.1}s.\n",
        src.files.len(),
        src.archives.len(),
        if label == "fo4" {
            "and plugins (loose files are mods, so ignored)"
        } else {
            "plus loose files"
        },
        t.elapsed().as_secs_f32()
    );
    section(out, "archives open", &archives);

    let t = Instant::now();
    let nifs = pick(&src, &[".nif"], per_type);
    let (parse, trip, shade, geo) = check_nifs(&src, &nifs);
    section(out, &format!("NIF parse ({} sampled)", nifs.len()), &parse);
    section(out, "NIF byte-exact round trip", &trip);
    section(out, "FO4 lighting shader layout", &shade);
    section(out, "FO4 mesh vertex data round trip", &geo);

    let mats = pick(&src, &[".bgsm", ".bgem"], per_type);
    let (parse, trip) = check_materials(&src, &mats);
    section(
        out,
        &format!("material parse ({} sampled)", mats.len()),
        &parse,
    );
    section(out, "material byte-exact round trip", &trip);

    let texs = pick(&src, &[".dds"], per_type);
    let (header, decode) = check_textures(&src, &texs);
    section(
        out,
        &format!("DDS header and size ({} sampled)", texs.len()),
        &header,
    );
    section(out, "DDS decode (smallest mip)", &decode);
    let _ = writeln!(
        out,
        "\nAsset checks took {:.1}s.",
        t.elapsed().as_secs_f32()
    );

    for name in plugins {
        let p = data.join(name);
        if !p.is_file() {
            continue;
        }
        let t = Instant::now();
        let mut c = Check::default();
        match std::fs::read(&p)
            .map_err(anyhow::Error::from)
            .and_then(|b| Ok(esp::Plugin::parse(name, &b)?))
        {
            Ok(pl) => {
                c.ok();
                let placed: u64 = pl.placements.values().map(|&v| v as u64).sum();
                let refs = ["REFR", "ACHR", "ACRE"]
                    .iter()
                    .filter_map(|k| pl.record_counts.get(*k))
                    .sum::<u32>();
                c.note(format!("{} records with models", pl.objects.len()));
                c.note(format!("{placed} placements counted"));
                let combined: u64 = pl.precombined.values().map(|&v| v as u64).sum();
                c.note(format!(
                    "{} cells with precombined meshes holding {combined} placements",
                    pl.combined_cells
                ));
                if pl.bad_xcri > 0 {
                    c.bad(format!(
                        "{name}: {} cells with an unreadable precombined reference list",
                        pl.bad_xcri
                    ));
                }
                c.note(format!("{refs} REFR/ACHR/ACRE records"));
                c.note(format!("{} static collections", pl.collections.len()));
                c.note(format!("{} masters", pl.masters.len()));
                if pl.objects.is_empty() || placed == 0 {
                    c.bad(format!("{name}: no models or no placements found"));
                }
            }
            Err(e) => c.bad(format!("{name}: {e:#}")),
        }
        section(
            out,
            &format!("plugin {name} ({:.1}s)", t.elapsed().as_secs_f32()),
            &c,
        );
    }
}

/// Main plugin names per game, checked when present in the Data folder root.
pub fn default_plugins(label: &str) -> &'static [&'static str] {
    match label {
        "fo4" => &["Fallout4.esm"],
        "fo76" => &["SeventySix.esm"],
        "fnv" => &["FalloutNV.esm"],
        "fo3" => &["Fallout3.esm"],
        _ => &[],
    }
}
