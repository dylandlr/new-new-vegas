//! Asset inventory: every mesh, texture and material in a data source, what it
//! references, how often it is placed in the world, what looks wrong with it,
//! and a priority score that ranks what to fix first.

use crate::classify::{self, Kind};
use crate::vfs::{DataSource, FileRef};
use nnv_formats::{bgsm::Material, dds, esp, nif, paths};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

/// Tunables for issue detection.
#[derive(Debug, Clone)]
pub struct Options {
    /// Textures whose larger side is at or below this are flagged `low_res`.
    pub low_res: u32,
    /// Meshes larger than `low_poly_size` units with fewer triangles than this are flagged `low_poly`.
    pub low_poly_tris: u64,
    /// See `low_poly_tris`.
    pub low_poly_size: f32,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            low_res: 512,
            low_poly_tris: 300,
            low_poly_size: 100.0,
        }
    }
}

/// One inventoried file.
#[derive(Debug, Clone, Serialize)]
pub struct Asset {
    /// Canonical path.
    pub path: String,
    /// Source label.
    pub source: String,
    /// Archive name, empty when loose.
    pub container: String,
    /// Asset kind.
    pub kind: Kind,
    /// World category from folder names.
    pub category: &'static str,
    /// Stored size in bytes.
    pub bytes: u64,
    /// Surface material guess.
    pub material_class: &'static str,
    /// Confidence of the guess, 0..1.
    pub material_confidence: f32,
    /// Texture map role.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub texture_role: Option<&'static str>,
    /// Texture dimensions and format.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub texture: Option<TextureFacts>,
    /// Mesh facts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mesh: Option<MeshFacts>,
    /// Material facts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub material: Option<MaterialFacts>,
    /// World placements (meshes directly; materials and textures through the meshes that use them).
    pub placements: u64,
    /// Editor IDs of records using this mesh.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub editor_ids: Vec<String>,
    /// Problems found.
    pub issues: Vec<String>,
    /// Higher means fix sooner.
    pub priority: f64,
}

/// What a DDS header says.
#[derive(Debug, Clone, Serialize)]
pub struct TextureFacts {
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
    /// Format name.
    pub format: String,
    /// Mip count.
    pub mips: u32,
    /// Cubemap flag.
    pub cubemap: bool,
}

/// What a mesh contains.
#[derive(Debug, Clone, Serialize)]
pub struct MeshFacts {
    /// Game the mesh was written for.
    pub game: nif::Game,
    /// Shape count.
    pub shapes: u32,
    /// Vertex count.
    pub vertices: u64,
    /// Triangle count.
    pub triangles: u64,
    /// Largest bounds extent in game units.
    pub size: Option<f32>,
    /// Has collision.
    pub collision: bool,
    /// Has skinning.
    pub skinned: bool,
    /// Textures referenced (canonical).
    pub textures: Vec<String>,
    /// Materials referenced (canonical).
    pub materials: Vec<String>,
}

/// What a material file says.
#[derive(Debug, Clone, Serialize)]
pub struct MaterialFacts {
    /// File version.
    pub version: u32,
    /// `bgsm` or `bgem`.
    pub kind: &'static str,
    /// Texture slots (canonical paths).
    pub textures: Vec<(String, String)>,
    /// Smoothness multiplier (bgsm only).
    pub smoothness: Option<f32>,
    /// Specular multiplier (bgsm only).
    pub specular_mult: Option<f32>,
}

/// Folder of generated precombined geometry; not inventoried as assets.
const PRECOMBINED: &str = "meshes/precombined/";

/// Number of precombined mesh files in a data source.
pub fn precombined_files(source: &DataSource) -> usize {
    source
        .files
        .keys()
        .filter(|p| p.starts_with(PRECOMBINED))
        .count()
}

/// Build the inventory for `source`. `fallbacks` are searched when checking
/// whether referenced files exist (normally the base game). `plugins` give
/// placement counts.
pub fn build(
    source: &DataSource,
    fallbacks: &[&DataSource],
    plugins: &[esp::Plugin],
    opts: &Options,
) -> Vec<Asset> {
    let uses = esp::model_placements(plugins);
    let files: Vec<&FileRef> = source
        .files
        .values()
        .filter(|f| {
            matches!(
                classify::kind(&f.path),
                Kind::Mesh | Kind::Texture | Kind::Material | Kind::Lod
            ) && !f.path.starts_with(PRECOMBINED)
        })
        .collect();

    let mut assets: Vec<Asset> = files.par_iter().map(|f| inspect(source, f, opts)).collect();

    // Placements: meshes from plugins, then pushed down to materials and textures.
    let mut tex_use: HashMap<String, u64> = HashMap::new();
    let mut mat_use: HashMap<String, u64> = HashMap::new();
    for a in assets.iter_mut() {
        if let Some(u) = uses.get(&a.path) {
            a.placements = u.placements;
            a.editor_ids = u.editor_ids.clone();
            if u.precombined > 0 {
                a.issues.push(format!("precombined:{}", u.precombined));
            }
        }
        if let Some(m) = &a.mesh {
            for t in &m.textures {
                *tex_use.entry(t.clone()).or_insert(0) += a.placements;
            }
            for mt in &m.materials {
                *mat_use.entry(mt.clone()).or_insert(0) += a.placements;
            }
        }
    }
    for a in assets.iter_mut() {
        if a.kind == Kind::Material {
            a.placements = mat_use.get(&a.path).copied().unwrap_or(0);
        }
    }
    let mat_placements: HashMap<String, u64> = assets
        .iter()
        .filter(|a| a.kind == Kind::Material)
        .map(|a| (a.path.clone(), a.placements))
        .collect();
    for a in assets.iter() {
        if let Some(m) = &a.material {
            let p = mat_placements.get(&a.path).copied().unwrap_or(0);
            for (_, t) in &m.textures {
                *tex_use.entry(t.clone()).or_insert(0) += p;
            }
        }
    }
    for a in assets.iter_mut() {
        if a.kind == Kind::Texture {
            a.placements = tex_use.get(&a.path).copied().unwrap_or(0);
        }
    }

    // Missing references.
    let exists =
        |p: &str| source.files.contains_key(p) || fallbacks.iter().any(|s| s.files.contains_key(p));
    for a in assets.iter_mut() {
        let mut missing = Vec::new();
        if let Some(m) = &a.mesh {
            missing.extend(
                m.textures
                    .iter()
                    .filter(|t| !is_engine_default(t) && !exists(t))
                    .map(|t| format!("missing_texture:{t}")),
            );
            missing.extend(
                m.materials
                    .iter()
                    .filter(|t| !exists(t))
                    .map(|t| format!("missing_material:{t}")),
            );
        }
        if let Some(m) = &a.material {
            missing.extend(
                m.textures
                    .iter()
                    .filter(|(_, t)| !is_engine_default(t) && !exists(t))
                    .map(|(_, t)| format!("missing_texture:{t}")),
            );
        }
        a.issues.extend(missing);
    }
    for a in assets.iter_mut() {
        a.priority = priority(a);
    }
    assets.sort_by(|a, b| {
        b.priority
            .total_cmp(&a.priority)
            .then_with(|| a.path.cmp(&b.path))
    });
    assets
}

/// Textures the engine supplies when a path is a placeholder.
fn is_engine_default(p: &str) -> bool {
    p.is_empty()
        || p.starts_with("textures/shared/") && (p.contains("default") || p.contains("flat_n"))
}

fn inspect(source: &DataSource, f: &FileRef, opts: &Options) -> Asset {
    let kind = classify::kind(&f.path);
    let (class, conf) = classify::material_class(&f.path);
    let mut a = Asset {
        path: f.path.clone(),
        source: source.label.clone(),
        container: f.container.clone(),
        kind,
        category: classify::category(&f.path),
        bytes: f.stored_size,
        material_class: class,
        material_confidence: conf,
        texture_role: None,
        texture: None,
        mesh: None,
        material: None,
        placements: 0,
        editor_ids: Vec::new(),
        issues: Vec::new(),
        priority: 0.0,
    };
    let ext = paths::extension(&f.path).to_ascii_lowercase();
    match ext.as_str() {
        "dds" => {
            a.texture_role = Some(classify::texture_role(&f.path));
            match source
                .read_prefix(f, 148)
                .and_then(|b| Ok(dds::parse_header(&b)?))
            {
                Ok(info) => {
                    let role = a.texture_role.unwrap_or("diffuse");
                    if info.width.max(info.height) <= opts.low_res
                        && !info.cubemap
                        && kind != Kind::Lod
                    {
                        a.issues.push("low_res".into());
                    }
                    if info.mip_count <= 1 && info.width.max(info.height) > 64 {
                        a.issues.push("no_mips".into());
                    }
                    if !info.format.is_compressed() {
                        a.issues.push("uncompressed".into());
                    }
                    if role == "normal"
                        && !matches!(
                            info.format,
                            dds::Format::Bc5 | dds::Format::Bc5Snorm | dds::Format::Bc7
                        )
                    {
                        a.issues
                            .push(format!("normal_format:{}", info.format.name()));
                    }
                    a.texture = Some(TextureFacts {
                        width: info.width,
                        height: info.height,
                        format: info.format.name(),
                        mips: info.mip_count,
                        cubemap: info.cubemap,
                    });
                }
                Err(e) => a.issues.push(format!("unreadable:{e}")),
            }
        }
        "nif" => match source.read_ref(f).and_then(|b| Ok(nif::Nif::parse(&b)?)) {
            Ok(n) => {
                let s = n.summary();
                match s.game {
                    nif::Game::Fo4 => {}
                    nif::Game::Fo3Fnv => a.issues.push("stream_fo3_fnv".into()),
                    nif::Game::Fo76 => a.issues.push("stream_fo76".into()),
                    _ => a.issues.push(format!("stream_{}", s.bs_version)),
                }
                for w in &s.warnings {
                    a.issues.push(format!("decode:{w}"));
                }
                if s.game == nif::Game::Fo4 && n.bs_version() == 130 {
                    // Shaders without a material file carry their own lighting
                    // values; `nnv lightfix --meshes` checks those.
                    let inline = nnv_formats::shader::fo4_shaders(&n)
                        .iter()
                        .filter(|(_, r)| r.as_ref().is_ok_and(|sh| !sh.uses_material_file()))
                        .count();
                    if inline > 0 {
                        a.issues.push(format!("inline_shader:{inline}"));
                    }
                }
                let size = s.size();
                if kind == Kind::Mesh
                    && !s.skinned
                    && size.is_some_and(|sz| sz > opts.low_poly_size)
                    && s.triangles > 0
                    && s.triangles < opts.low_poly_tris
                {
                    a.issues.push("low_poly".into());
                }
                a.mesh = Some(MeshFacts {
                    game: s.game,
                    shapes: s.shapes,
                    vertices: s.vertices,
                    triangles: s.triangles,
                    size,
                    collision: s.has_collision,
                    skinned: s.skinned,
                    textures: s
                        .textures
                        .iter()
                        .map(|t| paths::under_root(t, "textures"))
                        .collect(),
                    materials: s
                        .materials
                        .iter()
                        .map(|m| paths::under_root(m, "materials"))
                        .collect(),
                });
            }
            Err(e) => a.issues.push(format!("unreadable:{e}")),
        },
        "bgsm" | "bgem" => match source.read_ref(f).and_then(|b| Ok(Material::parse(&b)?)) {
            Ok(m) => {
                if m.version() != 2 {
                    a.issues.push(format!("material_version:{}", m.version()));
                }
                let (smoothness, specular_mult, mk) = match &m {
                    Material::Bgsm(b) => (Some(b.smoothness), Some(b.specular_mult), "bgsm"),
                    Material::Bgem(_) => (None, None, "bgem"),
                };
                a.material = Some(MaterialFacts {
                    version: m.version(),
                    kind: mk,
                    textures: m
                        .textures()
                        .into_iter()
                        .map(|(s, t)| (s.to_string(), paths::under_root(t, "textures")))
                        .collect(),
                    smoothness,
                    specular_mult,
                });
            }
            Err(e) => a.issues.push(format!("unreadable:{e}")),
        },
        _ => {}
    }
    a
}

fn issue_weight(issue: &str) -> f64 {
    let key = issue.split(':').next().unwrap_or(issue);
    match key {
        "stream_fo3_fnv" | "stream_fo76" => 5.0,
        "missing_texture" | "missing_material" => 3.0,
        "unreadable" => 3.0,
        "low_res" => 2.0,
        "low_poly" => 1.0,
        "material_version" => 2.0,
        "no_mips" | "uncompressed" => 1.0,
        "normal_format" => 0.5,
        "inline_shader" => 1.0,
        // Not a flaw of the asset: a warning that replacements won't show.
        "precombined" => 0.0,
        _ => 0.5,
    }
}

/// Visibility (how often it is placed) times how much is wrong with it.
pub fn priority(a: &Asset) -> f64 {
    let wrong: f64 = a.issues.iter().map(|i| issue_weight(i)).sum();
    let seen = 1.0 + (1.0 + a.placements as f64).ln();
    let kind = match a.kind {
        Kind::Mesh => 1.0,
        Kind::Texture => match a.texture_role {
            Some("diffuse") => 1.0,
            Some("normal") | Some("specular") => 0.7,
            _ => 0.4,
        },
        Kind::Material => 0.8,
        _ => 0.3,
    };
    seen * wrong * kind
}

/// Counts for the markdown summary.
#[derive(Debug, Default, Serialize)]
pub struct Totals {
    /// Assets per kind.
    pub by_kind: BTreeMap<String, usize>,
    /// Assets per category.
    pub by_category: BTreeMap<String, usize>,
    /// Assets per issue type.
    pub by_issue: BTreeMap<String, usize>,
    /// Meshes per game stream.
    pub mesh_games: BTreeMap<String, usize>,
    /// Texture count per max-side bucket.
    pub texture_sizes: BTreeMap<u32, usize>,
}

/// Tally an inventory.
pub fn totals(assets: &[Asset]) -> Totals {
    let mut t = Totals::default();
    for a in assets {
        *t.by_kind
            .entry(format!("{:?}", a.kind).to_lowercase())
            .or_insert(0) += 1;
        *t.by_category.entry(a.category.to_string()).or_insert(0) += 1;
        for i in &a.issues {
            *t.by_issue
                .entry(i.split(':').next().unwrap_or(i).to_string())
                .or_insert(0) += 1;
        }
        if let Some(m) = &a.mesh {
            *t.mesh_games.entry(format!("{:?}", m.game)).or_insert(0) += 1;
        }
        if let Some(tx) = &a.texture {
            *t.texture_sizes
                .entry(tx.width.max(tx.height).next_power_of_two())
                .or_insert(0) += 1;
        }
    }
    t
}

/// Render a short markdown report. `precombined_files` is the number of
/// files under `meshes/precombined/` (see [`precombined_files`]).
pub fn report_markdown(
    label: &str,
    assets: &[Asset],
    top: usize,
    precombined_files: usize,
) -> String {
    let t = totals(assets);
    let mut s = format!("# Inventory: {label}\n\n{} assets.\n\n", assets.len());
    let hidden: Vec<&Asset> = assets
        .iter()
        .filter(|a| a.issues.iter().any(|i| i.starts_with("precombined:")))
        .collect();
    if precombined_files > 0 || !hidden.is_empty() {
        let placements: u64 = hidden
            .iter()
            .flat_map(|a| &a.issues)
            .filter_map(|i| i.strip_prefix("precombined:")?.parse::<u64>().ok())
            .sum();
        s += &format!(
            "## Precombined meshes\n\n{precombined_files} precombined mesh files in this data. \
             {} meshes have {placements} placements inside precombined meshes (issue \
             `precombined:<n>`). Fallout 4 draws those placements from the precombined \
             files, so a replaced or subdivided mesh does not show there until the \
             precombines are rebuilt. Only cells and references in the same plugin are \
             matched.\n\n",
            hidden.len()
        );
    }
    let table = |title: &str, m: &BTreeMap<String, usize>| {
        let mut out = format!("## {title}\n\n| | count |\n|---|---:|\n");
        for (k, v) in m {
            out += &format!("| {k} | {v} |\n");
        }
        out + "\n"
    };
    s += &table("By kind", &t.by_kind);
    s += &table("By category", &t.by_category);
    s += &table("Issues", &t.by_issue);
    s += &table("Mesh streams", &t.mesh_games);
    s += "## Texture sizes (largest side, rounded up to a power of two)\n\n| px | count |\n|---:|---:|\n";
    for (k, v) in &t.texture_sizes {
        s += &format!("| {k} | {v} |\n");
    }
    s += &format!(
        "\n## Top {top} by priority\n\n| priority | placements | path | issues |\n|---:|---:|---|---|\n"
    );
    for a in assets.iter().take(top) {
        s += &format!(
            "| {:.1} | {} | `{}` | {} |\n",
            a.priority,
            a.placements,
            a.path,
            a.issues.join(", ")
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{nnv_formats_test, tempdir};
    use std::path::Path;

    fn write(root: &Path, rel: &str, bytes: &[u8]) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    }

    #[test]
    fn inventories_loose_and_archived_assets_with_placements() {
        let dir = tempdir();
        let root = dir.as_path();
        // Loose low-res diffuse and a mesh from the FNV era (not converted).
        let img = dds::Image::filled(256, 256, [128, 100, 80, 255]);
        write(
            root,
            "Textures/Fallout34/Clutter/Barrel01_d.dds",
            &dds::Dds::encode(&img, dds::Format::Bc1, dds::MipFilter::Srgb, true).unwrap(),
        );
        write(
            root,
            "Meshes/Fallout34/Clutter/Barrel01.nif",
            &nnv_formats_test::fnv_mesh_referencing("textures\\fallout34\\clutter\\barrel01_d.dds"),
        );
        // A material in an archive pointing at a texture nobody ships.
        let mut m = nnv_formats::bgsm::Bgsm::new(2);
        m.diffuse_texture = "Fallout34\\Signs\\Vegas_d.dds".into();
        let mat = Material::Bgsm(Box::new(m)).to_bytes();
        let ba2 = nnv_formats::ba2::write_general(
            &[("materials\\fallout34\\signs\\vegas.bgsm".into(), mat)],
            Default::default(),
        )
        .unwrap();
        write(root, "Fallout34 - Main.ba2", &ba2);
        let plugin = nnv_formats_test::plugin_placing("Fallout34\\Clutter\\Barrel01.nif", 5);
        let plugins = vec![esp::Plugin::parse("Fallout34.esm", &plugin).unwrap()];

        let src = DataSource::open("fo34", root, false).unwrap();
        assert!(src.errors.is_empty(), "{:?}", src.errors);
        let assets = build(&src, &[], &plugins, &Options::default());
        let by_path: HashMap<_, _> = assets.iter().map(|a| (a.path.as_str(), a)).collect();

        let mesh = by_path["meshes/fallout34/clutter/barrel01.nif"];
        assert_eq!(mesh.placements, 5);
        assert!(mesh.issues.contains(&"stream_fo3_fnv".to_string()));
        assert_eq!(mesh.editor_ids, vec!["NVBarrel"]);

        let tex = by_path["textures/fallout34/clutter/barrel01_d.dds"];
        assert_eq!(tex.placements, 5, "inherits from the mesh that uses it");
        assert!(tex.issues.contains(&"low_res".to_string()));
        assert_eq!(tex.texture.as_ref().unwrap().width, 256);

        let mat = by_path["materials/fallout34/signs/vegas.bgsm"];
        assert_eq!(mat.container, "Fallout34 - Main.ba2");
        assert!(
            mat.issues
                .iter()
                .any(|i| i == "missing_texture:textures/fallout34/signs/vegas_d.dds"),
            "{:?}",
            mat.issues
        );

        // Sorted by priority: the placed, unconverted mesh comes first.
        assert_eq!(assets[0].path, "meshes/fallout34/clutter/barrel01.nif");
        let md = report_markdown("fo34", &assets, 10, 0);
        assert!(md.contains("stream_fo3_fnv"));
        assert!(!md.contains("Precombined"));
    }

    #[test]
    fn flags_placements_inside_precombined_meshes() {
        let dir = tempdir();
        let root = dir.as_path();
        write(
            root,
            "meshes/fallout34/clutter/barrel01.nif",
            &nnv_formats::fixtures::fo4_mesh(),
        );
        write(
            root,
            "meshes/precombined/0000abcd_1234_oc.nif",
            &nnv_formats::fixtures::fo4_mesh(),
        );
        let plugin =
            nnv_formats_test::plugin_placing_precombined("Fallout34\\Clutter\\Barrel01.nif", 5, 3);
        let plugins = vec![esp::Plugin::parse("Fallout34.esm", &plugin).unwrap()];
        let src = DataSource::open("fo34", root, false).unwrap();
        let assets = build(&src, &[], &plugins, &Options::default());
        assert_eq!(assets.len(), 1, "precombined files are not assets");
        assert_eq!(assets[0].placements, 5);
        assert!(assets[0].issues.contains(&"precombined:3".to_string()));
        let md = report_markdown("fo34", &assets, 10, precombined_files(&src));
        assert!(md.contains("1 precombined mesh files"), "{md}");
        assert!(md.contains("1 meshes have 3 placements"), "{md}");
    }
}
