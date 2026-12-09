//! `nnv`: command-line tools for the New New Vegas modernization layer.
//!
//! Run `nnv help` or `nnv <command> --help`. Every command reads game files
//! and writes only into the output folder it is given.

mod apply;
mod calibrate76;
mod classify;
mod convert76;
mod inventory;
mod lightfix;
mod matcher;
mod profile;
mod review;
mod selftest;
mod subdivide;
mod tangents;
mod testcell;
#[cfg(test)]
mod testutil;
mod upscale;
mod vfs;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use nnv_formats::bgsm::Material;
use nnv_formats::{ba2, bsa, dds, esp, geometry, nif, paths};
use std::collections::{BTreeSet, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use vfs::DataSource;

#[derive(Parser)]
#[command(
    name = "nnv",
    version,
    about = "New New Vegas asset tools: archives, meshes, materials, inventory, matching, FO76 conversion, lighting fixes"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Fallout 4 / 76 `.ba2` archives.
    #[command(subcommand)]
    Ba2(Ba2Cmd),
    /// Fallout 3 / New Vegas / Skyrim `.bsa` archives.
    #[command(subcommand)]
    Bsa(BsaCmd),
    /// Meshes.
    #[command(subcommand)]
    Nif(NifCmd),
    /// `.bgsm` / `.bgem` materials.
    #[command(subcommand)]
    Material(MaterialCmd),
    /// Print a plugin census (masters, record counts, models, placements) as JSON.
    Plugin {
        /// `.esm`, `.esp` or `.esl` file.
        file: PathBuf,
    },
    /// Print a DDS header as JSON.
    Dds {
        /// Loose `.dds` file.
        file: PathBuf,
    },
    /// Copy files out of a data folder (archives and loose) by list.
    Extract {
        /// Data folder (or a single archive).
        #[arg(long)]
        data: PathBuf,
        /// Text file of paths, or a `matches.csv` (its `fo76` rows' meshes).
        #[arg(long)]
        list: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Classify every asset of a data folder and rank what needs work.
    Inventory(InventoryArgs),
    /// Measure Fallout 4 materials per class into a reference profile.
    Profile(ProfileArgs),
    /// Propose FO4 / FO76 / fan-made replacements for every mesh.
    Match(MatchArgs),
    /// Convert Fallout 76 materials and textures to Fallout 4.
    Convert76(Convert76Args),
    /// Fit convert76's specular and gloss on materials both FO4 and FO76 ship.
    Calibrate76(Calibrate76Args),
    /// Check (and optionally fix) FO4-format materials against the profile.
    Lightfix(LightfixArgs),
    /// Write the replacements accepted in a reviewed matches.csv into the
    /// override mod, at the Fallout 34 paths they replace.
    Apply(ApplyArgs),
    /// Run every reader against your real game folders and write a report.
    Selftest(SelftestArgs),
    /// Enlarge low-resolution textures: an AI upscaler for colour maps,
    /// bicubic for normal and other data maps. Writes to the override mod.
    Upscale(UpscaleArgs),
    /// Add polygons to meshes that got no replacement: curved subdivision of
    /// smooth Fallout 4 static shapes. Writes to the override mod.
    Subdivide(SubdivideArgs),
    /// Rebuild missing, zero, swapped or flipped tangent frames (the cause
    /// of wrong normal-map lighting on converted meshes). Writes to the
    /// override mod.
    Tangents(TangentsArgs),
    /// Write a test plugin with one interior cell (coc NNVTestCell) that
    /// shows every mesh in the mod folder next to Fallout 34's original.
    Testcell(TestcellArgs),
    /// Merge a language model's answers to review.jsonl into matches.csv.
    Review(ReviewArgs),
    /// Measure where the terrain meets each placed model, in the model's
    /// own space, from the exterior placements and heightmaps of a load
    /// order (for `apply --ground`).
    Ground {
        /// Plugins in load order (e.g. FalloutNV.esm then GMMojave.esp).
        #[arg(long = "plugin", required = true, num_args = 1..)]
        plugins: Vec<PathBuf>,
        /// Output JSON, by mesh path.
        #[arg(long, default_value = "ground.json")]
        out: PathBuf,
        /// Also print these mesh paths' placements one by one.
        #[arg(long)]
        show: Vec<String>,
    },
}

#[derive(Args)]
struct ReviewArgs {
    /// `matches.csv` from `nnv match` (hand edits are kept).
    #[arg(long)]
    matches: PathBuf,
    /// One JSON object per line: {"asset": ..., "answer": <candidate path or "none">, "why": ...}.
    #[arg(long)]
    answers: PathBuf,
    /// `matches.jsonl` with the candidates (default: next to matches.csv).
    #[arg(long)]
    jsonl: Option<PathBuf>,
    /// Output table (default: matches-reviewed.csv next to matches.csv).
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args)]
struct TestcellArgs {
    /// Data folder holding the originals (Fallout 34 output).
    #[arg(long)]
    data: PathBuf,
    /// The override mod folder whose meshes to show.
    #[arg(long = "mod")]
    mod_dir: PathBuf,
    /// Where to write NNVTestCell.esp and the copies of the originals
    /// (meshes\nnvtest\original\...). Install it like a mod, after the
    /// override mod.
    #[arg(long)]
    out: PathBuf,
    /// Show at most this many meshes (sorted by path).
    #[arg(long, default_value_t = 200)]
    max: usize,
    /// Only meshes whose path contains this text.
    #[arg(long)]
    filter: Option<String>,
}

#[derive(Args)]
struct TangentsArgs {
    /// Data folder holding the meshes (Fallout 34 output).
    #[arg(long)]
    data: PathBuf,
    /// Meshes to check: a text list, or any CSV with a `path` column
    /// (inventory.csv works). Default: every mesh in --data except
    /// precombined ones.
    #[arg(long)]
    list: Option<PathBuf>,
    /// The override mod folder. A mesh an earlier step wrote there is
    /// checked in place of Fallout 34's.
    #[arg(long)]
    out: PathBuf,
    /// A vertex is off when its tangent or bitangent is more than this many
    /// degrees from the direction its UVs give.
    #[arg(long, default_value_t = 45.0)]
    max_angle: f32,
    /// Rebuild a shape when more than this share of its vertices are off.
    #[arg(long, default_value_t = 0.2)]
    max_share: f32,
    /// Also add tangent data to shapes that have UVs and normals but none.
    #[arg(long)]
    add_missing: bool,
    /// Report file.
    #[arg(long, default_value = "tangents-report.csv")]
    report: PathBuf,
}

#[derive(Args)]
struct SubdivideArgs {
    /// Data folder holding the meshes (Fallout 34 output).
    #[arg(long)]
    data: PathBuf,
    /// Text file of mesh paths, or a reviewed `matches.csv` (its `upscale` rows).
    #[arg(long)]
    list: PathBuf,
    /// The override mod folder.
    #[arg(long)]
    out: PathBuf,
    /// Levels; each one multiplies the triangle count by 4.
    #[arg(long, default_value_t = 1)]
    levels: u32,
    /// Leave shapes with more triangles than this alone.
    #[arg(long, default_value_t = 20_000)]
    max_triangles: usize,
    /// Skip shapes whose edges would move less than this fraction of their size.
    #[arg(long, default_value_t = 0.002)]
    min_bulge: f32,
    /// Keep edges straight where the normals at their ends differ by more
    /// than this many degrees (stops boxes with smoothed corners puffing up).
    #[arg(long, default_value_t = 40.0)]
    max_angle: f32,
    /// Also subdivide skinned meshes (armour, bodies, creatures).
    #[arg(long)]
    include_skinned: bool,
    /// Report file.
    #[arg(long, default_value = "subdivide-report.csv")]
    report: PathBuf,
}

#[derive(Args)]
struct ApplyArgs {
    /// `matches.csv` from `nnv match`, after review (edit `decision`,
    /// `best_source` and `best_path` to change a choice).
    #[arg(long)]
    matches: PathBuf,
    /// Fallout 34 output, used to warn when a replacement's size differs.
    #[arg(long)]
    fo34: Option<PathBuf>,
    /// Fallout 4 Data folder.
    #[arg(long)]
    fo4: Option<PathBuf>,
    /// Data-style folder of FO76 meshes converted to FO4 format and retargeted.
    #[arg(long)]
    fo76_meshes: Option<PathBuf>,
    /// Fan-made folders as `<nexus id>=<folder>` (plugins are ignored).
    #[arg(long, num_args = 1..)]
    fanmade: Vec<String>,
    /// The override mod folder.
    #[arg(long)]
    out: PathBuf,
    /// Also replace skinned meshes (armour, bodies, creatures).
    #[arg(long)]
    include_skinned: bool,
    /// Write replacements even where they would float, sink or be turned 90
    /// degrees against the original (by default the original is kept and
    /// the report says why).
    #[arg(long)]
    no_fit_check: bool,
    /// Keep the original where the replacement doesn't fit, without first
    /// trying to line it up (shift, turn 90 degrees; collision moves too).
    #[arg(long)]
    no_align: bool,
    /// `ground.json` from `nnv ground`: lines floating or sinking
    /// replacements up with the terrain under the originals' placements
    /// instead of with the originals' lowest points.
    #[arg(long)]
    ground: Option<PathBuf>,
    /// `nnv ground` output over the replacements' own games (e.g. Fallout
    /// 4's masters), keyed by their mesh paths: where each replacement
    /// meets the ground, for ones meant to be partly buried. Several files
    /// are merged.
    #[arg(long, num_args = 1..)]
    candidate_ground: Vec<PathBuf>,
    /// CSV of rows settled by hand: `path,action,note`, action `keep` or a
    /// turn in degrees for the replacement (`180`, `-90`).
    #[arg(long)]
    overrides: Option<PathBuf>,
    /// Report file.
    #[arg(long, default_value = "apply-report.csv")]
    report: PathBuf,
}

#[derive(Args)]
struct UpscaleArgs {
    /// Data folder holding the textures (Fallout 34 output).
    #[arg(long)]
    data: PathBuf,
    /// Text file of texture paths, or `inventory.csv` (its low_res textures).
    #[arg(long)]
    list: PathBuf,
    /// The override mod folder.
    #[arg(long)]
    out: PathBuf,
    /// Enlarge by this factor (2 or 4).
    #[arg(long, default_value_t = 2)]
    scale: u32,
    /// Largest edge to produce.
    #[arg(long, default_value_t = 2048)]
    max_edge: u32,
    /// AI upscaler program, e.g. realesrgan-ncnn-vulkan.exe. Bicubic without it.
    #[arg(long)]
    ai_exe: Option<PathBuf>,
    /// Its arguments; {in} and {out} are PNG paths, {scale} is --ai-scale.
    #[arg(
        long,
        default_value = "-i {in} -o {out} -n realesrgan-x4plus -s {scale}"
    )]
    ai_args: String,
    /// The scale the AI model produces.
    #[arg(long, default_value_t = 4)]
    ai_scale: u32,
    /// Report file.
    #[arg(long, default_value = "upscale-report.csv")]
    report: PathBuf,
}

#[derive(Args)]
struct SelftestArgs {
    /// Fallout 4 Data folder.
    #[arg(long)]
    fo4: Option<PathBuf>,
    /// Fallout 76 Data folder.
    #[arg(long)]
    fo76: Option<PathBuf>,
    /// Fallout New Vegas Data folder.
    #[arg(long)]
    fnv: Option<PathBuf>,
    /// Fallout 3 Data folder.
    #[arg(long)]
    fo3: Option<PathBuf>,
    /// Fallout 34 output folder (or the FO4 Data folder it installed into).
    #[arg(long)]
    fo34: Option<PathBuf>,
    /// Extra plugin file names to parse from the FO34 folder.
    #[arg(long, num_args = 1..)]
    fo34_plugins: Vec<String>,
    /// Files sampled per type (meshes, materials, textures) per game.
    #[arg(long, default_value_t = 300)]
    per_type: usize,
    /// Report file.
    #[arg(long, default_value = "nnv-selftest.md")]
    out: PathBuf,
}

#[derive(Subcommand)]
enum Ba2Cmd {
    /// List entries.
    List { archive: PathBuf },
    /// Extract entries (all, or those whose path contains `--filter`).
    Extract {
        archive: PathBuf,
        out: PathBuf,
        #[arg(long)]
        filter: Option<String>,
    },
    /// Pack a folder into a general or texture archive.
    Pack {
        /// Folder whose subfolders (`meshes`, `materials`, `textures`...) are packed.
        dir: PathBuf,
        out: PathBuf,
        /// Build a DX10 texture archive (only `.dds` files are taken).
        #[arg(long)]
        textures: bool,
        /// Store without compression (use for sound archives).
        #[arg(long)]
        uncompressed: bool,
    },
}

#[derive(Subcommand)]
enum BsaCmd {
    /// List entries.
    List { archive: PathBuf },
    /// Extract entries (all, or those whose path contains `--filter`).
    Extract {
        archive: PathBuf,
        out: PathBuf,
        #[arg(long)]
        filter: Option<String>,
    },
}

#[derive(Subcommand)]
enum NifCmd {
    /// Print a mesh summary as JSON.
    Info { file: PathBuf },
    /// Print a FO4 mesh's vertex bounds as placed (through its node
    /// transforms) as JSON.
    Bounds { file: PathBuf },
    /// Move a FO4 mesh: add an offset to its root node's translation
    /// (collision on the root moves too), or with `--children` to each node
    /// and shape directly under the root (the root and its collision stay).
    Shift {
        input: PathBuf,
        out: PathBuf,
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        dx: f32,
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        dy: f32,
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        dz: f32,
        #[arg(long, conflicts_with = "wrap")]
        children: bool,
        /// Put a node named NNVAlign under the root that carries the shift
        /// and `--yaw`, and move the root's children and collision onto it.
        #[arg(long)]
        wrap: bool,
        /// Turn about the root's Z axis, in degrees (with `--wrap` only).
        #[arg(
            long,
            default_value_t = 0.0,
            allow_negative_numbers = true,
            requires = "wrap"
        )]
        yaw: f32,
    },
    /// Point FO4-format meshes at converted materials and textures under a
    /// prefix, for references whose target exists in `--converted`.
    Retarget {
        /// Mesh file or folder (searched recursively).
        input: PathBuf,
        /// Output folder (mirrors the input layout).
        out: PathBuf,
        /// Folder `convert76` wrote to.
        #[arg(long)]
        converted: PathBuf,
        #[arg(long, default_value = "NNV76")]
        prefix: String,
    },
}

#[derive(Subcommand)]
enum MaterialCmd {
    /// Print a material as JSON.
    Info { file: PathBuf },
    /// Build a material from JSON produced by `info` (after editing it).
    FromJson { json: PathBuf, out: PathBuf },
}

#[derive(Args)]
struct DataArgs {
    /// Data folder (or a single archive).
    #[arg(long)]
    data: PathBuf,
    /// Label used in reports.
    #[arg(long)]
    label: Option<String>,
    /// Plugins to read placements and editor IDs from (`.esm/.esp/.esl`).
    #[arg(long, num_args = 1..)]
    plugins: Vec<PathBuf>,
}

#[derive(Args)]
struct InventoryArgs {
    #[command(flatten)]
    src: DataArgs,
    /// Folders checked for referenced files the data folder lacks (the FO4 Data folder).
    #[arg(long, num_args = 1..)]
    fallback: Vec<PathBuf>,
    /// Output folder: inventory.jsonl, inventory.csv, summary.md.
    #[arg(long)]
    out: PathBuf,
    /// Textures at or below this edge length count as low resolution.
    #[arg(long, default_value_t = 512)]
    low_res: u32,
    /// Rows in the summary's priority table.
    #[arg(long, default_value_t = 100)]
    top: usize,
}

#[derive(Args)]
struct ProfileArgs {
    /// Fallout 4 Data folder.
    #[arg(long)]
    data: PathBuf,
    /// Output JSON (a Markdown table is written beside it).
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 400)]
    max_per_class: usize,
    #[arg(long, default_value_t = 64)]
    sample_size: u32,
}

#[derive(Args)]
struct MatchArgs {
    /// Converted game data to find replacements for (Fallout 34 output).
    #[command(flatten)]
    query: DataArgs,
    /// Fallout 4 Data folder.
    #[arg(long)]
    fo4: Option<PathBuf>,
    #[arg(long, num_args = 1..)]
    fo4_plugins: Vec<PathBuf>,
    /// Fallout 76 extracted data or Data folder.
    #[arg(long)]
    fo76: Option<PathBuf>,
    #[arg(long, num_args = 1..)]
    fo76_plugins: Vec<PathBuf>,
    /// Fan-made mod folders as `<nexus id>=<folder>`; their plugins are ignored.
    #[arg(long, num_args = 1..)]
    fanmade: Vec<String>,
    /// JSON file replacing the built-in gap list.
    #[arg(long)]
    gaps: Option<PathBuf>,
    /// Output folder: matches.csv, matches.jsonl, review.jsonl.
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 0.55)]
    accept: f32,
    #[arg(long, default_value_t = 3)]
    top_k: usize,
}

#[derive(Clone, Copy, ValueEnum)]
enum Curve {
    Linear,
    Ggx,
}

#[derive(Args)]
struct Convert76Args {
    /// Fallout 76 Data folder or extracted folder.
    #[arg(long)]
    fo76: PathBuf,
    /// Output folder (gets `materials/<prefix>/...` and `textures/<prefix>/...`).
    #[arg(long)]
    out: PathBuf,
    /// Text file of FO76 material paths, one per line.
    #[arg(long, group = "what")]
    materials: Option<PathBuf>,
    /// Text file of FO76 mesh paths; their materials are converted.
    /// A `matches.csv` from `nnv match` also works (rows decided `fo76`).
    #[arg(long, group = "what")]
    meshes: Option<PathBuf>,
    /// Every FO76 material whose path contains this text.
    #[arg(long, group = "what")]
    filter: Option<String>,
    /// FO4 reference profile from `nnv profile`.
    #[arg(long)]
    profile: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "linear")]
    gloss_curve: Curve,
    /// Bake ambient occlusion into diffuse at this strength (0 = off).
    #[arg(long, default_value_t = 0.0)]
    bake_ao: f32,
    #[arg(long, default_value = "NNV76")]
    prefix: String,
    /// Specular and gloss tables from `nnv calibrate76` (replaces the
    /// built-in F0 and gloss formulas).
    #[arg(long)]
    calibration: Option<PathBuf>,
}

#[derive(Args)]
struct Calibrate76Args {
    /// Fallout 4 Data folder (archives only are read).
    #[arg(long)]
    fo4: PathBuf,
    /// Fallout 76 Data folder.
    #[arg(long)]
    fo76: PathBuf,
    /// Output JSON for convert76 --calibration.
    #[arg(long, default_value = "calibration76.json")]
    out: PathBuf,
    /// Correlation a pair's texels need to feed the fit.
    #[arg(long, default_value_t = 0.3)]
    min_corr: f32,
    /// Stop after this many shared materials.
    #[arg(long, default_value_t = usize::MAX)]
    limit: usize,
    /// Materials a table bin needs before it counts.
    #[arg(long, default_value_t = calibrate76::MIN_MATERIALS_PER_BIN)]
    min_materials: usize,
}

#[derive(Args)]
struct LightfixArgs {
    /// Data folder holding the FO4-format materials to check (Fallout 34 output).
    #[command(flatten)]
    src: DataArgs,
    /// FO4 reference profile from `nnv profile`.
    #[arg(long)]
    profile: PathBuf,
    /// Only materials whose path contains this text.
    #[arg(long)]
    filter: Option<String>,
    /// Folders to read textures from when the data folder lacks them.
    #[arg(long, num_args = 1..)]
    fallback: Vec<PathBuf>,
    /// Write fixed materials here (same paths, so the folder works as an override mod).
    #[arg(long)]
    apply: Option<PathBuf>,
    /// With --apply, also write rescaled diffuse textures.
    #[arg(long)]
    rewrite_textures: bool,
    /// Check the lighting values inside FO4 meshes whose shaders use no
    /// material file, instead of `.bgsm` files. --apply patches the meshes.
    #[arg(long)]
    meshes: bool,
    /// Report file (JSON lines).
    #[arg(long)]
    out: PathBuf,
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Ba2(c) => ba2_cmd(c),
        Cmd::Bsa(c) => bsa_cmd(c),
        Cmd::Nif(c) => nif_cmd(c),
        Cmd::Material(c) => material_cmd(c),
        Cmd::Dds { file } => {
            let b = std::fs::read(&file)?;
            print_json(&dds::parse_header(&b)?)
        }
        Cmd::Plugin { file } => {
            let p = load_plugins(std::slice::from_ref(&file))?.remove(0);
            let placed: u64 = p.placements.values().map(|&v| v as u64).sum();
            print_json(&serde_json::json!({
                "name": p.name,
                "master_flag": p.is_master(),
                "masters": p.masters,
                "record_counts": p.record_counts,
                "records_with_models": p.objects.len(),
                "placements": placed,
                "static_collections": p.collections.len(),
                "first_models": p.objects.iter().take(10).map(|o| serde_json::json!({"type": o.record_type, "edid": o.editor_id, "model": o.model})).collect::<Vec<_>>(),
            }))
        }
        Cmd::Extract { data, list, out } => {
            let src = open_source(&data, None, "data", false)?;
            let wanted: Vec<String> = if list
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("csv"))
            {
                mesh_list(&list)?
            } else {
                read_lines(&list)?
                    .iter()
                    .map(|l| paths::normalize(l))
                    .collect()
            };
            let (mut ok, mut missing) = (0, 0);
            for p in &wanted {
                match src.read(p) {
                    Ok(b) => {
                        write_out(&out, p, &b)?;
                        ok += 1;
                    }
                    Err(_) => {
                        eprintln!("not found: {p}");
                        missing += 1;
                    }
                }
            }
            eprintln!("{ok} extracted, {missing} not found");
            Ok(())
        }
        Cmd::Inventory(a) => inventory_cmd(a),
        Cmd::Profile(a) => profile_cmd(a),
        Cmd::Match(a) => match_cmd(a),
        Cmd::Convert76(a) => convert76_cmd(a),
        Cmd::Calibrate76(a) => calibrate76_cmd(a),
        Cmd::Lightfix(a) => lightfix_cmd(a),
        Cmd::Selftest(a) => selftest_cmd(a),
        Cmd::Apply(a) => apply_cmd(a),
        Cmd::Upscale(a) => upscale_cmd(a),
        Cmd::Subdivide(a) => subdivide_cmd(a),
        Cmd::Tangents(a) => tangents_cmd(a),
        Cmd::Testcell(a) => testcell_cmd(a),
        Cmd::Ground { plugins, out, show } => ground_cmd(&plugins, &out, &show),
        Cmd::Review(a) => {
            let dir = a.matches.parent().unwrap_or(Path::new("."));
            let jsonl = a.jsonl.unwrap_or_else(|| dir.join("matches.jsonl"));
            let out = a.out.unwrap_or_else(|| dir.join("matches-reviewed.csv"));
            let s = review::merge(&a.matches, &jsonl, &a.answers, &out)?;
            eprintln!(
                "{} agreed, {} changed, {} rejected (not a candidate), {} for unknown assets; wrote {}",
                s.agreed,
                s.changed,
                s.rejected,
                s.unknown,
                out.display()
            );
            Ok(())
        }
    }
}

fn print_json<T: serde::Serialize + ?Sized>(v: &T) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(v)?);
    Ok(())
}

/// Write a file under the mod folder. It is written to a temporary name and
/// renamed into place, so a step reading the mod folder's copy never sees
/// half a file.
fn write_out(root: &Path, rel: &str, bytes: &[u8]) -> Result<()> {
    vfs::write_atomic(root, rel, bytes)
}

fn ba2_cmd(c: Ba2Cmd) -> Result<()> {
    match c {
        Ba2Cmd::List { archive } => {
            let a = ba2::Ba2::open(&archive)?;
            let mut out = std::io::stdout().lock();
            for e in a.entries() {
                writeln!(
                    out,
                    "{}\t{}\t{}",
                    e.name,
                    e.stored_size(),
                    e.unpacked_size()
                )?;
            }
        }
        Ba2Cmd::Extract {
            archive,
            out,
            filter,
        } => {
            let a = ba2::Ba2::open(&archive)?;
            let mut n = 0;
            for (i, e) in a.entries().iter().enumerate() {
                let path = paths::normalize(&e.name);
                if filter
                    .as_ref()
                    .is_some_and(|f| !path.contains(&f.to_ascii_lowercase()))
                {
                    continue;
                }
                write_out(&out, &path, &a.extract(i)?)?;
                n += 1;
            }
            eprintln!("extracted {n} files");
        }
        Ba2Cmd::Pack {
            dir,
            out,
            textures,
            uncompressed,
        } => {
            let mut files = Vec::new();
            for e in walkdir::WalkDir::new(&dir).sort_by_file_name() {
                let e = e?;
                if !e.file_type().is_file() {
                    continue;
                }
                let rel = e
                    .path()
                    .strip_prefix(&dir)?
                    .to_string_lossy()
                    .replace('\\', "/");
                let is_dds = rel.to_ascii_lowercase().ends_with(".dds");
                if textures != is_dds {
                    continue;
                }
                files.push((rel, std::fs::read(e.path())?));
            }
            let opts = ba2::WriteOptions {
                compress: !uncompressed,
                ..Default::default()
            };
            let bytes = if textures {
                ba2::write_textures(&files, opts)?
            } else {
                ba2::write_general(&files, opts)?
            };
            std::fs::write(&out, bytes)?;
            eprintln!("packed {} files into {}", files.len(), out.display());
        }
    }
    Ok(())
}

fn bsa_cmd(c: BsaCmd) -> Result<()> {
    match c {
        BsaCmd::List { archive } => {
            let a = bsa::Bsa::open(&archive)?;
            let mut out = std::io::stdout().lock();
            for e in a.entries() {
                writeln!(
                    out,
                    "{}\t{}\t{}",
                    e.name,
                    e.size,
                    if e.compressed { "z" } else { "" }
                )?;
            }
        }
        BsaCmd::Extract {
            archive,
            out,
            filter,
        } => {
            let a = bsa::Bsa::open(&archive)?;
            let mut n = 0;
            for (i, e) in a.entries().iter().enumerate() {
                let path = paths::normalize(&e.name);
                if filter
                    .as_ref()
                    .is_some_and(|f| !path.contains(&f.to_ascii_lowercase()))
                {
                    continue;
                }
                write_out(&out, &path, &a.extract(i)?)?;
                n += 1;
            }
            eprintln!("extracted {n} files");
        }
    }
    Ok(())
}

fn nif_cmd(c: NifCmd) -> Result<()> {
    match c {
        NifCmd::Info { file } => {
            let n = nif::Nif::parse(&std::fs::read(&file)?)?;
            print_json(&n.summary())
        }
        NifCmd::Bounds { file } => {
            let n = nif::Nif::parse(&std::fs::read(&file)?)?;
            let b = nnv_formats::collision::placed_vertex_bounds(&n);
            print_json(&serde_json::json!({
                "placed": b.map(|b| serde_json::json!({"min": [b[0], b[1], b[2]], "max": [b[3], b[4], b[5]]})),
                "note": if b.is_none() { "no readable vertices" } else { "" },
            }))
        }
        NifCmd::Shift {
            input,
            out,
            dx,
            dy,
            dz,
            children,
            wrap,
            yaw,
        } => {
            let mut n = nif::Nif::parse(&std::fs::read(&input)?)?;
            let d = [dx, dy, dz];
            if wrap {
                let (s, c) = yaw.to_radians().sin_cos();
                let r = [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0];
                nnv_formats::collision::wrap_children(&mut n, d, r)?;
            } else if children {
                nnv_formats::collision::shift_children(&mut n, d)?;
            } else {
                nnv_formats::collision::shift_root(&mut n, d)?;
            }
            if let Some(p) = out.parent() {
                std::fs::create_dir_all(p)?;
            }
            std::fs::write(&out, n.to_bytes())?;
            eprintln!("wrote {}", out.display());
            Ok(())
        }
        NifCmd::Retarget {
            input,
            out,
            converted,
            prefix,
        } => {
            let files: Vec<PathBuf> = if input.is_file() {
                vec![input.clone()]
            } else {
                walkdir::WalkDir::new(&input)
                    .into_iter()
                    .filter_map(|e| e.ok())
                    .filter(|e| {
                        e.file_type().is_file()
                            && e.path()
                                .extension()
                                .is_some_and(|x| x.eq_ignore_ascii_case("nif"))
                    })
                    .map(|e| e.into_path())
                    .collect()
            };
            let exists = |canonical: &str| converted.join(canonical).is_file();
            let (mut total, mut changed_files) = (0usize, 0usize);
            for f in &files {
                let mut n =
                    nif::Nif::parse(&std::fs::read(f)?).with_context(|| f.display().to_string())?;
                if n.summary().game != nif::Game::Fo4 {
                    eprintln!("skip (not a FO4-format mesh): {}", f.display());
                    continue;
                }
                let swap = |s: &str, root: &str| -> Option<String> {
                    let c = paths::under_root(s, root);
                    let to = convert76::retarget(&prefix, &c);
                    exists(&to).then(|| {
                        let rel = to.strip_prefix(&format!("{root}/")).unwrap_or(&to);
                        // Keep the reference style the mesh used (with or without the root folder).
                        if paths::normalize(s).starts_with(&format!("{root}/")) {
                            paths::to_game(&to)
                        } else {
                            paths::to_game(rel)
                        }
                    })
                };
                let mut k = n.rewrite_strings(|s| {
                    let l = s.to_ascii_lowercase();
                    if l.ends_with(".bgsm") || l.ends_with(".bgem") {
                        swap(s, "materials")
                    } else if l.ends_with(".dds") {
                        swap(s, "textures")
                    } else {
                        None
                    }
                });
                k += n.rewrite_texture_sets(|s| {
                    if s.is_empty() {
                        None
                    } else {
                        swap(s, "textures")
                    }
                })?;
                let rel = if input.is_file() {
                    PathBuf::from(f.file_name().unwrap())
                } else {
                    f.strip_prefix(&input)?.to_path_buf()
                };
                let to = out.join(rel);
                std::fs::create_dir_all(to.parent().unwrap())?;
                std::fs::write(&to, n.to_bytes())?;
                total += k;
                if k > 0 {
                    changed_files += 1;
                }
            }
            eprintln!(
                "{} meshes written, {changed_files} changed, {total} references retargeted",
                files.len()
            );
            Ok(())
        }
    }
}

fn material_cmd(c: MaterialCmd) -> Result<()> {
    match c {
        MaterialCmd::Info { file } => print_json(&Material::parse(&std::fs::read(&file)?)?),
        MaterialCmd::FromJson { json, out } => {
            let m: Material = serde_json::from_slice(&std::fs::read(&json)?)?;
            std::fs::write(&out, m.to_bytes())?;
            Ok(())
        }
    }
}

fn open_source(
    data: &Path,
    label: Option<&str>,
    default_label: &str,
    skip_plugins: bool,
) -> Result<DataSource> {
    let label = label.unwrap_or(default_label);
    // Fallout 4 is the reference for what the base game has. Loose files in
    // its Data folder are mods (Fallout 34 included, when Vortex deploys it
    // there), so only its archives and plugins count.
    let archives_only = label == "fo4";
    let ds = DataSource::open_with(label, data, skip_plugins, archives_only)
        .with_context(|| format!("opening {}", data.display()))?;
    for e in &ds.errors {
        eprintln!("warning ({label}): {e}");
    }
    eprintln!(
        "{label}: {} files indexed from {} ({} archives {})",
        ds.files.len(),
        ds.root.display(),
        ds.archives.len(),
        if archives_only {
            "and plugins; loose files ignored as mods"
        } else {
            "plus loose files"
        }
    );
    Ok(ds)
}

fn ground_cmd(list: &[PathBuf], out: &Path, show: &[String]) -> Result<()> {
    let plugins = load_plugins(list)?;
    let mut t = nnv_formats::terrain::Terrain::default();
    for p in list {
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let bytes = std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
        t.read(&name, &bytes)
            .with_context(|| format!("terrain of {}", p.display()))?;
    }
    eprintln!(
        "{} exterior references, {} cells with heightmaps",
        t.refs.len(),
        t.land.len()
    );
    let g = nnv_formats::terrain::ground(&plugins, &t);
    let measured = g.values().filter(|x| x.samples > 0).count();
    eprintln!("{} models placed outside, {measured} measured", g.len());
    if !show.is_empty() {
        let want: Vec<String> = show
            .iter()
            .map(|s| paths::under_root(s, "meshes"))
            .collect();
        let mut models: std::collections::HashMap<&esp::FormKey, &str> = Default::default();
        for p in &plugins {
            for o in &p.objects {
                models.insert(&o.key, &o.model);
            }
        }
        for (k, r) in &t.refs {
            if let Some(m) = models.get(&r.base)
                && want.iter().any(|w| w == m)
            {
                let h = t.height(&r.world, r.pos[0], r.pos[1]);
                println!(
                    "{m} ref {k} in {}: pos {:?} rot {:?} scale {} terrain {:?}",
                    r.world, r.pos, r.rot, r.scale, h
                );
            }
        }
    }
    let f = std::fs::File::create(out).with_context(|| out.display().to_string())?;
    serde_json::to_writer_pretty(std::io::BufWriter::new(f), &g)?;
    eprintln!("wrote {}", out.display());
    Ok(())
}

fn load_plugins(list: &[PathBuf]) -> Result<Vec<esp::Plugin>> {
    let mut out = Vec::new();
    for p in list {
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let bytes = std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
        let plugin = esp::Plugin::parse(&name, &bytes)
            .with_context(|| format!("parsing {}", p.display()))?;
        eprintln!(
            "{name}: {} models, {} placed objects, {} cells with precombined meshes",
            plugin.objects.len(),
            plugin.placements.len(),
            plugin.combined_cells
        );
        out.push(plugin);
    }
    Ok(out)
}

fn inventory_cmd(a: InventoryArgs) -> Result<()> {
    let src = open_source(&a.src.data, a.src.label.as_deref(), "fo34", false)?;
    let fallbacks: Vec<DataSource> = a
        .fallback
        .iter()
        .enumerate()
        .map(|(i, p)| open_source(p, None, &format!("fallback{i}"), false))
        .collect::<Result<_>>()?;
    let plugins = load_plugins(&a.src.plugins)?;
    let opts = inventory::Options {
        low_res: a.low_res,
        ..Default::default()
    };
    let fb: Vec<&DataSource> = fallbacks.iter().collect();
    let assets = inventory::build(&src, &fb, &plugins, &opts);
    std::fs::create_dir_all(&a.out)?;
    let mut jl = std::io::BufWriter::new(std::fs::File::create(a.out.join("inventory.jsonl"))?);
    for x in &assets {
        serde_json::to_writer(&mut jl, x)?;
        jl.write_all(b"\n")?;
    }
    jl.flush()?;
    let mut w = csv::Writer::from_path(a.out.join("inventory.csv"))?;
    w.write_record([
        "path",
        "kind",
        "category",
        "container",
        "bytes",
        "material_class",
        "texture_role",
        "width",
        "height",
        "format",
        "game",
        "triangles",
        "size",
        "placements",
        "priority",
        "issues",
    ])?;
    for x in &assets {
        let t = x.texture.as_ref();
        let m = x.mesh.as_ref();
        w.write_record([
            x.path.clone(),
            format!("{:?}", x.kind).to_lowercase(),
            x.category.to_string(),
            x.container.clone(),
            x.bytes.to_string(),
            x.material_class.to_string(),
            x.texture_role.unwrap_or("").to_string(),
            t.map(|t| t.width.to_string()).unwrap_or_default(),
            t.map(|t| t.height.to_string()).unwrap_or_default(),
            t.map(|t| t.format.clone()).unwrap_or_default(),
            m.map(|m| format!("{:?}", m.game)).unwrap_or_default(),
            m.map(|m| m.triangles.to_string()).unwrap_or_default(),
            m.and_then(|m| m.size)
                .map(|s| format!("{s:.1}"))
                .unwrap_or_default(),
            x.placements.to_string(),
            format!("{:.2}", x.priority),
            x.issues.join(" "),
        ])?;
    }
    w.flush()?;
    std::fs::write(
        a.out.join("summary.md"),
        inventory::report_markdown(
            &src.label,
            &assets,
            a.top,
            inventory::precombined_files(&src),
        ),
    )?;
    eprintln!("{} assets written to {}", assets.len(), a.out.display());
    let hidden = assets
        .iter()
        .filter(|x| x.issues.iter().any(|i| i.starts_with("precombined:")))
        .count();
    if hidden > 0 {
        eprintln!("warning: {hidden} meshes are placed inside precombined meshes; see summary.md");
    }
    Ok(())
}

fn profile_cmd(a: ProfileArgs) -> Result<()> {
    let src = open_source(&a.data, None, "fo4", true)?;
    let p = profile::build(
        &src,
        &profile::ProfileOptions {
            max_per_class: a.max_per_class,
            sample_size: a.sample_size,
            ..Default::default()
        },
    );
    if let Some(d) = a.out.parent() {
        std::fs::create_dir_all(d).ok();
    }
    std::fs::write(&a.out, serde_json::to_vec_pretty(&p)?)?;
    std::fs::write(a.out.with_extension("md"), profile::report_markdown(&p))?;
    eprintln!(
        "{} classes measured; wrote {}",
        p.classes.len(),
        a.out.display()
    );
    Ok(())
}

fn read_profile(p: &Path) -> Result<profile::Profile> {
    serde_json::from_slice(&std::fs::read(p).with_context(|| format!("reading {}", p.display()))?)
        .context("parsing profile")
}

fn match_cmd(a: MatchArgs) -> Result<()> {
    let query = open_source(&a.query.data, a.query.label.as_deref(), "fo34", false)?;
    let qplugins = load_plugins(&a.query.plugins)?;
    let aliases = matcher::default_aliases();
    let mut sources: Vec<(DataSource, Vec<esp::Plugin>)> = Vec::new();
    if let Some(p) = &a.fo4 {
        sources.push((
            open_source(p, Some("fo4"), "fo4", true)?,
            load_plugins(&a.fo4_plugins)?,
        ));
    }
    if let Some(p) = &a.fo76 {
        sources.push((
            open_source(p, Some("fo76"), "fo76", true)?,
            load_plugins(&a.fo76_plugins)?,
        ));
    }
    for f in &a.fanmade {
        let (id, dir) = f
            .split_once('=')
            .context("--fanmade takes <nexus id>=<folder>")?;
        let label = format!("fanmade:{id}");
        // Never read fan-made plugins: only meshes and textures are taken.
        sources.push((
            open_source(Path::new(dir), Some(&label), &label, true)?,
            Vec::new(),
        ));
    }
    if sources.is_empty() {
        bail!("give at least one of --fo4, --fo76, --fanmade");
    }
    let indexes: Vec<matcher::Index> = sources
        .iter()
        .map(|(s, p)| matcher::Index::build(s, p, &aliases))
        .collect();
    for i in &indexes {
        eprintln!("indexed {} meshes", i.len());
    }
    let pairs: Vec<(&matcher::Index, &DataSource)> =
        indexes.iter().zip(sources.iter().map(|(s, _)| s)).collect();
    let gaps = match &a.gaps {
        Some(p) => serde_json::from_slice(&std::fs::read(p)?)?,
        None => matcher::default_gaps(),
    };
    let opts = matcher::MatchOptions {
        accept: a.accept,
        top_k: a.top_k,
        ..Default::default()
    };
    let rows = matcher::run(&query, &qplugins, &pairs, &gaps, &aliases, &opts);
    std::fs::create_dir_all(&a.out)?;
    matcher::write_csv(
        &rows,
        &mut std::fs::File::create(a.out.join("matches.csv"))?,
    )?;
    let mut jl = std::io::BufWriter::new(std::fs::File::create(a.out.join("matches.jsonl"))?);
    let mut rv = std::io::BufWriter::new(std::fs::File::create(a.out.join("review.jsonl"))?);
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for r in &rows {
        serde_json::to_writer(&mut jl, r)?;
        jl.write_all(b"\n")?;
        serde_json::to_writer(&mut rv, &matcher::review_prompt(r))?;
        rv.write_all(b"\n")?;
        *counts.entry(r.decision.as_str()).or_insert(0) += 1;
    }
    jl.flush()?;
    rv.flush()?;
    let mut c: Vec<_> = counts.into_iter().collect();
    c.sort();
    eprintln!("{} meshes: {c:?}", rows.len());
    Ok(())
}

fn read_lines(p: &Path) -> Result<Vec<String>> {
    Ok(std::fs::read_to_string(p)?
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(String::from)
        .collect())
}

/// Mesh paths from a plain list or from `matches.csv` (FO76 decisions).
fn mesh_list(p: &Path) -> Result<Vec<String>> {
    if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("csv")) {
        let mut r = csv::Reader::from_path(p)?;
        let h = r.headers()?.clone();
        let col = |n: &str| h.iter().position(|x| x == n);
        let (Some(dc), Some(pc)) = (col("decision"), col("best_path")) else {
            bail!("{} lacks decision/best_path columns", p.display());
        };
        let mut out = Vec::new();
        for rec in r.records() {
            let rec = rec?;
            if rec.get(dc) == Some("fo76") {
                out.push(paths::normalize(rec.get(pc).unwrap_or("")));
            }
        }
        Ok(out)
    } else {
        Ok(read_lines(p)?
            .iter()
            .map(|l| paths::under_root(l, "meshes"))
            .collect())
    }
}

fn convert76_cmd(a: Convert76Args) -> Result<()> {
    let src = open_source(&a.fo76, Some("fo76"), "fo76", true)?;
    let materials: Vec<String> = if let Some(p) = &a.materials {
        read_lines(p)?
            .iter()
            .map(|l| paths::under_root(l, "materials"))
            .collect()
    } else if let Some(p) = &a.meshes {
        let (m, errs) = convert76::materials_of_meshes(&src, &mesh_list(p)?);
        for e in errs {
            eprintln!("warning: {e}");
        }
        m
    } else if let Some(f) = &a.filter {
        let f = f.to_ascii_lowercase();
        src.files
            .keys()
            .filter(|k| (k.ends_with(".bgsm") || k.ends_with(".bgem")) && k.contains(&f))
            .cloned()
            .collect()
    } else {
        bail!("give --materials, --meshes or --filter");
    };
    let materials: Vec<String> = materials
        .into_iter()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    eprintln!("converting {} materials", materials.len());
    let prof = a.profile.as_deref().map(read_profile).transpose()?;
    let opts = convert76::ConvertOptions {
        prefix: a.prefix,
        gloss_curve: match a.gloss_curve {
            Curve::Linear => convert76::GlossCurve::Linear,
            Curve::Ggx => convert76::GlossCurve::GgxToPhong,
        },
        ao_strength: a.bake_ao,
        calibration: a
            .calibration
            .as_deref()
            .map(|p| -> Result<_> {
                let c: calibrate76::Calibration = serde_json::from_slice(&std::fs::read(p)?)
                    .with_context(|| format!("reading {}", p.display()))?;
                if c.gloss.x.is_empty() && c.spec.x.is_empty() && c.spec_dielectric.x.is_empty() {
                    bail!("{} has empty tables", p.display());
                }
                Ok(std::sync::Arc::new(c))
            })
            .transpose()?,
        ..Default::default()
    };
    let rows = convert76::run(&src, &materials, &a.out, prof.as_ref(), &opts);
    let mut jl =
        std::io::BufWriter::new(std::fs::File::create(a.out.join("convert76-report.jsonl"))?);
    let mut failed = 0;
    for r in &rows {
        if r.error.is_some() {
            failed += 1;
        }
        serde_json::to_writer(&mut jl, r)?;
        jl.write_all(b"\n")?;
    }
    jl.flush()?;
    eprintln!(
        "{} converted, {failed} failed; report in convert76-report.jsonl",
        rows.len() - failed
    );
    Ok(())
}

fn calibrate76_cmd(a: Calibrate76Args) -> Result<()> {
    let fo4 = open_source(&a.fo4, None, "fo4", true)?;
    let fo76 = open_source(&a.fo76, None, "fo76", true)?;
    let c = calibrate76::run(&fo4, &fo76, a.min_corr, a.limit, a.min_materials);
    std::fs::write(&a.out, serde_json::to_vec_pretty(&c)?)?;
    eprintln!(
        "{} materials in both games, {} used; classes used: {:?}",
        c.pairs_found,
        c.pairs_used,
        calibrate76::class_counts(&c)
    );
    let show = |name: &str, t: &calibrate76::Table| {
        let pts: Vec<String> =
            t.x.iter()
                .zip(&t.y)
                .map(|(x, y)| format!("{x:.3}->{y:.3}"))
                .collect();
        eprintln!("{name}: {}", pts.join(" "));
    };
    let count = |f: fn(&calibrate76::PairReport) -> bool| {
        c.pairs.iter().filter(|p| f(p) && !p.duplicate).count()
    };
    eprintln!(
        "distinct materials per table: gloss {}, spec {}, spec non-metal {}; duplicates left out {}",
        count(|p| p.gloss_used),
        count(|p| p.spec_used),
        count(|p| p.spec_d_used),
        c.pairs.iter().filter(|p| p.duplicate).count()
    );
    if c.gloss_table_dropped {
        eprintln!(
            "gloss table did not beat gloss = smoothness held out (by more than {}): dropped",
            calibrate76::DROP_MARGIN
        );
    }
    show("gloss (fo76 smoothness -> fo4 gloss)", &c.gloss);
    show("spec (fo76 F0 -> fo4 specular)", &c.spec);
    show(
        "spec, non-metal (fo76 smoothness -> fo4 specular)",
        &c.spec_dielectric,
    );
    if let Some(e) = &c.eval {
        let line = |n: &str, s: &calibrate76::Score| {
            eprintln!(
                "held-out {n}: level median |err| {:.3}, bias {:+.3} (n {}); detail median corr {} (n {})",
                s.median_abs_err,
                s.bias,
                s.n,
                s.median_corr.map_or("-".into(), |c| format!("{c:.3}")),
                s.n_corr
            )
        };
        line("gloss, formula", &e.gloss_formula);
        line("gloss, table", &e.gloss_table);
        line("spec, formula", &e.spec_formula);
        line("spec, F0 table", &e.spec_f0_table);
        line("spec, F0 + smoothness tables", &e.spec_tables);
    }
    eprintln!("wrote {}", a.out.display());
    Ok(())
}

fn lightfix_cmd(a: LightfixArgs) -> Result<()> {
    let src = open_source(&a.src.data, a.src.label.as_deref(), "fo34", false)?;
    let fallbacks: Vec<DataSource> = a
        .fallback
        .iter()
        .enumerate()
        .map(|(i, p)| open_source(p, None, &format!("fallback{i}"), true))
        .collect::<Result<_>>()?;
    let prof = read_profile(&a.profile)?;
    let opts = lightfix::FixOptions::default();
    let filter = a.filter.as_ref().map(|f| f.to_ascii_lowercase());
    if a.meshes {
        return lightfix_meshes(&a, &src, &fallbacks, &prof, &opts, filter.as_deref());
    }
    let mats: Vec<&String> = src
        .files
        .keys()
        .filter(|k| k.ends_with(".bgsm") && filter.as_ref().is_none_or(|f| k.contains(f.as_str())))
        .collect();
    let started = std::time::SystemTime::now();
    let read_tex = |p: &str, edge: u32| -> Option<(String, Vec<u8>, dds::Image)> {
        if p.trim().is_empty() {
            return None;
        }
        let c = paths::under_root(p, "textures");
        // With --apply, a texture an earlier run rewrote is read back from
        // the mod folder, so running again does not scale it twice. One this
        // run rewrote (several materials can share a diffuse) is not.
        let bytes = a
            .apply
            .as_ref()
            .and_then(|out| vfs::read_mod_first_older(out, &src, &c, Some(started)).ok())
            .map(|(b, _)| b)
            .or_else(|| {
                std::iter::once(&src)
                    .chain(fallbacks.iter())
                    .find_map(|s| s.read(&c).ok())
            })?;
        let img = profile::sample(&bytes, edge)?;
        Some((c, bytes, img))
    };
    use rayon::prelude::*;
    let results: Vec<serde_json::Value> = mats
        .par_iter()
        .map(|path| {
            let res: Result<serde_json::Value> = (|| {
                let bytes = match &a.apply {
                    Some(out) => vfs::read_mod_first(out, &src, path)?.0,
                    None => src.read(path)?,
                };
                let Material::Bgsm(m) = Material::parse(&bytes)? else {
                    return Ok(serde_json::json!({"material": path, "skipped": "holds a .bgem"}));
                };
                if m.base.version != 2 {
                    return Ok(serde_json::json!({"material": path, "skipped": format!("version {}", m.base.version)}));
                }
                let class = classify::material_class(path).0;
                let d = read_tex(&m.diffuse_texture, 256);
                let s = read_tex(&m.smooth_spec_texture, 256);
                let n = read_tex(&m.normal_texture, 256);
                let a2 = lightfix::assess(&m, d.as_ref().map(|x| &x.2), s.as_ref().map(|x| &x.2), n.as_ref().map(|x| &x.2), class, &prof, &opts);
                let mut written = Vec::new();
                if let Some(out) = &a.apply {
                    if a2.fix.changes_material() {
                        let mut fixed = (*m).clone();
                        lightfix::apply(&mut fixed, &a2.fix);
                        // Kept in the original's form (Fallout 34's JSON stays JSON).
                        let fixed = Material::Bgsm(Box::new(fixed)).to_bytes_like(&bytes)?;
                        write_out(out, path, &fixed)?;
                        written.push((*path).clone());
                    }
                    if a.rewrite_textures
                        && let (Some(scale), Some((dp, bytes, _))) = (a2.fix.diffuse_scale, &d)
                    {
                        let dd = dds::Dds::parse(bytes)?;
                        let mut img = dd.decode(0, 0)?;
                        lightfix::scale_diffuse(&mut img, scale);
                        let f = match dd.info.format {
                            dds::Format::Bc1 | dds::Format::Bc1Srgb => dds::Format::Bc1,
                            _ if img.pixels().any(|p| p[3] < 255) => dds::Format::Bc3,
                            _ => dds::Format::Bc1,
                        }
                        .with_srgb(dd.info.format.is_srgb());
                        write_out(out, dp, &dds::Dds::encode(&img, f, dds::MipFilter::Srgb, true)?)?;
                        written.push(dp.clone());
                    }
                }
                Ok(serde_json::json!({"material": path, "assessment": a2, "written": written}))
            })();
            res.unwrap_or_else(|e| serde_json::json!({"material": path, "error": format!("{e:#}")}))
        })
        .collect();
    if let Some(d) = a.out.parent() {
        std::fs::create_dir_all(d).ok();
    }
    let mut jl = std::io::BufWriter::new(std::fs::File::create(&a.out)?);
    let mut fixes = 0;
    for r in &results {
        if r.get("assessment")
            .and_then(|x| x.get("fix"))
            .is_some_and(|f| f.as_object().is_some_and(|o| !o.is_empty()))
        {
            fixes += 1;
        }
        serde_json::to_writer(&mut jl, r)?;
        jl.write_all(b"\n")?;
    }
    jl.flush()?;
    eprintln!(
        "{} materials checked, {fixes} with a proposed fix",
        results.len()
    );
    Ok(())
}

fn selftest_cmd(a: SelftestArgs) -> Result<()> {
    let mut report = format!(
        "# nnv selftest\n\nnnv {} on {} ({}), {} files sampled per type.\n",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        a.per_type
    );
    let fo34_plugins: Vec<&str> = a.fo34_plugins.iter().map(String::as_str).collect();
    let games: [(&str, &Option<PathBuf>); 5] = [
        ("fo4", &a.fo4),
        ("fo76", &a.fo76),
        ("fnv", &a.fnv),
        ("fo3", &a.fo3),
        ("fo34", &a.fo34),
    ];
    if games.iter().all(|(_, p)| p.is_none()) {
        bail!("give at least one of --fo4, --fo76, --fnv, --fo3, --fo34");
    }
    for (label, path) in games {
        if let Some(p) = path {
            eprintln!("checking {label} at {} ...", p.display());
            let plugins = if label == "fo34" {
                fo34_plugins.as_slice()
            } else {
                selftest::default_plugins(label)
            };
            selftest::run_one(label, p, a.per_type, plugins, &mut report);
        }
    }
    std::fs::write(&a.out, &report)?;
    println!("{report}");
    eprintln!("report written to {}", a.out.display());
    Ok(())
}

fn apply_cmd(a: ApplyArgs) -> Result<()> {
    let rows = apply::read_matches(&a.matches)?;
    let fo34 = a
        .fo34
        .as_deref()
        .map(|p| open_source(p, Some("fo34"), "fo34", true))
        .transpose()?;
    let fo4 = a
        .fo4
        .as_deref()
        .map(|p| open_source(p, Some("fo4"), "fo4", true))
        .transpose()?;
    let fo76 = a
        .fo76_meshes
        .as_deref()
        .map(|p| open_source(p, Some("fo76-converted"), "fo76", true))
        .transpose()?;
    let mut fan = Vec::new();
    for f in &a.fanmade {
        let (id, dir) = f
            .split_once('=')
            .context("--fanmade takes <nexus id>=<folder>")?;
        let label = format!("fanmade:{id}");
        fan.push(open_source(Path::new(dir), Some(&label), &label, true)?);
    }
    let sources = apply::Sources {
        fo34: fo34.as_ref(),
        fo4: fo4.as_ref(),
        fo76_meshes: fo76.as_ref(),
        fanmade: fan.iter().map(|s| (s.label.clone(), s)).collect(),
    };
    type GroundMap = std::collections::BTreeMap<String, nnv_formats::terrain::Ground>;
    let read_ground = |p: &Path| -> Result<GroundMap> {
        let f = std::fs::File::open(p).with_context(|| p.display().to_string())?;
        serde_json::from_reader(std::io::BufReader::new(f))
            .with_context(|| format!("reading {}", p.display()))
    };
    let ground = a.ground.as_deref().map(read_ground).transpose()?;
    let mut candidate_ground: Option<GroundMap> = None;
    for p in &a.candidate_ground {
        candidate_ground
            .get_or_insert_with(Default::default)
            .extend(read_ground(p)?);
    }
    let overrides = a
        .overrides
        .as_deref()
        .map(apply::read_overrides)
        .transpose()?;
    let opts = apply::Options {
        include_skinned: a.include_skinned,
        fit_check: !a.no_fit_check,
        align: !a.no_align,
        ground: ground.as_ref(),
        candidate_ground: candidate_ground.as_ref(),
        overrides: overrides.as_ref(),
    };
    let done = apply::run(&rows, &sources, &a.out, &opts);
    let mut w = csv::Writer::from_path(&a.report)?;
    w.write_record([
        "path",
        "decision",
        "candidate",
        "status",
        "written",
        "warnings",
    ])?;
    let mut counts: std::collections::BTreeMap<&str, usize> = Default::default();
    for d in &done {
        *counts.entry(d.status.as_str()).or_insert(0) += 1;
        w.write_record([
            &d.path,
            &d.decision,
            &d.candidate,
            &d.status,
            &d.written.join(" "),
            &d.warnings.join("; "),
        ])?;
    }
    w.flush()?;
    eprintln!("{counts:?}; report in {}", a.report.display());
    Ok(())
}

/// A texture sample for judging a mesh's inline shader: with `out` (the
/// mod folder, under --apply), a copy an earlier step rewrote there, which
/// is what the game will show.
fn read_sample(
    out: Option<&Path>,
    src: &DataSource,
    fallbacks: &[DataSource],
    p: &str,
    edge: u32,
) -> Option<dds::Image> {
    if p.trim().is_empty() {
        return None;
    }
    let c = paths::under_root(p, "textures");
    let bytes = out
        .and_then(|o| vfs::read_mod_first(o, src, &c).ok())
        .map(|(b, _)| b)
        .or_else(|| {
            std::iter::once(src)
                .chain(fallbacks.iter())
                .find_map(|s| s.read(&c).ok())
        })?;
    profile::sample(&bytes, edge)
}

fn lightfix_meshes(
    a: &LightfixArgs,
    src: &DataSource,
    fallbacks: &[DataSource],
    prof: &profile::Profile,
    opts: &lightfix::FixOptions,
    filter: Option<&str>,
) -> Result<()> {
    use nnv_formats::shader;
    use rayon::prelude::*;
    let meshes: Vec<&String> = src
        .files
        .keys()
        .filter(|k| k.ends_with(".nif") && filter.is_none_or(|f| k.contains(f)))
        .collect();
    let results: Vec<Vec<serde_json::Value>> = meshes
        .par_iter()
        .map(|path| {
            let res: Result<Vec<serde_json::Value>> = (|| {
                let bytes = match &a.apply {
                    Some(out) => vfs::read_mod_first(out, src, path)?.0,
                    None => src.read(path)?,
                };
                let mut n = nif::Nif::parse(&bytes)?;
                if n.bs_version() != 130 {
                    return Ok(Vec::new());
                }
                let mut rows = Vec::new();
                let mut changed = false;
                for (i, r) in shader::fo4_shaders(&n) {
                    let s = match r {
                        Ok(s) if !s.uses_material_file() => s,
                        Ok(_) => continue,
                        Err(e) => {
                            rows.push(serde_json::json!({"mesh": path, "block": i, "error": format!("{e:#}")}));
                            continue;
                        }
                    };
                    let ts = shader::texture_set(&n, s.texture_set).unwrap_or_default();
                    let maps = shader::main_maps(&ts);
                    let m = lightfix::shader_as_material(&s, maps);
                    let class_path = maps.0.map(|d| paths::under_root(d, "textures")).unwrap_or_else(|| (*path).clone());
                    let class = classify::material_class(&class_path).0;
                    let d = read_sample(a.apply.as_deref(), src, fallbacks, &m.diffuse_texture, 256);
                    let sp = read_sample(a.apply.as_deref(), src, fallbacks, &m.smooth_spec_texture, 256);
                    let nm = read_sample(a.apply.as_deref(), src, fallbacks, &m.normal_texture, 256);
                    let asmt = lightfix::assess(&m, d.as_ref(), sp.as_ref(), nm.as_ref(), class, prof, opts);
                    let (patch, notes) = lightfix::fix_to_patch(&asmt.fix);
                    let do_patch = a.apply.is_some() && patch != shader::Patch::default();
                    if do_patch {
                        shader::patch_fo4(&mut n, i, &patch)?;
                        changed = true;
                    }
                    rows.push(serde_json::json!({"mesh": path, "block": i, "shader": s, "assessment": asmt, "patched": do_patch, "notes": notes}));
                }
                if changed && let Some(out) = &a.apply {
                    write_out(out, path, &n.to_bytes())?;
                }
                Ok(rows)
            })();
            res.unwrap_or_else(|e| vec![serde_json::json!({"mesh": path, "error": format!("{e:#}")})])
        })
        .collect();
    if let Some(d) = a.out.parent() {
        std::fs::create_dir_all(d).ok();
    }
    let mut jl = std::io::BufWriter::new(std::fs::File::create(&a.out)?);
    let (mut shaders, mut patched) = (0, 0);
    for r in results.iter().flatten() {
        shaders += 1;
        if r.get("patched").and_then(|p| p.as_bool()) == Some(true) {
            patched += 1;
        }
        serde_json::to_writer(&mut jl, r)?;
        jl.write_all(b"\n")?;
    }
    jl.flush()?;
    eprintln!(
        "{} meshes scanned, {shaders} inline shaders checked, {patched} patched",
        meshes.len()
    );
    Ok(())
}

fn upscale_cmd(a: UpscaleArgs) -> Result<()> {
    use rayon::prelude::*;
    let src = open_source(&a.data, None, "fo34", true)?;
    let list = upscale::read_list(&a.list)?;
    let work = std::env::temp_dir().join(format!("nnv-upscale-{}", std::process::id()));
    let opts = upscale::Options {
        scale: a.scale,
        max_edge: a.max_edge,
        external: a.ai_exe.clone().map(|exe| upscale::External {
            exe,
            args: a.ai_args.clone(),
            model_scale: a.ai_scale,
        }),
        work: work.clone(),
    };
    eprintln!(
        "{} textures to upscale ({})",
        list.len(),
        if opts.external.is_some() {
            "AI for colour maps"
        } else {
            "bicubic"
        }
    );
    // The AI upscaler uses the GPU: one at a time. Bicubic runs in parallel.
    let rows: Vec<upscale::Row> = if opts.external.is_some() {
        list.iter()
            .map(|p| upscale::one(&src, p, &a.out, &opts))
            .collect()
    } else {
        list.par_iter()
            .map(|p| upscale::one(&src, p, &a.out, &opts))
            .collect()
    };
    std::fs::remove_dir_all(&work).ok();
    let mut w = csv::Writer::from_path(&a.report)?;
    w.write_record(["path", "role", "from", "to", "format", "method", "notes"])?;
    let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
    for r in &rows {
        *counts.entry(r.method.clone()).or_insert(0) += 1;
        w.write_record([
            r.path.clone(),
            r.role.clone(),
            format!("{}x{}", r.from.0, r.from.1),
            format!("{}x{}", r.to.0, r.to.1),
            r.format.clone(),
            r.method.clone(),
            r.notes.join("; "),
        ])?;
    }
    w.flush()?;
    eprintln!("{counts:?}; report in {}", a.report.display());
    Ok(())
}

/// Mesh paths from a text list, or the `upscale` rows of a matches.csv.
fn subdivide_list(p: &Path) -> Result<Vec<String>> {
    if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("csv")) {
        let mut r = csv::Reader::from_path(p)?;
        let h = r.headers()?.clone();
        let col = |n: &str| h.iter().position(|x| x == n);
        let (Some(dc), Some(pc)) = (col("decision"), col("path")) else {
            bail!("{} lacks decision/path columns", p.display());
        };
        let mut out = Vec::new();
        for rec in r.records() {
            let rec = rec?;
            if rec.get(dc) == Some("upscale") {
                out.push(paths::normalize(rec.get(pc).unwrap_or("")));
            }
        }
        Ok(out)
    } else {
        Ok(read_lines(p)?
            .iter()
            .map(|l| paths::under_root(l, "meshes"))
            .collect())
    }
}

/// Vertex bounding box of a FO4 mesh as placed (through the node
/// transforms); over shape-local positions if no shape's vertices read.
fn mesh_bounds(n: &nif::Nif) -> Option<([f32; 3], [f32; 3])> {
    if n.bs_version() != 130 {
        return None;
    }
    if let Some(b) = nnv_formats::collision::placed_vertex_bounds(n) {
        return Some(([b[0], b[1], b[2]], [b[3], b[4], b[5]]));
    }
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for (_, s) in geometry::shapes(n) {
        let Ok(s) = s else { continue };
        for v in s.vertices {
            for k in 0..3 {
                lo[k] = lo[k].min(v.position[k]);
                hi[k] = hi[k].max(v.position[k]);
            }
        }
    }
    (lo[0] <= hi[0]).then_some((lo, hi))
}

fn testcell_cmd(a: TestcellArgs) -> Result<()> {
    let src = open_source(&a.data, None, "fo34", true)?;
    let modded = open_source(&a.mod_dir, None, "mod", true)?;
    let filter = a.filter.as_ref().map(|f| paths::normalize(f));
    let mut list: Vec<&String> = modded
        .files
        .keys()
        .filter(|k| k.ends_with(".nif") && !k.starts_with("meshes/nnvtest/"))
        .filter(|k| filter.as_ref().is_none_or(|f| k.contains(f.as_str())))
        .collect();
    list.sort();
    let mut pairs = Vec::new();
    let mut rows = Vec::new();
    let mut skipped = Vec::new();
    for p in list {
        if pairs.len() >= a.max {
            skipped.push((p.clone(), format!("over --max {}", a.max)));
            continue;
        }
        let n = match modded.read(p).and_then(|b| Ok(nif::Nif::parse(&b)?)) {
            Ok(n) if n.bs_version() == 130 => n,
            Ok(n) => {
                skipped.push((
                    p.clone(),
                    format!("not a Fallout 4 mesh (stream {})", n.bs_version()),
                ));
                continue;
            }
            Err(e) => {
                skipped.push((p.clone(), format!("{e:#}")));
                continue;
            }
        };
        // A skinned mesh placed as a static has no skeleton to follow, so
        // what it would show is not a fair test: wear it instead.
        if geometry::shapes(&n)
            .iter()
            .any(|(_, s)| s.as_ref().is_ok_and(|s| s.is_skinned()))
        {
            skipped.push((p.clone(), "skinned: check it by wearing it".into()));
            continue;
        }
        let Some((min, max)) = mesh_bounds(&n) else {
            skipped.push((p.clone(), "no readable vertex data".into()));
            continue;
        };
        let rel = p.strip_prefix("meshes/").unwrap_or(p);
        if let Err(e) = nnv_formats::plugin_write::zstring(&paths::to_game(rel)) {
            skipped.push((p.clone(), format!("path cannot go in a plugin: {e}")));
            continue;
        }
        // Why the row has no original, or why its shift is unknown.
        let mut orig_note: Option<String> = None;
        let before = match src.read(p) {
            Ok(orig) => match nif::Nif::parse(&orig) {
                // Fallout 4 cannot show older meshes; placing one could
                // crash it, so only FO4-format originals are copied.
                Ok(o) if o.bs_version() == 130 => {
                    let copy = format!("meshes/nnvtest/original/{rel}");
                    write_out(&a.out, &copy, &orig)?;
                    let (omin, omax) = mesh_bounds(&o).unwrap_or_else(|| {
                        // Placed like the changed mesh; its shift is unknown.
                        orig_note = Some("original's vertex data unreadable: shift unknown".into());
                        (min, max)
                    });
                    Some(testcell::Item {
                        model: paths::to_game(copy.strip_prefix("meshes/").unwrap_or(&copy)),
                        min: omin,
                        max: omax,
                    })
                }
                Ok(o) => {
                    orig_note = Some(format!(
                        "original is not a Fallout 4 mesh (stream {}), not shown",
                        o.bs_version()
                    ));
                    None
                }
                Err(e) => {
                    orig_note = Some(format!("original unreadable: {e:#}"));
                    None
                }
            },
            Err(_) => {
                orig_note = Some("no original in --data".into());
                None
            }
        };
        rows.push((p.clone(), orig_note));
        pairs.push(testcell::Pair {
            after: testcell::Item {
                model: paths::to_game(rel),
                min,
                max,
            },
            before,
        });
    }
    let (bytes, placed) = testcell::build(&pairs)?;
    write_out(&a.out, testcell::PLUGIN, &bytes)?;
    let mut w = csv::Writer::from_path(a.out.join("nnvtest-index.csv"))?;
    w.write_record([
        "row",
        "path",
        "original_x",
        "changed_x",
        "y",
        "bottom_shift",
        "note",
    ])?;
    let mut shifted = 0;
    for (((p, orig_note), pl), pair) in rows.iter().zip(&placed).zip(&pairs) {
        // How much higher the changed mesh's lowest point sits than the
        // original's, relative to the origin both are placed by.
        let (shift, note) = match (&pair.before, orig_note) {
            (_, Some(n)) => (String::new(), n.clone()),
            (Some(b), None) => {
                let shift = pair.after.min[2] - b.min[2];
                let height = (b.max[2] - b.min[2]).max(1.0);
                let note = if shift.abs() > (0.05 * height).max(2.0) {
                    shifted += 1;
                    format!(
                        "changed mesh sits {:.0} units {} than the original: it will {} in the world",
                        shift.abs(),
                        if shift > 0.0 { "higher" } else { "lower" },
                        if shift > 0.0 { "float" } else { "sink" }
                    )
                } else {
                    String::new()
                };
                (format!("{shift:.1}"), note)
            }
            (None, None) => (String::new(), "no original in --data".into()),
        };
        w.write_record([
            pl.row.to_string(),
            p.clone(),
            pl.before
                .map(|b| format!("{:.0}", b[0]))
                .unwrap_or_default(),
            format!("{:.0}", pl.after[0]),
            format!("{:.0}", pl.after[1]),
            shift,
            note,
        ])?;
    }
    for (p, why) in &skipped {
        w.write_record(["", p.as_str(), "", "", "", "", why.as_str()])?;
    }
    w.flush()?;
    eprintln!(
        "{} meshes placed ({} with their original, {shifted} higher or lower than it), {} skipped; wrote {} and nnvtest-index.csv to {}",
        pairs.len(),
        placed.iter().filter(|p| p.before.is_some()).count(),
        skipped.len(),
        testcell::PLUGIN,
        a.out.display()
    );
    eprintln!(
        "In game: enable {}, then in the console: coc {}, tcl (fly), tfc for a free camera.",
        testcell::PLUGIN,
        testcell::CELL
    );
    Ok(())
}

fn tangents_cmd(a: TangentsArgs) -> Result<()> {
    use rayon::prelude::*;
    let src = open_source(&a.data, None, "fo34", true)?;
    let list: Vec<String> = match &a.list {
        None => src
            .files
            .keys()
            .filter(|k| k.ends_with(".nif") && !k.starts_with("meshes/precombined/"))
            .cloned()
            .collect(),
        Some(p) if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("csv")) => {
            let mut r = csv::Reader::from_path(p)?;
            let h = r.headers()?.clone();
            let Some(pc) = h.iter().position(|x| x == "path") else {
                bail!("{} lacks a path column", p.display());
            };
            let mut out = BTreeSet::new();
            for rec in r.records() {
                let v = paths::normalize(rec?.get(pc).unwrap_or(""));
                if v.ends_with(".nif") {
                    out.insert(v);
                }
            }
            out.into_iter().collect()
        }
        Some(p) => read_lines(p)?
            .iter()
            .map(|l| paths::under_root(l, "meshes"))
            .collect(),
    };
    let opts = tangents::Options {
        max_angle: a.max_angle,
        max_share: a.max_share,
        add_missing: a.add_missing,
    };
    eprintln!("{} meshes to check", list.len());
    let results: Vec<(String, Result<Vec<tangents::ShapeReport>>)> = list
        .par_iter()
        .map(|p| {
            let r = (|| -> Result<Vec<tangents::ShapeReport>> {
                let (bytes, _) = vfs::read_mod_first(&a.out, &src, p)?;
                let mut nif = nif::Nif::parse(&bytes)?;
                if nif.bs_version() != 130 {
                    bail!("not a Fallout 4 mesh (stream {})", nif.bs_version());
                }
                let rep = tangents::mesh(&mut nif, &opts);
                if rep.iter().any(|r| r.changed) {
                    write_out(&a.out, p, &nif.to_bytes())?;
                }
                Ok(rep)
            })();
            (p.clone(), r)
        })
        .collect();
    let mut w = csv::Writer::from_path(&a.report)?;
    w.write_record([
        "path",
        "block",
        "kind",
        "vertices",
        "measured",
        "off",
        "degenerate",
        "result",
        "fit_ours",
        "fit_best",
        "fit_best_share",
        "right_handed",
        "median_t_deg",
        "median_b_deg",
    ])?;
    let (mut meshes, mut fixed, mut added, mut unreadable) = (0, 0, 0, 0);
    for (p, r) in &results {
        match r {
            Err(e) => {
                unreadable += 1;
                w.write_record([
                    p.as_str(),
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    &format!("{e:#}"),
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ])?;
            }
            Ok(rep) => {
                if rep.iter().any(|r| r.changed) {
                    meshes += 1;
                }
                for s in rep {
                    match (s.changed, s.result.as_str()) {
                        (true, "fixed") => fixed += 1,
                        (true, "added") => added += 1,
                        _ => {}
                    }
                    w.write_record([
                        p.as_str(),
                        &s.block.to_string(),
                        &s.kind,
                        &s.vertices.to_string(),
                        &s.measured.to_string(),
                        &s.off.to_string(),
                        &s.degenerate.to_string(),
                        &s.result,
                        &s.fit
                            .as_ref()
                            .map_or(String::new(), |f| format!("{:.3}", f.ours)),
                        &s.fit.as_ref().map_or(String::new(), |f| f.best.clone()),
                        &s.fit
                            .as_ref()
                            .map_or(String::new(), |f| format!("{:.3}", f.best_share)),
                        &s.fit
                            .as_ref()
                            .map_or(String::new(), |f| format!("{:.3}", f.right_handed)),
                        &s.fit
                            .as_ref()
                            .map_or(String::new(), |f| format!("{:.1}", f.median_t)),
                        &s.fit
                            .as_ref()
                            .map_or(String::new(), |f| format!("{:.1}", f.median_b)),
                    ])?;
                }
            }
        }
    }
    w.flush()?;
    eprintln!(
        "{meshes} meshes written ({fixed} shapes rebuilt, {added} given tangents); \
         {unreadable} files not checked; report in {}",
        a.report.display()
    );
    Ok(())
}

fn subdivide_cmd(a: SubdivideArgs) -> Result<()> {
    use rayon::prelude::*;
    let src = open_source(&a.data, None, "fo34", true)?;
    let list = subdivide_list(&a.list)?;
    let opts = subdivide::Options {
        levels: a.levels,
        max_triangles: a.max_triangles,
        min_bulge: a.min_bulge,
        max_angle: a.max_angle,
        include_skinned: a.include_skinned,
    };
    eprintln!("{} meshes to check", list.len());
    let results: Vec<(String, Result<Vec<subdivide::ShapeReport>>)> = list
        .par_iter()
        .map(|p| {
            let r = (|| -> Result<Vec<subdivide::ShapeReport>> {
                let (bytes, from_mod) = vfs::read_mod_first(&a.out, &src, p)?;
                let mut nif = nif::Nif::parse(&bytes)?;
                if nif.bs_version() != 130 {
                    bail!("not a Fallout 4 mesh (stream {})", nif.bs_version());
                }
                if from_mod {
                    // An earlier step (lightfix) or an earlier run wrote it;
                    // subdividing twice would multiply triangles by 16.
                    let triangles = |n: &nif::Nif| -> usize {
                        geometry::shapes(n)
                            .iter()
                            .filter_map(|(_, s)| s.as_ref().ok())
                            .map(|s| s.triangles.len())
                            .sum()
                    };
                    let orig = nif::Nif::parse(&src.read(p)?)?;
                    if triangles(&nif) > triangles(&orig) {
                        bail!("already subdivided in the mod folder (delete it there to redo)");
                    }
                }
                let rep = subdivide::mesh(&mut nif, &opts);
                if rep.iter().any(|r| r.skipped.is_none()) {
                    write_out(&a.out, p, &nif.to_bytes())?;
                }
                Ok(rep)
            })();
            (p.clone(), r)
        })
        .collect();
    let mut w = csv::Writer::from_path(&a.report)?;
    w.write_record([
        "path",
        "block",
        "kind",
        "vertices_before",
        "vertices_after",
        "triangles_before",
        "triangles_after",
        "curved_edges",
        "straight_edges",
        "wide_edges",
        "max_bulge",
        "result",
    ])?;
    let (mut meshes, mut shapes, mut skipped) = (0, 0, 0);
    for (p, r) in &results {
        match r {
            Err(e) => {
                skipped += 1;
                w.write_record([
                    p.as_str(),
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    &format!("{e:#}"),
                ])?;
            }
            Ok(rep) => {
                if rep.iter().any(|r| r.skipped.is_none()) {
                    meshes += 1;
                }
                for s in rep {
                    if s.skipped.is_none() {
                        shapes += 1;
                    } else {
                        skipped += 1;
                    }
                    w.write_record([
                        p.clone(),
                        s.block.to_string(),
                        s.kind.clone(),
                        s.before.0.to_string(),
                        s.after.0.to_string(),
                        s.before.1.to_string(),
                        s.after.1.to_string(),
                        s.curved_edges.to_string(),
                        s.straight_edges.to_string(),
                        s.wide_edges.to_string(),
                        format!("{:.4}", s.max_bulge),
                        s.skipped.clone().unwrap_or_else(|| "subdivided".into()),
                    ])?;
                }
            }
        }
    }
    w.flush()?;
    eprintln!(
        "{meshes} meshes written ({shapes} shapes subdivided, {skipped} shapes or files skipped); report in {}",
        a.report.display()
    );
    Ok(())
}
