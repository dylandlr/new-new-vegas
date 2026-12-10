//! Replacement finder. For each converted asset, propose the closest Fallout 4
//! asset, then Fallout 76, then a fan-made FO4 asset, else mark it for
//! upscaling and added polygons. The output is a table for a person (or a
//! language model) to review; nothing is applied automatically.
//!
//! Matching is by name: path tokens and editor IDs, weighted by how rare each
//! token is (TF-IDF cosine), with a bonus for the same world category and a
//! penalty when the mesh sizes differ a lot. That finds `Barrel01` for
//! `NVBarrel01`; it cannot know that two differently named objects look alike.

use crate::classify::{self, Kind};
use crate::vfs::DataSource;
use nnv_formats::{esp, nif};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

/// A family of FNV/FO3 content that neither FO4 nor FO76 has, with the
/// fan-made FO4 mods known to cover it (from the project plan, 7 Dec 2026;
/// none installed or tested yet).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GapGroup {
    /// Short name.
    pub group: String,
    /// Tokens that put an asset in this group. Exact token match; keys of six
    /// letters or more also match inside longer lowercase tokens
    /// (`ncrrangerarmor`), once the words in `not_inside` are taken out.
    pub keywords: Vec<String>,
    /// More ordinary words that contain a keyword and must not count as it
    /// inside a longer token (`stranger`, `victory` and a few more are built in).
    #[serde(default)]
    pub not_inside: Vec<String>,
    /// Fan-made sources to check, best first.
    pub mods: Vec<FanMod>,
}

/// A fan-made mod page.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FanMod {
    /// Nexus Mods id on the Fallout 4 site.
    pub nexus_id: u32,
    /// Title.
    pub name: String,
    /// What to take from it, caveats.
    pub note: String,
}

/// The built-in gap registry. Override with `--gaps file.json`.
pub fn default_gaps() -> Vec<GapGroup> {
    let g = |group: &str, keywords: &[&str], mods: &[(u32, &str, &str)]| GapGroup {
        group: group.into(),
        keywords: keywords.iter().map(|s| s.to_string()).collect(),
        not_inside: Vec::new(),
        mods: mods
            .iter()
            .map(|(id, n, note)| FanMod {
                nexus_id: *id,
                name: n.to_string(),
                note: note.to_string(),
            })
            .collect(),
    };
    vec![
        g(
            "securitron",
            &["securitron", "securitrons", "yesman", "victor"],
            &[(
                52147,
                "Capital Wasteland Create-A-Bot",
                "New securitron with its own skeleton and animations; needs Automatron",
            )],
        ),
        g(
            "ncr_ranger",
            &["ranger", "rangers", "ncrranger", "veteranranger"],
            &[(
                68882,
                "NCR Ranger Combat Armor",
                "Reworked toward the FNV look",
            )],
        ),
        g(
            "ncr",
            &["ncr", "trooper", "troopers"],
            &[(
                98945,
                "Minutemen Overhaul - New Commonwealth Republic",
                "Take the outfits and helmets only; its plugin replaces Minutemen gear",
            )],
        ),
        g(
            "legion",
            &[
                "legion",
                "legionary",
                "centurion",
                "decanus",
                "praetorian",
                "vexillarius",
                "caesar",
                "frumentarii",
            ],
            &[(
                31077,
                "Raider Legion Overhaul (TacoDuck's Legion armor)",
                "TacoDuck's own armor pages are unread",
            )],
        ),
        g(
            "strip",
            &[
                "strip",
                "lucky",
                "gomorrah",
                "ultraluxe",
                "flamingo",
                "tops",
                "casino",
                "casinos",
                "freeside",
            ],
            &[(
                55215,
                "Project Mojave",
                "Remade Strip, three casinos; whether the download is still up is unchecked",
            )],
        ),
    ]
}

/// Common words that hold a built-in keyword of six letters or more.
const ORDINARY_WORDS: &[&str] = &[
    "strangers",
    "stranger",
    "arranger",
    "victorious",
    "victories",
    "victory",
];

fn token_matches(token: &str, key: &str, not_inside: &[String]) -> bool {
    if token == key {
        return true;
    }
    if key.len() < 6 || !token.contains(key) {
        return false;
    }
    let mut rest = token.to_lowercase();
    for w in ORDINARY_WORDS
        .iter()
        .map(|w| w.to_string())
        .chain(not_inside.iter().map(|w| w.to_lowercase()))
    {
        rest = rest.replace(&w, " ");
    }
    rest.contains(&key.to_lowercase())
}

/// Which gap groups a token list falls into.
pub fn gap_groups<'a>(tokens: &[String], gaps: &'a [GapGroup]) -> Vec<&'a GapGroup> {
    gaps.iter()
        .filter(|g| {
            tokens.iter().any(|t| {
                g.keywords
                    .iter()
                    .any(|k| token_matches(t, k, &g.not_inside))
            })
        })
        .collect()
}

/// One searchable candidate.
#[derive(Debug, Clone)]
struct Doc {
    source: String,
    path: String,
    category: &'static str,
    tokens: BTreeMap<String, f32>,
    editor_ids: Vec<String>,
}

/// Token index over one candidate source.
pub struct Index {
    label: String,
    docs: Vec<Doc>,
    postings: HashMap<String, Vec<usize>>,
    idf: HashMap<String, f32>,
    norms: Vec<f32>,
    vocab: HashSet<String>,
}

/// Synonyms applied to query and candidate tokens alike. Kept conservative:
/// spelling variants and generic object names, never brand swaps.
pub fn default_aliases() -> HashMap<String, String> {
    [
        ("boulder", "rock"),
        ("rocks", "rock"),
        ("cig", "cigarette"),
        ("cigarettes", "cigarette"),
        ("tincan", "can"),
        ("cans", "can"),
        ("barrels", "barrel"),
        ("crates", "crate"),
        ("boxes", "box"),
        ("chairs", "chair"),
        ("tables", "table"),
        ("bottles", "bottle"),
        ("trashcan", "trash"),
        ("garbage", "trash"),
        ("dumpster", "trash"),
        ("matress", "mattress"),
        ("lamppost", "streetlight"),
        ("streetlamp", "streetlight"),
        ("car", "car"),
        ("auto", "car"),
        ("automobile", "car"),
        ("trees", "tree"),
        ("shrub", "bush"),
        ("shrubs", "bush"),
        ("pipes", "pipe"),
        ("walls", "wall"),
        ("doors", "door"),
        ("windows", "window"),
    ]
    .into_iter()
    .map(|(a, b)| (a.to_string(), b.to_string()))
    .collect()
}

fn normalize_token(t: String, aliases: &HashMap<String, String>) -> String {
    let mut t = aliases.get(&t).cloned().unwrap_or(t);
    // Plural fold for anything the alias table missed.
    if t.len() > 4 && t.ends_with('s') && !t.ends_with("ss") {
        t.pop();
    }
    t
}

/// Weight of a token by where it came from: the file name says what the
/// object is, folders mostly say how a game files things, editor IDs are
/// names a designer chose.
const W_FILE: f32 = 1.0;
const W_FOLDER: f32 = 0.4;
const W_EDITOR_ID: f32 = 0.8;
/// Weight of a known word found inside a longer compound token, relative to
/// the compound ("metalbarrel" contains "barrel").
const W_PART: f32 = 0.5;

/// Weighted tokens for a mesh path and the editor IDs that use it.
pub fn weighted_tokens(
    path: &str,
    editor_ids: &[String],
    aliases: &HashMap<String, String>,
) -> BTreeMap<String, f32> {
    let mut out: BTreeMap<String, f32> = BTreeMap::new();
    let (folders, file) = path.rsplit_once('/').unwrap_or(("", path));
    let mut add = |raw: Vec<String>, w: f32| {
        for t in raw {
            *out.entry(normalize_token(t, aliases)).or_insert(0.0) += w;
        }
    };
    add(classify::tokens(folders), W_FOLDER);
    add(classify::tokens(file), W_FILE);
    for e in editor_ids {
        add(classify::tokens(e), W_EDITOR_ID);
    }
    out
}

/// Add known words found inside compound tokens. `vocab` is the set of
/// standalone tokens of the index being searched.
fn expand_compounds(tokens: &mut BTreeMap<String, f32>, vocab: &HashSet<String>) {
    let mut extra: Vec<(String, f32)> = Vec::new();
    for (t, w) in tokens.iter() {
        if t.len() < 7 {
            continue;
        }
        for v in vocab {
            if v.len() >= 4 && v.len() < t.len() && t.contains(v.as_str()) {
                extra.push((v.clone(), w * W_PART));
            }
        }
    }
    for (v, w) in extra {
        *tokens.entry(v).or_insert(0.0) += w;
    }
}

impl Index {
    /// Index the meshes of a source. Editor IDs from `plugins` are added as
    /// tokens. With plugins, meshes the game never uses are left out (see
    /// [`unused`]): leftovers like Fallout 4's toilet01.nif (an old texture
    /// placeholder that draws magenta) or car02hulk.nif (the burnt
    /// destructible hulk, black inside) are not real assets.
    pub fn build(
        source: &DataSource,
        plugins: &[esp::Plugin],
        aliases: &HashMap<String, String>,
    ) -> Index {
        let uses = esp::model_placements(plugins);
        let mut docs = Vec::new();
        let mut skipped = 0usize;
        for f in source.files.values() {
            if classify::kind(&f.path) != Kind::Mesh {
                continue;
            }
            if !plugins.is_empty() && unused(uses.get(&f.path)) {
                skipped += 1;
                continue;
            }
            let editor_ids = uses
                .get(&f.path)
                .map(|u| u.editor_ids.clone())
                .unwrap_or_default();
            docs.push(Doc {
                source: source.label.clone(),
                path: f.path.clone(),
                category: classify::category(&f.path),
                tokens: weighted_tokens(&f.path, &editor_ids, aliases),
                editor_ids,
            });
        }
        let vocab: HashSet<String> = docs.iter().flat_map(|d| d.tokens.keys().cloned()).collect();
        for d in docs.iter_mut() {
            expand_compounds(&mut d.tokens, &vocab);
        }
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut postings: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, d) in docs.iter().enumerate() {
            for t in d.tokens.keys() {
                *df.entry(t.clone()).or_insert(0) += 1;
                postings.entry(t.clone()).or_default().push(i);
            }
        }
        let n = docs.len().max(1) as f32;
        let idf: HashMap<String, f32> = df
            .into_iter()
            .map(|(t, c)| (t, (1.0 + n / c as f32).ln()))
            .collect();
        let norms = docs
            .iter()
            .map(|d| {
                d.tokens
                    .iter()
                    .map(|(t, w)| (w * idf.get(t).copied().unwrap_or(0.0)).powi(2))
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-6)
            })
            .collect();
        if skipped > 0 {
            eprintln!(
                "{}: {skipped} meshes left out: no record uses them, or only statics never placed",
                source.label
            );
        }
        Index {
            label: source.label.clone(),
            docs,
            postings,
            idf,
            norms,
            vocab,
        }
    }

    /// Number of indexed meshes.
    pub fn len(&self) -> usize {
        self.docs.len()
    }

    /// True when nothing is indexed.
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// Best `k` candidates for a token list, by cosine similarity plus a small
    /// same-category bonus.
    fn search(
        &self,
        tokens: &BTreeMap<String, f32>,
        category: &str,
        k: usize,
    ) -> Vec<(usize, f32)> {
        let mut tokens = tokens.clone();
        expand_compounds(&mut tokens, &self.vocab);
        // Query weights use this index's IDF; tokens it has never seen weigh
        // as the rarest it has, so unmatched words lower every score.
        let max_idf = self.idf.values().copied().fold(1.0f32, f32::max);
        let qw: Vec<(&String, f32)> = tokens
            .iter()
            .map(|(t, w)| (t, w * self.idf.get(t).copied().unwrap_or(max_idf)))
            .collect();
        let qnorm = qw.iter().map(|(_, w)| w * w).sum::<f32>().sqrt().max(1e-6);
        let mut scores: HashMap<usize, f32> = HashMap::new();
        for (t, w) in &qw {
            if let Some(list) = self.postings.get(*t) {
                let idf = self.idf[*t];
                for &i in list {
                    let dw = self.docs[i].tokens.get(*t).copied().unwrap_or(0.0);
                    *scores.entry(i).or_insert(0.0) += w * dw * idf;
                }
            }
        }
        let mut v: Vec<(usize, f32)> = scores
            .into_iter()
            .map(|(i, dot)| {
                let mut s = dot / (qnorm * self.norms[i]);
                if self.docs[i].category == category && category != "other" {
                    s += 0.05;
                }
                (i, s.min(1.0))
            })
            .collect();
        v.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| self.docs[a.0].path.cmp(&self.docs[b.0].path))
        });
        v.truncate(k);
        v
    }
}

/// Whether the game never shows a mesh: no record field names it, or only
/// records that are seen only where placed (statics, static collections,
/// movable statics) name it, as their own model, and none is placed. A mesh
/// named by any other field (a destruction stage, an armour addon, a race's
/// body) counts as used. Items, furniture and the like can
/// appear through leveled lists and containers, so they count as used.
pub fn unused(u: Option<&esp::ModelUse>) -> bool {
    match u {
        None => true,
        Some(u) => {
            !u.named_elsewhere
                && u.placements == 0
                && !u.record_types.is_empty()
                && u.record_types
                    .iter()
                    .all(|t| matches!(t.as_str(), "STAT" | "SCOL" | "MSTT"))
        }
    }
}

/// A proposed replacement.
#[derive(Debug, Clone, Serialize)]
pub struct Candidate {
    /// Source label.
    pub source: String,
    /// Canonical mesh path in that source.
    pub path: String,
    /// Name similarity after size adjustment, 0..1.
    pub score: f32,
    /// Name similarity alone.
    pub name_score: f32,
    /// Size ratio candidate / query when both are known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_ratio: Option<f32>,
    /// Editor IDs using the candidate.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub editor_ids: Vec<String>,
}

/// What to do with one asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    /// Use the best Fallout 4 candidate.
    Fo4,
    /// Use the best Fallout 76 candidate (needs mesh and material conversion).
    Fo76,
    /// Use the best fan-made candidate found in a provided mod folder.
    Fanmade,
    /// A known gap with fan-made mods listed but none provided yet: download and re-run.
    FindFanmade,
    /// No match: upscale textures and add polygons to the converted original.
    Upscale,
}

impl Decision {
    /// The snake_case name used in CSV and JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            Decision::Fo4 => "fo4",
            Decision::Fo76 => "fo76",
            Decision::Fanmade => "fanmade",
            Decision::FindFanmade => "find_fanmade",
            Decision::Upscale => "upscale",
        }
    }
}

/// One row of the review table.
#[derive(Debug, Clone, Serialize)]
pub struct MatchRow {
    /// Converted asset path.
    pub path: String,
    /// World category.
    pub category: &'static str,
    /// World placements, when plugins were given.
    pub placements: u64,
    /// Editor IDs of records using it.
    pub editor_ids: Vec<String>,
    /// Gap groups it falls into.
    pub gaps: Vec<String>,
    /// Proposed action.
    pub decision: Decision,
    /// Why.
    pub reason: String,
    /// The candidate the decision picked, if any.
    pub chosen: Option<Candidate>,
    /// Candidates per source label, best first.
    pub candidates: BTreeMap<String, Vec<Candidate>>,
    /// Fan-made mods to check, from the gap registry.
    pub fan_mods: Vec<FanMod>,
}

/// Matching settings.
#[derive(Debug, Clone)]
pub struct MatchOptions {
    /// Minimum score to propose a candidate.
    pub accept: f32,
    /// For gap assets, FO4/FO76 candidates need this score instead (they rarely exist).
    pub accept_gap: f32,
    /// Candidates kept per source.
    pub top_k: usize,
}

impl Default for MatchOptions {
    fn default() -> Self {
        MatchOptions {
            accept: 0.55,
            accept_gap: 0.85,
            top_k: 3,
        }
    }
}

/// Read a mesh's size from a source, if it parses.
fn mesh_size(source: &DataSource, path: &str) -> Option<f32> {
    let bytes = source.read(path).ok()?;
    nif::Nif::parse(&bytes).ok()?.summary().size()
}

/// Run matching for every mesh in `query`. `indexes` are in priority order
/// (FO4, FO76, then fan-made); labels decide the decision kind: `fo4`,
/// `fo76`, anything starting `fanmade`.
#[allow(clippy::too_many_arguments)]
pub fn run(
    query: &DataSource,
    query_plugins: &[esp::Plugin],
    indexes: &[(&Index, &DataSource)],
    gaps: &[GapGroup],
    aliases: &HashMap<String, String>,
    opts: &MatchOptions,
) -> Vec<MatchRow> {
    let uses = esp::model_placements(query_plugins);
    let meshes: Vec<&String> = query
        .files
        .keys()
        .filter(|p| classify::kind(p) == Kind::Mesh)
        .collect();
    let mut rows: Vec<MatchRow> = meshes
        .par_iter()
        .map(|path| {
            let u = uses.get(*path);
            let editor_ids = u.map(|u| u.editor_ids.clone()).unwrap_or_default();
            let tokens = weighted_tokens(path, &editor_ids, aliases);
            let category = classify::category(path);
            let names: Vec<String> = tokens.keys().cloned().collect();
            let gap = gap_groups(&names, gaps);
            let mut qsize: Option<Option<f32>> = None;
            let mut candidates = BTreeMap::new();
            for (index, src) in indexes {
                let hits = index.search(&tokens, category, opts.top_k * 3);
                let mut cands: Vec<Candidate> = hits
                    .into_iter()
                    .map(|(i, name_score)| {
                        let d = &index.docs[i];
                        let q = *qsize.get_or_insert_with(|| mesh_size(query, path));
                        let c = mesh_size(src, &d.path);
                        let size_ratio = match (q, c) {
                            (Some(q), Some(c)) if q > 0.0 && c > 0.0 => Some(c / q),
                            _ => None,
                        };
                        // Halve the score at a 2.7x size difference; ignore when unknown.
                        let size_factor =
                            size_ratio.map_or(1.0, |r| (-(r.ln().abs()) * 0.7).exp().max(0.2));
                        Candidate {
                            source: d.source.clone(),
                            path: d.path.clone(),
                            score: name_score * (0.6 + 0.4 * size_factor),
                            name_score,
                            size_ratio,
                            editor_ids: d.editor_ids.clone(),
                        }
                    })
                    .collect();
                cands.sort_by(|a, b| b.score.total_cmp(&a.score));
                cands.truncate(opts.top_k);
                candidates.insert(index.label.clone(), cands);
            }
            let (decision, reason, chosen) = decide(&candidates, indexes, !gap.is_empty(), opts);
            let decision = match decision {
                Decision::Upscale if !gap.is_empty() => Decision::FindFanmade,
                d => d,
            };
            let reason = if decision == Decision::FindFanmade {
                format!(
                    "{reason}; known gap ({}), check the listed fan-made mods first",
                    gap.iter()
                        .map(|g| g.group.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else {
                reason
            };
            MatchRow {
                path: (*path).clone(),
                category,
                placements: u.map_or(0, |u| u.placements),
                editor_ids,
                gaps: gap.iter().map(|g| g.group.clone()).collect(),
                decision,
                reason,
                chosen,
                candidates,
                fan_mods: gap.iter().flat_map(|g| g.mods.clone()).collect(),
            }
        })
        .collect();
    rows.sort_by(|a, b| {
        b.placements
            .cmp(&a.placements)
            .then_with(|| a.path.cmp(&b.path))
    });
    rows
}

fn decide(
    candidates: &BTreeMap<String, Vec<Candidate>>,
    indexes: &[(&Index, &DataSource)],
    is_gap: bool,
    opts: &MatchOptions,
) -> (Decision, String, Option<Candidate>) {
    for (index, _) in indexes {
        let label = index.label.as_str();
        let threshold = if is_gap && !label.starts_with("fanmade") {
            opts.accept_gap
        } else {
            opts.accept
        };
        if let Some(best) = candidates.get(label).and_then(|c| c.first())
            && best.score >= threshold
        {
            // Fallout 76 reuses many Fallout 4 meshes under the same path.
            // Those are Fallout 4 assets already: take Fallout 4's file and
            // skip the conversion.
            if label == "fo76"
                && let Some((_, fo4)) = indexes.iter().find(|(i, _)| i.label == "fo4")
                && fo4.contains(&best.path)
            {
                let mut c = best.clone();
                c.source = "fo4".into();
                return (
                    Decision::Fo4,
                    format!(
                        "{} scored {:.2} in fo76 and Fallout 4 has the same file (threshold {:.2})",
                        best.path, best.score, threshold
                    ),
                    Some(c),
                );
            }
            let d = if label == "fo4" {
                Decision::Fo4
            } else if label == "fo76" {
                Decision::Fo76
            } else if label.starts_with("fanmade") {
                Decision::Fanmade
            } else {
                Decision::Fo4
            };
            return (
                d,
                format!(
                    "{} scored {:.2} (threshold {:.2})",
                    best.path, best.score, threshold
                ),
                Some(best.clone()),
            );
        }
    }
    (
        Decision::Upscale,
        format!("no candidate reached {:.2}", opts.accept),
        None,
    )
}

/// Flatten rows to CSV.
pub fn write_csv(rows: &[MatchRow], out: &mut impl std::io::Write) -> anyhow::Result<()> {
    let mut w = csv::Writer::from_writer(out);
    w.write_record([
        "path",
        "category",
        "placements",
        "editor_ids",
        "gaps",
        "decision",
        "best_source",
        "best_path",
        "best_score",
        "fo4_best",
        "fo4_score",
        "fo76_best",
        "fo76_score",
        "fan_mods",
        "reason",
    ])?;
    for r in rows {
        let best = |label: &str| r.candidates.get(label).and_then(|c| c.first());
        // The candidate the decision was made on, not the best score overall:
        // an earlier fan-made source wins over a higher-scoring later one.
        let chosen = r.chosen.as_ref();
        let fo4 = best("fo4");
        let fo76 = best("fo76");
        w.write_record([
            r.path.clone(),
            r.category.to_string(),
            r.placements.to_string(),
            r.editor_ids.join(" "),
            r.gaps.join(" "),
            r.decision.as_str().to_string(),
            chosen.map(|c| c.source.clone()).unwrap_or_default(),
            chosen.map(|c| c.path.clone()).unwrap_or_default(),
            chosen
                .map(|c| format!("{:.3}", c.score))
                .unwrap_or_default(),
            fo4.map(|c| c.path.clone()).unwrap_or_default(),
            fo4.map(|c| format!("{:.3}", c.score)).unwrap_or_default(),
            fo76.map(|c| c.path.clone()).unwrap_or_default(),
            fo76.map(|c| format!("{:.3}", c.score)).unwrap_or_default(),
            r.fan_mods
                .iter()
                .map(|m| format!("nexus:{} {}", m.nexus_id, m.name))
                .collect::<Vec<_>>()
                .join("; "),
            r.reason.clone(),
        ])?;
    }
    w.flush()?;
    Ok(())
}

/// A compact record per asset for a language-model review pass: the asset,
/// its names, and the candidates, asking which one (if any) is the same object.
pub fn review_prompt(r: &MatchRow) -> serde_json::Value {
    serde_json::json!({
        "asset": r.path,
        "editor_ids": r.editor_ids,
        "category": r.category,
        "placements": r.placements,
        "known_gap": r.gaps,
        "proposed": r.decision,
        "candidates": r.candidates,
        "question": "Which candidate, if any, depicts the same real-world object at a similar size and style? Answer with the candidate path or 'none', and one sentence why.",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn src_with(label: &str, files: &[&str]) -> (DataSource, std::path::PathBuf) {
        let dir = crate::testutil::tempdir();
        for f in files {
            let p = dir.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"not parsed").unwrap();
        }
        (DataSource::open(label, Path::new(&dir), true).unwrap(), dir)
    }

    #[test]
    fn meshes_the_game_never_uses_are_not_candidates() {
        use nnv_formats::plugin_write::{Node, Record, plugin, zstring};
        let (fo4, _d) = src_with(
            "fo4",
            &[
                "meshes/setdressing/toilet01.nif",
                "meshes/setdressing/toilet02.nif",
                "meshes/vehicles/car02hulk.nif",
                "meshes/clutter/toiletroll.nif",
                "meshes/armor/vault/vaultsuit_m.nif",
                "meshes/setdressing/toilet02_dest.nif",
            ],
        );
        let stat = |id: u32, model: &str| {
            Node::Record(
                Record::new(b"STAT", id)
                    .field(b"EDID", zstring(&format!("S{id:X}")).unwrap())
                    .field(b"MODL", zstring(model).unwrap()),
            )
        };
        let misc = Node::Record(
            Record::new(b"MISC", 0x803)
                .field(b"EDID", zstring("ToiletRoll").unwrap())
                .field(b"MODL", zstring("Clutter\\ToiletRoll.nif").unwrap()),
        );
        // Meshes named only by other fields: an armour addon's body and a
        // destruction stage of the placed toilet.
        let arma = Node::Record(
            Record::new(b"ARMA", 0x804)
                .field(b"EDID", zstring("AAVaultSuit").unwrap())
                .field(b"MOD2", zstring("Armor\\Vault\\VaultSuit_M.nif").unwrap()),
        );
        let refr = Node::Record(
            Record::new(b"REFR", 0x900)
                .field(b"NAME", 0x801u32.to_le_bytes().to_vec())
                .field(b"DATA", vec![0u8; 24]),
        );
        let bytes = plugin(
            "T",
            &[],
            0x1000,
            &[
                Node::Group {
                    label: *b"STAT",
                    kind: 0,
                    children: vec![
                        Node::Record(
                            Record::new(b"STAT", 0x801)
                                .field(b"EDID", zstring("S801").unwrap())
                                .field(b"MODL", zstring("SetDressing\\Toilet02.nif").unwrap())
                                .field(b"DMDL", zstring("SetDressing\\Toilet02_Dest.nif").unwrap()),
                        ),
                        stat(0x802, "Vehicles\\Car02Hulk.nif"),
                    ],
                },
                Node::Group {
                    label: *b"MISC",
                    kind: 0,
                    children: vec![misc],
                },
                Node::Group {
                    label: *b"ARMA",
                    kind: 0,
                    children: vec![arma],
                },
                Node::Group {
                    label: *b"CELL",
                    kind: 0,
                    children: vec![refr],
                },
            ],
        )
        .unwrap();
        let plugins = vec![esp::Plugin::parse("Fallout4.esm", &bytes).unwrap()];
        let i = Index::build(&fo4, &plugins, &default_aliases());
        let mut kept: Vec<&str> = i.docs.iter().map(|d| d.path.as_str()).collect();
        kept.sort();
        // toilet01: no record. car02hulk: a static never placed. The
        // placed toilet, its destruction stage, the armour addon's body and
        // the (unplaced) item stay.
        assert_eq!(
            kept,
            [
                "meshes/armor/vault/vaultsuit_m.nif",
                "meshes/clutter/toiletroll.nif",
                "meshes/setdressing/toilet02.nif",
                "meshes/setdressing/toilet02_dest.nif",
            ]
        );
        // Without plugins nothing can be told: all stay.
        assert_eq!(Index::build(&fo4, &[], &default_aliases()).len(), 6);
    }

    #[test]
    fn proposes_fo4_then_falls_back_through_the_order() {
        let (fo34, _d1) = src_with(
            "fo34",
            &[
                "meshes/fallout34/clutter/metalbarrel01.nif",
                "meshes/fallout34/architecture/strip/gomorrah01.nif",
                "meshes/fallout34/creatures/securitron/securitron.nif",
                "meshes/fallout34/clutter/sunsetsarsaparillacrate.nif",
            ],
        );
        let (fo4, _d2) = src_with(
            "fo4",
            &[
                "meshes/setdressing/barrels/metalbarrel01.nif",
                "meshes/setdressing/crates/woodcrate01.nif",
            ],
        );
        let (fo76, _d3) = src_with("fo76", &["meshes/setdressing/crates/sarsaparillacrate.nif"]);
        let aliases = default_aliases();
        let i4 = Index::build(&fo4, &[], &aliases);
        let i76 = Index::build(&fo76, &[], &aliases);
        let rows = run(
            &fo34,
            &[],
            &[(&i4, &fo4), (&i76, &fo76)],
            &default_gaps(),
            &aliases,
            &MatchOptions::default(),
        );
        let by: HashMap<_, _> = rows.iter().map(|r| (r.path.as_str(), r)).collect();

        let barrel = by["meshes/fallout34/clutter/metalbarrel01.nif"];
        assert_eq!(barrel.decision, Decision::Fo4, "{}", barrel.reason);
        assert_eq!(
            barrel.candidates["fo4"][0].path,
            "meshes/setdressing/barrels/metalbarrel01.nif"
        );

        let crate_ = by["meshes/fallout34/clutter/sunsetsarsaparillacrate.nif"];
        // Only part of the one-word name matches, so it is listed for review
        // but not accepted.
        assert_eq!(
            crate_.candidates["fo76"][0].path,
            "meshes/setdressing/crates/sarsaparillacrate.nif"
        );
        assert_eq!(crate_.decision, Decision::Upscale, "{}", crate_.reason);

        let gom = by["meshes/fallout34/architecture/strip/gomorrah01.nif"];
        assert_eq!(gom.decision, Decision::FindFanmade);
        assert!(gom.fan_mods.iter().any(|m| m.nexus_id == 55215));

        let sec = by["meshes/fallout34/creatures/securitron/securitron.nif"];
        assert_eq!(sec.gaps, vec!["securitron"]);
        assert!(sec.fan_mods.iter().any(|m| m.nexus_id == 52147));

        let mut csv_out = Vec::new();
        write_csv(&rows, &mut csv_out).unwrap();
        let text = String::from_utf8(csv_out).unwrap();
        assert!(text.lines().count() == 5 && text.contains("find_fanmade"));
    }

    #[test]
    fn a_fallout76_pick_that_fallout4_also_ships_is_a_fallout4_match() {
        let (fo34, _d1) = src_with("fo34", &["meshes/new_vegas/clutter/crate/cratelarge01.nif"]);
        let (fo4, _d2) = src_with("fo4", &["meshes/setdressing/crates/cratelarge01.nif"]);
        let (fo76, _d3) = src_with("fo76", &["meshes/setdressing/crates/cratelarge01.nif"]);
        let aliases = default_aliases();
        // FO4's own search proposes nothing here (as when its score missed),
        // but FO4 is still a source the FO76 pick is checked against.
        let (none, _d4) = src_with("fo4", &[]);
        let empty = Index::build(&none, &[], &aliases);
        let i76 = Index::build(&fo76, &[], &aliases);
        let rows = run(
            &fo34,
            &[],
            &[(&empty, &fo4), (&i76, &fo76)],
            &[],
            &aliases,
            &MatchOptions::default(),
        );
        let r = &rows[0];
        assert_eq!(r.decision, Decision::Fo4, "{}", r.reason);
        let c = r.chosen.as_ref().unwrap();
        assert_eq!(c.source, "fo4");
        assert_eq!(c.path, "meshes/setdressing/crates/cratelarge01.nif");
        assert!(r.reason.contains("Fallout 4 has the same file"));
    }

    #[test]
    fn fanmade_folder_candidates_win_for_gaps_and_its_plugins_are_ignored() {
        let (fo34, _d1) = src_with(
            "fo34",
            &["meshes/fallout34/armor/ncrranger/rangerarmor.nif"],
        );
        let (fo4, _d2) = src_with("fo4", &["meshes/armor/combatarmor/combatarmor.nif"]);
        let (fan, _d3) = src_with(
            "fanmade:68882",
            &[
                "meshes/ncrranger/rangerarmor.nif",
                "NCRRangerCombatArmor.esp",
            ],
        );
        assert!(
            !fan.contains("ncrrangercombatarmor.esp"),
            "fan-made plugins are not indexed"
        );
        let aliases = default_aliases();
        let i4 = Index::build(&fo4, &[], &aliases);
        let ifan = Index::build(&fan, &[], &aliases);
        let rows = run(
            &fo34,
            &[],
            &[(&i4, &fo4), (&ifan, &fan)],
            &default_gaps(),
            &aliases,
            &MatchOptions::default(),
        );
        assert_eq!(rows[0].decision, Decision::Fanmade, "{}", rows[0].reason);
    }

    #[test]
    fn ordinary_words_do_not_put_an_asset_in_a_gap() {
        let gaps = default_gaps();
        let groups = |t: &str| -> Vec<String> {
            gap_groups(&[t.to_string()], &gaps)
                .iter()
                .map(|g| g.group.clone())
                .collect()
        };
        assert!(groups("stranger").is_empty());
        assert!(groups("strangersign").is_empty());
        assert!(groups("victorybox").is_empty());
        assert_eq!(groups("ncrrangerarmor"), vec!["ncr_ranger"]);
        assert_eq!(groups("strangerranger"), vec!["ncr_ranger"]);
        assert_eq!(groups("victor"), vec!["securitron"]);
        assert_eq!(groups("victorhead"), vec!["securitron"]);
    }

    #[test]
    fn the_csv_names_the_candidate_the_decision_used() {
        // The first fan-made source passes the threshold; a later one scores
        // higher. Priority order wins, and the CSV must say the same.
        let (a, _da) = src_with("fanmade:1", &["meshes/a.nif"]);
        let (b, _db) = src_with("fanmade:2", &["meshes/b.nif"]);
        let aliases = default_aliases();
        let (ia, ib) = (
            Index::build(&a, &[], &aliases),
            Index::build(&b, &[], &aliases),
        );
        let cand = |source: &str, path: &str, score: f32| Candidate {
            source: source.into(),
            path: path.into(),
            score,
            name_score: score,
            size_ratio: None,
            editor_ids: vec![],
        };
        let candidates = BTreeMap::from([
            (
                "fanmade:1".to_string(),
                vec![cand("fanmade:1", "meshes/a.nif", 0.6)],
            ),
            (
                "fanmade:2".to_string(),
                vec![cand("fanmade:2", "meshes/b.nif", 0.9)],
            ),
        ]);
        let (decision, reason, chosen) = decide(
            &candidates,
            &[(&ia, &a), (&ib, &b)],
            true,
            &MatchOptions::default(),
        );
        assert_eq!(decision, Decision::Fanmade);
        assert!(reason.starts_with("meshes/a.nif"), "{reason}");
        let row = MatchRow {
            path: "meshes/x.nif".into(),
            category: "other",
            placements: 0,
            editor_ids: vec![],
            gaps: vec![],
            decision,
            reason,
            chosen,
            candidates,
            fan_mods: vec![],
        };
        let mut out = Vec::new();
        write_csv(&[row], &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let line = text.lines().nth(1).unwrap();
        assert!(line.contains(",fanmade:1,meshes/a.nif,0.600,"), "{line}");
    }
}
