//! Merge a language model's answers to `review.jsonl` back into
//! `matches.csv`.
//!
//! `nnv match` writes one question per asset to `review.jsonl`: which
//! candidate, if any, depicts the same object. The answers file has one JSON
//! object per line, `{"asset": ..., "answer": <candidate path or "none">,
//! "why": ...}` (`path`, `choice` and `reason` are accepted too). An answer
//! is only taken when it names one of that asset's candidates (by full path,
//! by trailing folders and name, or by a bare file name, each only when
//! exactly one candidate fits), so a made-up path cannot slip into the mod. "none" sends the asset down the replacement
//! order: to `find_fanmade` for the known gaps (NCR, Legion, Strip,
//! securitrons), otherwise to `upscale`.
//!
//! Every other column of the CSV, including hand edits, is kept; a `review`
//! column records what happened to each row.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, bail};
use nnv_formats::paths;
use serde::Deserialize;

/// The parts of a `matches.jsonl` row the merge needs.
#[derive(Debug, Deserialize)]
struct Row {
    path: String,
    #[serde(default)]
    gaps: Vec<String>,
    #[serde(default)]
    candidates: BTreeMap<String, Vec<Cand>>,
}

#[derive(Debug, Deserialize, Clone)]
struct Cand {
    source: String,
    path: String,
    #[serde(default)]
    score: f32,
}

/// One parsed answer.
#[derive(Debug, Clone)]
struct Answer {
    choice: Option<String>,
    why: String,
}

/// Counts of what the merge did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Summary {
    /// Answers that picked the proposed candidate.
    pub agreed: usize,
    /// Answers that picked another candidate, or none.
    pub changed: usize,
    /// Answers naming something that is not a candidate of that asset.
    pub rejected: usize,
    /// Answers for assets not in the table.
    pub unknown: usize,
}

fn read_answers(p: &Path) -> Result<(HashMap<String, Answer>, usize)> {
    let text = std::fs::read_to_string(p).with_context(|| p.display().to_string())?;
    let mut out = HashMap::new();
    let mut bad = 0;
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("{}:{}: not JSON ({e}); skipped", p.display(), n + 1);
                bad += 1;
                continue;
            }
        };
        let get = |keys: &[&str]| {
            keys.iter()
                .find_map(|k| v.get(*k).and_then(|x| x.as_str()))
                .map(|s| s.trim().to_string())
        };
        let Some(asset) = get(&["asset", "path"]) else {
            eprintln!("{}:{}: no asset; skipped", p.display(), n + 1);
            bad += 1;
            continue;
        };
        let raw = get(&["answer", "choice"]).unwrap_or_default();
        let choice = match raw.to_ascii_lowercase().as_str() {
            "" | "none" | "null" | "no match" => None,
            _ => Some(raw),
        };
        out.insert(
            paths::normalize(&asset),
            Answer {
                choice,
                why: get(&["why", "reason"]).unwrap_or_default(),
            },
        );
    }
    Ok((out, bad))
}

/// Find the candidate an answer names: by full path; else, when the answer
/// gives folders, by a unique candidate ending in exactly those folders and
/// name; else, for a bare file name, by a unique candidate with that name.
/// A path with other folders (the asset's own path, say) matches nothing.
fn resolve<'a>(row: &'a Row, answer: &str) -> Option<&'a Cand> {
    let all: Vec<&Cand> = row.candidates.values().flatten().collect();
    let want = paths::normalize(answer);
    if let Some(c) = all.iter().find(|c| paths::normalize(&c.path) == want) {
        return Some(c);
    }
    let tail = format!("/{want}");
    let by_name: Vec<&&Cand> = all
        .iter()
        .filter(|c| {
            let p = paths::normalize(&c.path);
            if want.contains('/') {
                p.ends_with(&tail)
            } else {
                p.rsplit('/').next() == Some(want.as_str())
            }
        })
        .collect();
    match by_name.as_slice() {
        [c] => Some(c),
        _ => None,
    }
}

fn decision_of(source: &str) -> &'static str {
    if source.starts_with("fanmade") {
        "fanmade"
    } else if source == "fo76" {
        "fo76"
    } else {
        "fo4"
    }
}

/// Merge `answers` into `matches_csv` (with the candidates from
/// `matches_jsonl`) and write the result to `out`.
pub fn merge(
    matches_csv: &Path,
    matches_jsonl: &Path,
    answers: &Path,
    out: &Path,
) -> Result<Summary> {
    let mut rows: HashMap<String, Row> = HashMap::new();
    let text = std::fs::read_to_string(matches_jsonl)
        .with_context(|| matches_jsonl.display().to_string())?;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let r: Row = serde_json::from_str(line)
            .with_context(|| format!("{}: bad row", matches_jsonl.display()))?;
        rows.insert(paths::normalize(&r.path), r);
    }
    let (answers, _bad) = read_answers(answers)?;

    let mut rd =
        csv::Reader::from_path(matches_csv).with_context(|| matches_csv.display().to_string())?;
    let mut header: Vec<String> = rd.headers()?.iter().map(str::to_string).collect();
    let col = |h: &[String], n: &str| h.iter().position(|x| x == n);
    let need = [
        "path",
        "decision",
        "best_source",
        "best_path",
        "best_score",
        "reason",
    ];
    for n in need {
        if col(&header, n).is_none() {
            bail!("{} has no `{n}` column", matches_csv.display());
        }
    }
    let rc = match col(&header, "review") {
        Some(i) => i,
        None => {
            header.push("review".into());
            header.len() - 1
        }
    };
    let [pc, dc, sc, bc, scc, rsc] = need.map(|n| col(&header, n).expect("checked"));
    let mut w = csv::Writer::from_path(out).with_context(|| out.display().to_string())?;
    w.write_record(&header)?;
    let mut sum = Summary::default();
    let mut seen = 0;
    for rec in rd.records() {
        let mut f: Vec<String> = rec?.iter().map(str::to_string).collect();
        f.resize(header.len(), String::new());
        let key = paths::normalize(&f[pc]);
        if let Some(a) = answers.get(&key) {
            seen += 1;
            let Some(row) = rows.get(&key) else {
                // matches.csv and matches.jsonl are from different runs.
                f[rc] =
                    "not merged: matches.jsonl lists no candidates for it (run match again)".into();
                sum.rejected += 1;
                w.write_record(&f)?;
                continue;
            };
            match &a.choice {
                Some(choice) => match resolve(row, choice) {
                    Some(c) => {
                        let same = paths::normalize(&f[bc]) == paths::normalize(&c.path);
                        f[dc] = decision_of(&c.source).into();
                        f[sc] = c.source.clone();
                        f[bc] = c.path.clone();
                        f[scc] = format!("{:.3}", c.score);
                        f[rsc] = format!("review: {}", a.why);
                        f[rc] = if same { "agreed" } else { "changed" }.into();
                        if same {
                            sum.agreed += 1;
                        } else {
                            sum.changed += 1;
                        }
                    }
                    None => {
                        f[rc] = format!("rejected: {choice} is not a candidate");
                        sum.rejected += 1;
                    }
                },
                None => {
                    let was_none = f[bc].is_empty();
                    f[dc] = if row.gaps.is_empty() {
                        "upscale"
                    } else {
                        "find_fanmade"
                    }
                    .into();
                    f[sc].clear();
                    f[bc].clear();
                    f[scc].clear();
                    f[rsc] = format!("review: none match: {}", a.why);
                    f[rc] = if was_none { "agreed" } else { "changed" }.into();
                    if was_none {
                        sum.agreed += 1;
                    } else {
                        sum.changed += 1;
                    }
                }
            }
        }
        w.write_record(&f)?;
    }
    w.flush()?;
    sum.unknown = answers.len().saturating_sub(seen);
    Ok(sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup(answers: &str) -> (std::path::PathBuf, String, Summary) {
        let dir = crate::testutil::tempdir();
        std::fs::write(
            dir.join("matches.csv"),
            "path,decision,best_source,best_path,best_score,reason,notes\n\
             meshes/a/barrel.nif,fo4,fo4,meshes/fo4/barrel01.nif,0.700,name,my note\n\
             meshes/a/ncrflag.nif,find_fanmade,,,,known gap,\n\
             meshes/a/crate.nif,fo76,fo76,meshes/76/crate.nif,0.600,name,\n\
             meshes/a/sign.nif,upscale,,,,nothing,\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("matches.jsonl"),
            [
                r#"{"path":"meshes/a/barrel.nif","gaps":[],"candidates":{"fo4":[{"source":"fo4","path":"meshes/fo4/barrel01.nif","score":0.7},{"source":"fo4","path":"meshes/fo4/barrel02.nif","score":0.6}]}}"#,
                r#"{"path":"meshes/a/ncrflag.nif","gaps":["ncr"],"candidates":{"fanmade:98945":[{"source":"fanmade:98945","path":"meshes/ncr/flag.nif","score":0.5}]}}"#,
                r#"{"path":"meshes/a/crate.nif","gaps":[],"candidates":{"fo76":[{"source":"fo76","path":"meshes/76/crate.nif","score":0.6}]}}"#,
                r#"{"path":"meshes/a/sign.nif","gaps":[],"candidates":{}}"#,
            ]
            .join("\n"),
        )
        .unwrap();
        std::fs::write(dir.join("answers.jsonl"), answers).unwrap();
        let sum = merge(
            &dir.join("matches.csv"),
            &dir.join("matches.jsonl"),
            &dir.join("answers.jsonl"),
            &dir.join("out.csv"),
        )
        .unwrap();
        let out = std::fs::read_to_string(dir.join("out.csv")).unwrap();
        (dir, out, sum)
    }

    #[test]
    fn a_path_with_other_folders_is_not_a_candidate() {
        let (_d, out, sum) = setup(
            &[
                // The asset's own path shares the candidate's file name only.
                r#"{"asset":"meshes/a/crate.nif","answer":"meshes/a/crate.nif"}"#,
                // Trailing folders that do match pick the candidate.
                r#"{"asset":"meshes/a/barrel.nif","answer":"fo4/barrel02.nif"}"#,
            ]
            .join("\n"),
        );
        assert_eq!((sum.rejected, sum.changed), (1, 1), "{out}");
        assert!(
            out.contains("rejected: meshes/a/crate.nif is not a candidate"),
            "{out}"
        );
        assert!(out.contains("meshes/fo4/barrel02.nif"), "{out}");
    }

    #[test]
    fn answers_for_assets_missing_from_the_candidate_list_are_flagged() {
        let dir = crate::testutil::tempdir();
        std::fs::write(
            dir.join("matches.csv"),
            "path,decision,best_source,best_path,best_score,reason\nmeshes/a/x.nif,upscale,,,,nothing\n",
        )
        .unwrap();
        std::fs::write(dir.join("matches.jsonl"), "").unwrap();
        std::fs::write(
            dir.join("answers.jsonl"),
            r#"{"asset":"meshes/a/x.nif","answer":"none"}"#,
        )
        .unwrap();
        let sum = merge(
            &dir.join("matches.csv"),
            &dir.join("matches.jsonl"),
            &dir.join("answers.jsonl"),
            &dir.join("out.csv"),
        )
        .unwrap();
        assert_eq!((sum.rejected, sum.unknown), (1, 0));
        let out = std::fs::read_to_string(dir.join("out.csv")).unwrap();
        assert!(out.contains("run match again"), "{out}");
    }

    #[test]
    fn answers_change_agree_reject_and_fall_back() {
        let (_d, out, sum) = setup(
            &[
                // Another candidate, named by file name only.
                r#"{"asset":"Meshes\\A\\Barrel.nif","answer":"barrel02.nif","why":"same size"}"#,
                // A fan-made pick.
                r#"{"asset":"meshes/a/ncrflag.nif","answer":"meshes/ncr/flag.nif","why":"NCR flag"}"#,
                // A made-up path.
                r#"{"path":"meshes/a/crate.nif","choice":"meshes/76/invented.nif"}"#,
                // None for an asset with no candidates: agrees with upscale.
                r#"{"asset":"meshes/a/sign.nif","answer":"none","why":"unique sign"}"#,
                r#"{"asset":"meshes/a/missing.nif","answer":"none"}"#,
                "not json",
            ]
            .join("\n"),
        );
        assert_eq!(
            sum,
            Summary {
                agreed: 1,
                changed: 2,
                rejected: 1,
                unknown: 1
            }
        );
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(
            lines[0],
            "path,decision,best_source,best_path,best_score,reason,notes,review"
        );
        assert_eq!(
            lines[1],
            "meshes/a/barrel.nif,fo4,fo4,meshes/fo4/barrel02.nif,0.600,review: same size,my note,changed"
        );
        assert_eq!(
            lines[2],
            "meshes/a/ncrflag.nif,fanmade,fanmade:98945,meshes/ncr/flag.nif,0.500,review: NCR flag,,changed"
        );
        assert!(lines[3].starts_with("meshes/a/crate.nif,fo76,fo76,meshes/76/crate.nif"));
        assert!(lines[3].ends_with("rejected: meshes/76/invented.nif is not a candidate"));
        assert!(lines[4].starts_with("meshes/a/sign.nif,upscale,"));
        assert!(lines[4].ends_with(",agreed"));
    }

    #[test]
    fn none_sends_known_gaps_to_fanmade_search_and_others_to_upscale() {
        let (_d, out, sum) = setup(
            &[
                r#"{"asset":"meshes/a/barrel.nif","answer":"none","why":"different"}"#,
                r#"{"asset":"meshes/a/ncrflag.nif","answer":"none"}"#,
            ]
            .join("\n"),
        );
        assert_eq!(sum.changed, 1);
        assert_eq!(sum.agreed, 1);
        assert!(out.contains(
            "meshes/a/barrel.nif,upscale,,,,review: none match: different,my note,changed"
        ));
        assert!(out.contains("meshes/a/ncrflag.nif,find_fanmade,,,,review: none match: ,,agreed"));
    }
}
