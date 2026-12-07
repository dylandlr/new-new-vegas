//! Step 4 of the replacement order: textures with no better replacement get
//! more pixels. Colour maps can go through an external AI upscaler (for
//! example Real-ESRGAN's `realesrgan-ncnn-vulkan`); normal maps and
//! smooth/spec maps always use bicubic resampling, because AI models trained
//! on photos invent detail that is wrong for data maps. Normals are
//! renormalized after resampling. Alpha is resampled separately.
//!
//! The result is written at the original path in the output folder, with a
//! full mip chain, in the same block-compression family as the input (BC7
//! becomes BC3 or BC1: there is no BC7 encoder here).

use crate::classify;
use crate::vfs::DataSource;
use anyhow::{Context, Result, bail};
use nnv_formats::dds::{Dds, Format, Image, MipFilter};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::process::Command;

/// An external upscaler: program plus argument template with `{in}` and
/// `{out}` (PNG paths) and `{scale}`.
#[derive(Debug, Clone)]
pub struct External {
    /// Program to run.
    pub exe: PathBuf,
    /// Arguments, split on spaces before substitution (so paths with spaces work).
    pub args: String,
    /// The scale the model produces (Real-ESRGAN x4 models: 4).
    pub model_scale: u32,
}

/// Settings.
#[derive(Debug, Clone)]
pub struct Options {
    /// Enlarge by this factor (power of two).
    pub scale: u32,
    /// Never exceed this edge length.
    pub max_edge: u32,
    /// AI upscaler for colour maps; bicubic when absent.
    pub external: Option<External>,
    /// Scratch folder for PNG files.
    pub work: PathBuf,
}

/// What happened to one texture.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Row {
    /// Texture path.
    pub path: String,
    /// `diffuse`, `normal`, `specular`...
    pub role: String,
    /// Size before.
    pub from: (u32, u32),
    /// Size after.
    pub to: (u32, u32),
    /// Format written.
    pub format: String,
    /// `ai`, `bicubic` or `skipped`.
    pub method: String,
    /// Notes and errors.
    pub notes: Vec<String>,
}

/// The format to write an upscaled texture in, keeping the input's sRGB
/// flag so it samples as bright as before.
fn output_format(input: Format, img: &Image, role: &str) -> (Format, Option<String>) {
    let (f, note) = output_format_plain(input, img, role);
    (f.with_srgb(input.is_srgb()), note)
}

fn output_format_plain(input: Format, img: &Image, role: &str) -> (Format, Option<String>) {
    let alpha = img.pixels().any(|p| p[3] < 255);
    let f = match input {
        Format::Bc1 | Format::Bc1Srgb if !alpha => Format::Bc1,
        Format::Bc1
        | Format::Bc1Srgb
        | Format::Bc2
        | Format::Bc2Srgb
        | Format::Bc3
        | Format::Bc3Srgb => Format::Bc3,
        Format::Bc4 => Format::Bc4,
        Format::Bc5 | Format::Bc5Snorm => Format::Bc5,
        Format::Bc7 | Format::Bc7Srgb => {
            let f = if role == "normal" {
                Format::Bc5
            } else if alpha {
                Format::Bc3
            } else {
                Format::Bc1
            };
            return (
                f,
                Some(format!("BC7 written as {} (no BC7 encoder)", f.name())),
            );
        }
        Format::Rgba8
        | Format::Rgba8Srgb
        | Format::Bgra8
        | Format::Bgra8Srgb
        | Format::Bgrx8
        | Format::Bgr8 => Format::Rgba8,
        other => {
            let f = if alpha { Format::Bc3 } else { Format::Bc1 };
            return (f, Some(format!("{} written as {}", other.name(), f.name())));
        }
    };
    (f, None)
}

/// Bicubic enlarge, then renormalize the tangent-space normal in RG(B).
pub fn upscale_normal(img: &Image, w: u32, h: u32) -> Image {
    let mut out = img.resize_cubic(w, h);
    for p in out.pixels_mut() {
        let x = p[0] as f32 / 127.5 - 1.0;
        let y = p[1] as f32 / 127.5 - 1.0;
        let z2 = (1.0 - x * x - y * y).max(0.0);
        let len = (x * x + y * y + z2).sqrt().max(1e-6);
        let q = |v: f32| ((v / len + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
        p[0] = q(x);
        p[1] = q(y);
        p[2] = q(z2.sqrt());
    }
    out
}

fn write_png(path: &Path, img: &Image) -> Result<()> {
    let f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut e = png::Encoder::new(f, img.width, img.height);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let rgb: Vec<u8> = img.pixels().flat_map(|p| [p[0], p[1], p[2]]).collect();
    e.write_header()?.write_image_data(&rgb)?;
    Ok(())
}

fn read_png(path: &Path) -> Result<Image> {
    let d = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path)?));
    let mut r = d.read_info()?;
    let mut buf = vec![0; r.output_buffer_size().context("PNG too large")?];
    let info = r.next_frame(&mut buf)?;
    if info.bit_depth != png::BitDepth::Eight {
        bail!(
            "upscaler wrote a {:?}-bit PNG; 8-bit expected",
            info.bit_depth
        );
    }
    let px = &buf[..info.buffer_size()];
    let data: Vec<u8> = match info.color_type {
        png::ColorType::Rgb => px
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect(),
        png::ColorType::Rgba => px.to_vec(),
        png::ColorType::Grayscale => px.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::GrayscaleAlpha => px
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[0], c[0], c[1]])
            .collect(),
        png::ColorType::Indexed => bail!("indexed PNG from upscaler"),
    };
    Ok(Image {
        width: info.width,
        height: info.height,
        data,
    })
}

fn run_external(x: &External, img: &Image, work: &Path, tag: &str) -> Result<Image> {
    std::fs::create_dir_all(work)?;
    let inp = work.join(format!("{tag}-in.png"));
    let outp = work.join(format!("{tag}-out.png"));
    write_png(&inp, img)?;
    let args: Vec<String> = x
        .args
        .split_whitespace()
        .map(|a| {
            a.replace("{in}", &inp.to_string_lossy())
                .replace("{out}", &outp.to_string_lossy())
                .replace("{scale}", &x.model_scale.to_string())
        })
        .collect();
    let st = Command::new(&x.exe)
        .args(&args)
        .output()
        .with_context(|| format!("running {}", x.exe.display()))?;
    if !st.status.success() {
        bail!(
            "upscaler failed: {}",
            String::from_utf8_lossy(&st.stderr).trim()
        );
    }
    let up = read_png(&outp)?;
    std::fs::remove_file(&inp).ok();
    std::fs::remove_file(&outp).ok();
    Ok(up)
}

/// Upscale one texture of `src` and write it under `out`.
pub fn one(src: &DataSource, path: &str, out: &Path, opts: &Options) -> Row {
    let role = classify::texture_role(path).to_string();
    let mut row = Row {
        path: path.to_string(),
        role: role.clone(),
        ..Default::default()
    };
    let res = (|| -> Result<()> {
        let (bytes, from_mod) = crate::vfs::read_mod_first(out, src, path)?;
        let d = Dds::parse(&bytes)?;
        if from_mod {
            // Written by an earlier step (lightfix) or an earlier run.
            // Nothing to compare with: upscaling again could double it.
            let orig = match src.read(path) {
                Err(_) => {
                    row.method = "skipped".into();
                    row.notes.push(
                        "only the mod folder has this texture, so it can't be told whether it \
                         is already upscaled (move it out of the mod folder to upscale it)"
                            .into(),
                    );
                    return Ok(());
                }
                Ok(b) => match Dds::parse(&b) {
                    Ok(o) => o,
                    Err(e) => {
                        row.method = "skipped".into();
                        row.notes.push(format!(
                            "the original doesn't parse ({e}), so it can't be told whether the \
                             mod folder's copy is already upscaled"
                        ));
                        return Ok(());
                    }
                },
            };
            if d.info.width > orig.info.width || d.info.height > orig.info.height {
                row.method = "skipped".into();
                row.notes
                    .push("already upscaled in the mod folder (delete it there to redo)".into());
                return Ok(());
            }
            row.notes.push("started from the mod folder's copy".into());
        }
        if d.info.cubemap || d.info.depth > 1 || d.info.array_size > 1 {
            row.method = "skipped".into();
            row.notes.push("cubemap, volume or array".into());
            return Ok(());
        }
        let img = d.decode(0, 0)?;
        row.from = (img.width, img.height);
        let edge = img.width.max(img.height);
        let mut scale = opts.scale.max(1);
        while scale > 1 && edge * scale > opts.max_edge {
            scale /= 2;
        }
        if scale <= 1 {
            row.method = "skipped".into();
            row.notes
                .push(format!("already {edge} px (max {})", opts.max_edge));
            return Ok(());
        }
        let (w, h) = (img.width * scale, img.height * scale);
        let colour = matches!(role.as_str(), "diffuse" | "glow" | "skin" | "gradient");
        let up = if role == "normal" {
            row.method = "bicubic".into();
            upscale_normal(&img, w, h)
        } else if let (true, Some(x)) = (colour, &opts.external) {
            row.method = "ai".into();
            let tag = format!(
                "{:016x}",
                nnv_formats::ba2::hash_string(path) as u64 ^ (path.len() as u64) << 32
            );
            let mut rgb = run_external(x, &img, &opts.work, &tag)?;
            if (rgb.width, rgb.height) != (w, h) {
                rgb = rgb.resize_cubic(w, h);
            }
            let a = img.resize_cubic(w, h);
            for (p, q) in rgb.pixels_mut().zip(a.pixels()) {
                p[3] = q[3];
            }
            rgb
        } else {
            row.method = "bicubic".into();
            img.resize_cubic(w, h)
        };
        row.to = (w, h);
        let (f, note) = output_format(d.info.format, &up, &role);
        if let Some(n) = note {
            row.notes.push(n);
        }
        row.format = f.name();
        let filter = match role.as_str() {
            "normal" => MipFilter::Normal,
            _ if colour => MipFilter::Srgb,
            _ => MipFilter::Linear,
        };
        let bytes = Dds::encode(&up, f, filter, true)?;
        crate::vfs::write_atomic(out, path, &bytes)
    })();
    if let Err(e) = res {
        row.method = "failed".into();
        row.notes.push(format!("{e:#}"));
    }
    row
}

/// Texture paths from a list file or an `inventory.csv` (rows flagged `low_res`).
pub fn read_list(p: &Path) -> Result<Vec<String>> {
    if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("csv")) {
        let mut r = csv::Reader::from_path(p)?;
        let h = r.headers()?.clone();
        let col = |n: &str| {
            h.iter()
                .position(|x| x == n)
                .with_context(|| format!("{} has no `{n}` column", p.display()))
        };
        let (pc, ic, kc) = (col("path")?, col("issues")?, col("kind")?);
        let mut out = Vec::new();
        for rec in r.records() {
            let rec = rec?;
            if rec.get(kc) == Some("texture")
                && rec
                    .get(ic)
                    .is_some_and(|i| i.split(' ').any(|x| x == "low_res"))
            {
                out.push(rec.get(pc).unwrap_or("").to_string());
            }
        }
        Ok(dedupe(out))
    } else {
        Ok(dedupe(
            std::fs::read_to_string(p)?
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.starts_with('#'))
                .map(str::to_string)
                .collect(),
        ))
    }
}

/// Normalized paths in first-seen order, each once: two workers on the
/// same file would race on its output.
fn dedupe(paths: Vec<String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    paths
        .into_iter()
        .map(|p| nnv_formats::paths::normalize(&p))
        .filter(|p| !p.is_empty() && seen.insert(p.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::tempdir;

    fn put(root: &Path, rel: &str, bytes: &[u8]) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    }

    #[test]
    fn srgb_textures_stay_srgb() {
        let opaque = Image::filled(8, 8, [200, 100, 50, 255]);
        let clear = Image::filled(8, 8, [200, 100, 50, 10]);
        for (input, img, want) in [
            (Format::Bc1Srgb, &opaque, Format::Bc1Srgb),
            (Format::Bc1Srgb, &clear, Format::Bc3Srgb),
            (Format::Bc7Srgb, &opaque, Format::Bc1Srgb),
            (Format::Bc1, &opaque, Format::Bc1),
            (Format::Rgba8Srgb, &opaque, Format::Rgba8Srgb),
        ] {
            let (f, _) = output_format(input, img, "diffuse");
            assert_eq!(f, want, "{input:?}");
            // The flag must survive into the written file.
            let bytes = Dds::encode(img, f, MipFilter::Srgb, true).unwrap();
            assert_eq!(Dds::parse(&bytes).unwrap().info.format, want);
        }
        assert_eq!(
            output_format(Format::Bc7Srgb, &opaque, "normal").0,
            Format::Bc5
        );
    }

    #[test]
    fn bicubic_upscale_keeps_format_family_and_normals_unit_length() {
        let dir = tempdir();
        let d = Image::from_fn(64, 32, |x, y| [(x * 4) as u8, (y * 8) as u8, 100, 255]);
        put(
            &dir,
            "textures/a/wall_d.dds",
            &Dds::encode(&d, Format::Bc1, MipFilter::Srgb, true).unwrap(),
        );
        let n = Image::from_fn(64, 64, |x, _| {
            if x < 32 {
                [128, 128, 255, 255]
            } else {
                [200, 128, 230, 255]
            }
        });
        put(
            &dir,
            "textures/a/wall_n.dds",
            &Dds::encode(&n, Format::Bc5, MipFilter::Normal, true).unwrap(),
        );
        put(
            &dir,
            "textures/a/big_d.dds",
            &Dds::encode(
                &Image::filled(2048, 4, [9, 9, 9, 255]),
                Format::Bc1,
                MipFilter::Srgb,
                false,
            )
            .unwrap(),
        );
        let src = DataSource::open("t", &dir, true).unwrap();
        let out = dir.join("out");
        let opts = Options {
            scale: 4,
            max_edge: 2048,
            external: None,
            work: dir.join("work"),
        };

        let r = one(&src, "textures/a/wall_d.dds", &out, &opts);
        assert_eq!(
            (r.method.as_str(), r.to, r.format.as_str()),
            ("bicubic", (256, 128), "BC1"),
            "{r:?}"
        );
        let got = Dds::parse(&std::fs::read(out.join("textures/a/wall_d.dds")).unwrap()).unwrap();
        assert_eq!(
            (got.info.width, got.info.height, got.info.mip_count),
            (256, 128, 9)
        );

        let r = one(&src, "textures/a/wall_n.dds", &out, &opts);
        assert_eq!(
            (r.role.as_str(), r.format.as_str()),
            ("normal", "BC5"),
            "{r:?}"
        );
        let up = upscale_normal(&n, 128, 128);
        for p in up.pixels() {
            let v = [p[0], p[1], p[2]].map(|c| c as f32 / 127.5 - 1.0);
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            assert!((len - 1.0).abs() < 0.03, "{p:?}");
        }

        let r = one(&src, "textures/a/big_d.dds", &out, &opts);
        assert_eq!(r.method, "skipped");
    }

    /// The external path with `cp` standing in for the AI model (same size
    /// out as in, so the tool's own resize to the target is exercised).
    #[cfg(unix)]
    #[test]
    fn external_upscaler_round_trips_through_png_and_keeps_alpha() {
        let dir = tempdir();
        let d = Image::from_fn(32, 32, |x, y| {
            [
                (x * 8) as u8,
                (y * 8) as u8,
                50,
                if x < 16 { 255 } else { 0 },
            ]
        });
        put(
            &dir,
            "textures/a/sign_d.dds",
            &Dds::encode(&d, Format::Rgba8, MipFilter::Srgb, false).unwrap(),
        );
        let src = DataSource::open("t", &dir, true).unwrap();
        let out = dir.join("out");
        let ext = External {
            exe: "cp".into(),
            args: "{in} {out}".into(),
            model_scale: 4,
        };
        let opts = Options {
            scale: 2,
            max_edge: 4096,
            external: Some(ext),
            work: dir.join("work"),
        };
        let r = one(&src, "textures/a/sign_d.dds", &out, &opts);
        assert_eq!(
            (r.method.as_str(), r.to, r.format.as_str()),
            ("ai", (64, 64), "RGBA8"),
            "{r:?}"
        );
        let img = Dds::parse(&std::fs::read(out.join("textures/a/sign_d.dds")).unwrap())
            .unwrap()
            .decode(0, 0)
            .unwrap();
        assert_eq!(img.get(4, 4)[3], 255);
        assert_eq!(img.get(60, 4)[3], 0);
        assert!(
            std::fs::read_dir(dir.join("work"))
                .unwrap()
                .next()
                .is_none(),
            "scratch PNGs removed"
        );
    }

    #[test]
    fn mod_only_copies_are_left_alone_and_lists_are_deduplicated() {
        let dir = tempdir();
        let game = dir.join("game");
        std::fs::create_dir_all(&game).unwrap();
        let out = dir.join("out");
        let bytes = Dds::encode(
            &Image::filled(32, 32, [90, 90, 90, 255]),
            Format::Bc1,
            MipFilter::Srgb,
            true,
        )
        .unwrap();
        put(&out, "textures/new/only_d.dds", &bytes);
        let src = DataSource::open("t", &game, true).unwrap();
        let opts = Options {
            scale: 2,
            max_edge: 4096,
            external: None,
            work: dir.join("work"),
        };
        let r = one(&src, "textures/new/only_d.dds", &out, &opts);
        assert_eq!(r.method, "skipped", "{r:?}");
        assert!(r.notes[0].contains("only the mod folder"), "{r:?}");
        assert_eq!(
            std::fs::read(out.join("textures/new/only_d.dds")).unwrap(),
            bytes,
            "left as it was"
        );

        let list = dir.join("list.txt");
        std::fs::write(
            &list,
            "Textures\\A\\B_d.dds\n# note\ntextures/a/b_d.dds\n\ntextures/a/c_d.dds\n",
        )
        .unwrap();
        assert_eq!(
            read_list(&list).unwrap(),
            ["textures/a/b_d.dds", "textures/a/c_d.dds"]
        );
    }
}
