//! Tangent-frame repair: normal maps light a surface through each vertex's
//! tangent and bitangent, and meshes converted between games often carry
//! frames that are missing, zero, swapped or flipped, which shows as wrong
//! or inverted shading under the game's lights.
//!
//! The frames are rebuilt from the UVs. On the 6 shapes of 4 real FO4
//! meshes checked, the stored "tangent" runs along +V (dP/dv) and the
//! "bitangent" along +U (dP/du) for every vertex where the UVs define them,
//! so that is the convention used here. A shape is rewritten only when a
//! clear share of its vertices disagree with the UVs; on the real meshes at
//! most 0.2% of vertices differ by more than 45 degrees, so artist-made
//! frames are left as they are.

use nnv_formats::geometry::{self, TriShape, attr};
use nnv_formats::nif::Nif;

/// What counts as broken.
#[derive(Debug, Clone)]
pub struct Options {
    /// A vertex is off when its stored tangent or bitangent differs from the
    /// UV-derived one by more than this many degrees.
    pub max_angle: f32,
    /// Rewrite a shape when more than this share of its vertices are off or
    /// have a zero-length frame.
    pub max_share: f32,
    /// Add tangent data to shapes that have UVs and normals but none.
    pub add_missing: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_angle: 45.0,
            max_share: 0.2,
            add_missing: false,
        }
    }
}

/// One shape's result.
#[derive(Debug, Clone, Default)]
pub struct ShapeReport {
    /// Block index.
    pub block: usize,
    /// Block type.
    pub kind: String,
    /// Vertex count.
    pub vertices: usize,
    /// Vertices whose UVs define a frame.
    pub measured: usize,
    /// Measured vertices whose stored frame is off by more than the limit.
    pub off: usize,
    /// Vertices whose stored tangent or bitangent has (almost) no length.
    pub degenerate: usize,
    /// ok, fixed, added, or why the shape was left alone.
    pub result: String,
    /// True when the shape was changed.
    pub changed: bool,
    /// How the stored frames compare with the UV directions, over judged
    /// vertices with a usable stored frame (see [`FrameFit`]).
    pub fit: Option<FrameFit>,
}

/// Which way round a shape's stored frames are. Each of the 8 assignments
/// of the UV directions (tangent along +/-V or +/-U, bitangent along the
/// other axis, either sign) is scored by the share of vertices where both
/// stored vectors are within the angle limit of it.
#[derive(Debug, Clone, Default)]
pub struct FrameFit {
    /// Share fitting the convention this tool writes (tangent +V, bitangent +U).
    pub ours: f32,
    /// The best-fitting assignment, e.g. `t+u b+v`.
    pub best: String,
    /// Its share.
    pub best_share: f32,
    /// Share where the bitangent is on the side of normal x tangent.
    pub right_handed: f32,
    /// Median angle of the stored tangent from +V and bitangent from +U.
    pub median_t: f32,
    pub median_b: f32,
}

fn frame_fit(shape: &TriShape, frames: &[Option<Frame>], limit: f32) -> Option<FrameFit> {
    let names = [
        "t+v b+u", "t+v b-u", "t-v b+u", "t-v b-u", "t+u b+v", "t+u b-v", "t-u b+v", "t-u b-v",
    ];
    let mut hits = [0usize; 8];
    let (mut n, mut rh) = (0usize, 0usize);
    let (mut at, mut ab) = (Vec::new(), Vec::new());
    for (v, f) in shape.vertices.iter().zip(frames) {
        let Some((fv, fu)) = f else { continue };
        let (t, b) = stored(shape, v);
        if len(t) < 0.5 || len(b) < 0.5 {
            continue;
        }
        n += 1;
        if dot(b, cross(v.normal, t)) > 0.0 {
            rh += 1;
        }
        at.push(angle_deg(t, *fv));
        ab.push(angle_deg(b, *fu));
        let neg = |x: [f32; 3]| [-x[0], -x[1], -x[2]];
        let cands = [
            (*fv, *fu),
            (*fv, neg(*fu)),
            (neg(*fv), *fu),
            (neg(*fv), neg(*fu)),
            (*fu, *fv),
            (*fu, neg(*fv)),
            (neg(*fu), *fv),
            (neg(*fu), neg(*fv)),
        ];
        for (k, (ct, cb)) in cands.iter().enumerate() {
            if angle_deg(t, *ct) <= limit && angle_deg(b, *cb) <= limit {
                hits[k] += 1;
            }
        }
    }
    if n == 0 {
        return None;
    }
    let share = |h: usize| h as f32 / n as f32;
    let (k, &h) = hits.iter().enumerate().max_by_key(|(_, h)| **h)?;
    let median = |mut x: Vec<f32>| {
        x.sort_by(f32::total_cmp);
        x[x.len() / 2]
    };
    Some(FrameFit {
        ours: share(hits[0]),
        best: names[k].to_string(),
        best_share: share(h),
        right_handed: share(rh),
        median_t: median(at),
        median_b: median(ab),
    })
}

type Frame = ([f32; 3], [f32; 3]);

/// The UV-derived frame of every vertex: (tangent along +V, bitangent along
/// +U), unit length and perpendicular to the vertex normal. `None` where the
/// UVs around the vertex do not define one (degenerate UVs, or mirrored
/// halves welded at the mirror line, whose directions cancel).
pub fn uv_frames(s: &TriShape) -> Vec<Option<Frame>> {
    let n = s.vertices.len();
    // Per vertex: summed U and V directions, and the summed weights.
    let mut du = vec![[0f32; 3]; n];
    let mut dv = vec![[0f32; 3]; n];
    let mut wsum = vec![0f32; n];
    for t in &s.triangles {
        let idx = t.map(|x| x as usize);
        if idx.iter().any(|&i| i >= n) {
            continue;
        }
        let [p0, p1, p2] = idx.map(|i| s.vertices[i].position);
        let [t0, t1, t2] = idx.map(|i| s.vertices[i].uv);
        let (e1, e2) = (sub(p1, p0), sub(p2, p0));
        let (s1, v1) = (t1[0] - t0[0], t1[1] - t0[1]);
        let (s2, v2) = (t2[0] - t0[0], t2[1] - t0[1]);
        let det = s1 * v2 - s2 * v1;
        if det.abs() < 1e-12 {
            continue;
        }
        // Per-triangle directions, normalized so big triangles do not
        // outweigh small ones; each corner adds them weighted by its angle.
        let u = norm(scale(sub(scale(e1, v2), scale(e2, v1)), 1.0 / det));
        let v = norm(scale(sub(scale(e2, s1), scale(e1, s2)), 1.0 / det));
        let p = [p0, p1, p2];
        for c in 0..3 {
            let a = sub(p[(c + 1) % 3], p[c]);
            let b = sub(p[(c + 2) % 3], p[c]);
            let (la, lb) = (len(a), len(b));
            if la == 0.0 || lb == 0.0 {
                continue;
            }
            let w = (dot(a, b) / (la * lb)).clamp(-1.0, 1.0).acos();
            let i = idx[c];
            du[i] = add(du[i], scale(u, w));
            dv[i] = add(dv[i], scale(v, w));
            wsum[i] += w;
        }
    }
    (0..n)
        .map(|i| {
            let nrm = norm(s.vertices[i].normal);
            if wsum[i] <= 0.0 || len(nrm) < 0.5 {
                return None;
            }
            // Directions that mostly cancel (mirror seams) are not trusted.
            let (lu, lv) = (len(du[i]), len(dv[i]));
            if lu < 0.25 * wsum[i] || lv < 0.25 * wsum[i] {
                return None;
            }
            let b = norm(sub(du[i], scale(nrm, dot(du[i], nrm))));
            let t = norm(sub(dv[i], scale(nrm, dot(dv[i], nrm))));
            if len(b) < 0.5 || len(t) < 0.5 {
                return None;
            }
            Some((t, b))
        })
        .collect()
}

/// The stored frame of a vertex: (tangent, bitangent).
fn stored(s: &TriShape, v: &geometry::Vertex) -> Frame {
    (v.tangent, [s.bitangent_x(v), v.bitangent_y, v.bitangent_z])
}

fn angle_deg(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (la, lb) = (len(a), len(b));
    if la == 0.0 || lb == 0.0 {
        return 180.0;
    }
    (dot(a, b) / (la * lb)).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Check every tangent-carrying shape of a FO4 mesh and rewrite the broken
/// ones in place. Shapes that pass are left byte for byte as they were.
pub fn mesh(nif: &mut Nif, opts: &Options) -> Vec<ShapeReport> {
    let mut out = Vec::new();
    for (block, shape) in geometry::shapes(nif) {
        let mut rep = ShapeReport {
            block,
            kind: nif.block_type(block).to_string(),
            ..Default::default()
        };
        let mut shape = match shape {
            Ok(s) => s,
            Err(e) => {
                rep.result = format!("unreadable: {e}");
                out.push(rep);
                continue;
            }
        };
        rep.vertices = shape.vertices.len();
        match check(&mut shape, opts, &mut rep) {
            Ok(true) => match geometry::store(nif, &shape) {
                Ok(()) => rep.changed = true,
                Err(e) => rep.result = format!("not written: {e}"),
            },
            Ok(false) => {}
            Err(e) => rep.result = e,
        }
        out.push(rep);
    }
    out
}

/// Fill `rep`; returns true when `shape` was changed.
fn check(shape: &mut TriShape, opts: &Options, rep: &mut ShapeReport) -> Result<bool, String> {
    let a = shape.attributes();
    if shape.vertices.is_empty() {
        return Err("no vertex data".into());
    }
    if a & attr::UV == 0 || a & attr::NORMAL == 0 {
        return Err("no UVs or normals".into());
    }
    let frames = uv_frames(shape);
    rep.measured = frames.iter().filter(|f| f.is_some()).count();
    if a & attr::TANGENT == 0 {
        if !opts.add_missing {
            return Err("no tangents (see --add-missing)".into());
        }
        shape.desc =
            geometry::layout_desc(a | attr::TANGENT).map_err(|e| format!("cannot add: {e}"))?;
        write_frames(shape, &frames, false);
        rep.result = "added".into();
        return Ok(true);
    }
    let limit = opts.max_angle.clamp(0.0, 180.0);
    rep.fit = frame_fit(shape, &frames, limit);
    // Only vertices whose UVs give a direction are judged: a zero frame
    // where the UVs give none (collapsed or unused UVs) is what Bethesda's
    // own effects and decals carry, and no rebuild could do better there.
    for (v, f) in shape.vertices.iter().zip(&frames) {
        let Some((ft, fb)) = f else { continue };
        let (t, b) = stored(shape, v);
        if len(t) < 0.5 || len(b) < 0.5 {
            rep.degenerate += 1;
        } else if angle_deg(b, *fb) > limit || !tangent_fits(t, *ft, *fb, v.normal, limit) {
            rep.off += 1;
        }
    }
    let bad = (rep.off + rep.degenerate) as f32;
    let base = rep.measured.max(1) as f32;
    if bad / base <= opts.max_share {
        rep.result = "ok".into();
        return Ok(false);
    }
    write_frames(shape, &frames, true);
    rep.result = "fixed".into();
    Ok(true)
}

/// Whether a stored tangent agrees with the UVs. Two forms pass: along +V
/// (what `write_frames` stores), or square to the normal and the +U
/// bitangent on +V's side. Bethesda's own meshes use the second: on 233 of
/// their meshes the bitangent sits within 0.7 degrees of +U for 90% of
/// shapes, while the tangent leans up to 70 degrees off +V where the UVs
/// are sheared, which is the shear angle itself.
fn tangent_fits(t: [f32; 3], ft: [f32; 3], fb: [f32; 3], normal: [f32; 3], limit: f32) -> bool {
    if angle_deg(t, ft) <= limit {
        return true;
    }
    let mut square = norm(cross(norm(normal), fb));
    if dot(square, ft) < 0.0 {
        square = scale(square, -1.0);
    }
    len(square) > 0.5 && angle_deg(t, square) <= limit
}

/// Write `frames` into the shape. Where a vertex has none, keep its stored
/// frame if `keep` and it is usable, else use any frame perpendicular to the
/// normal (the UVs do not say which way, so no direction is better).
fn write_frames(shape: &mut TriShape, frames: &[Option<Frame>], keep: bool) {
    let borrowed = from_neighbours(shape, frames);
    let new: Vec<(Frame, u32)> = shape
        .vertices
        .iter()
        .zip(frames.iter().zip(borrowed))
        .map(|(v, (f, nb))| {
            let (t, b) = stored(shape, v);
            let frame = match (f, nb) {
                (Some(f), _) => *f,
                (None, Some(f)) => f,
                _ if keep && len(t) >= 0.5 && len(b) >= 0.5 => (norm(t), norm(b)),
                _ => any_frame(norm(v.normal)),
            };
            // Bitangent X lives in the word after the position.
            (frame, shape.bitangent_x_raw(frame.1[0]))
        })
        .collect();
    for (v, ((t, b), raw)) in shape.vertices.iter_mut().zip(new) {
        v.tangent = t;
        v.bitangent_y = b[1];
        v.bitangent_z = b[2];
        v.w_raw = raw;
    }
}

/// For vertices without a UV frame (UVs collapsed to a point), the average
/// frame of the triangle neighbours that have one, made perpendicular to
/// the vertex's own normal.
fn from_neighbours(shape: &TriShape, frames: &[Option<Frame>]) -> Vec<Option<Frame>> {
    let n = frames.len();
    let mut sum = vec![([0f32; 3], [0f32; 3]); n];
    for t in &shape.triangles {
        let idx = t.map(|x| x as usize);
        if idx.iter().any(|&i| i >= n) {
            continue;
        }
        for &i in &idx {
            if frames[i].is_some() {
                continue;
            }
            for &j in &idx {
                if let Some((ft, fb)) = frames[j] {
                    sum[i] = (add(sum[i].0, ft), add(sum[i].1, fb));
                }
            }
        }
    }
    (0..n)
        .map(|i| {
            if frames[i].is_some() {
                return None;
            }
            let nrm = norm(shape.vertices[i].normal);
            let (t, b) = sum[i];
            let t = norm(sub(t, scale(nrm, dot(t, nrm))));
            let b = norm(sub(b, scale(nrm, dot(b, nrm))));
            (len(t) > 0.5 && len(b) > 0.5).then_some((t, b))
        })
        .collect()
}

fn any_frame(n: [f32; 3]) -> Frame {
    let axis = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t = norm(sub(axis, scale(n, dot(axis, n))));
    let b = cross(n, t);
    (t, b)
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f32; 3], k: f32) -> [f32; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn len(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = len(a);
    if l > 0.0 { scale(a, 1.0 / l) } else { a }
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use nnv_formats::fixtures::fo4_shape_mesh;

    /// A flat quad in the XY plane facing +Z, with u = x/2 + 1/2 and
    /// v = y/2 + 1/2; the fixture stores zero bitangents.
    fn quad() -> Vec<u8> {
        let n = [0.0, 0.0, 1.0];
        fo4_shape_mesh(
            &[
                ([-1.0, -1.0, 0.0], n),
                ([1.0, -1.0, 0.0], n),
                ([1.0, 1.0, 0.0], n),
                ([-1.0, 1.0, 0.0], n),
            ],
            &[[0, 1, 2], [0, 2, 3]],
        )
    }

    #[test]
    fn rebuilds_zero_frames_from_the_uvs_and_then_leaves_them() {
        let mut nif = Nif::parse(&quad()).unwrap();
        let rep = mesh(&mut nif, &Options::default());
        assert_eq!(rep.len(), 1);
        assert_eq!(rep[0].result, "fixed", "{:?}", rep[0]);
        assert_eq!(rep[0].degenerate, 4);
        let s = geometry::parse(&nif, rep[0].block).unwrap();
        for v in &s.vertices {
            let (t, b) = stored(&s, v);
            assert!(angle_deg(t, [0.0, 1.0, 0.0]) < 1.5, "tangent {t:?}");
            assert!(angle_deg(b, [1.0, 0.0, 0.0]) < 1.5, "bitangent {b:?}");
        }
        // A second pass finds nothing to do and changes nothing.
        let before = nif.to_bytes();
        let rep = mesh(&mut nif, &Options::default());
        assert_eq!(rep[0].result, "ok");
        assert!(!rep[0].changed);
        assert_eq!(nif.to_bytes(), before);
    }

    /// Sheared UVs: the tangent square to the bitangent, as Bethesda stores
    /// it, is 56 degrees off +V and still passes; one along -V does not.
    #[test]
    fn sheared_uvs_accept_a_tangent_square_to_the_bitangent() {
        let nif = Nif::parse(&quad()).unwrap();
        let mut s = geometry::parse(&nif, 1).unwrap();
        for v in &mut s.vertices {
            v.position[0] += 1.5 * v.position[1];
        }
        let n = s.vertices.len();
        let square = vec![Some(([0.0, 1.0, 0.0], [1.0, 0.0, 0.0])); n];
        write_frames(&mut s, &square, false);
        let ft = uv_frames(&s)[0].unwrap().0;
        assert!(angle_deg(ft, [0.0, 1.0, 0.0]) > 50.0, "{ft:?}");
        let mut rep = ShapeReport::default();
        assert_eq!(check(&mut s, &Options::default(), &mut rep), Ok(false));
        assert_eq!((rep.result.as_str(), rep.off), ("ok", 0));
        let flipped = vec![Some(([0.0, -1.0, 0.0], [1.0, 0.0, 0.0])); n];
        write_frames(&mut s, &flipped, false);
        let mut rep = ShapeReport::default();
        assert_eq!(check(&mut s, &Options::default(), &mut rep), Ok(true));
        assert_eq!(rep.off, n);
    }

    /// Largest and median angle between two shapes' frames, and the share
    /// of vertices over 45 degrees, over the vertices whose UVs define a
    /// frame (where they collapse to a point or line, any frame is as good
    /// as the texture there is a smear).
    fn compare(a: &TriShape, b: &TriShape) -> (f32, f32, f32) {
        let defined = uv_frames(b);
        let mut e: Vec<f32> = a
            .vertices
            .iter()
            .zip(&b.vertices)
            .zip(&defined)
            .filter(|(_, d)| d.is_some())
            .map(|((x, y), _)| {
                let ((t0, b0), (t1, b1)) = (stored(a, x), stored(b, y));
                angle_deg(t0, t1).max(angle_deg(b0, b1))
            })
            .collect();
        e.sort_by(|x, y| x.total_cmp(y));
        let over = e.iter().filter(|&&x| x > 45.0).count() as f32 / e.len() as f32;
        (e[e.len() - 1], e[e.len() / 2], over)
    }

    #[test]
    fn real_frames_pass_and_broken_ones_come_back_close() {
        let Some(dir) = std::env::var_os("NNV_REAL_SAMPLES") else {
            return;
        };
        let mut checked = 0;
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if !p.extension().is_some_and(|x| x.eq_ignore_ascii_case("nif")) {
                continue;
            }
            let bytes = std::fs::read(&p).unwrap();
            let mut nif = Nif::parse(&bytes).unwrap();
            if nif.bs_version() != 130 {
                continue;
            }
            // Real frames are left alone.
            let rep = mesh(&mut nif, &Options::default());
            for r in &rep {
                assert_eq!(r.result, "ok", "{}: {r:?}", p.display());
            }
            assert_eq!(nif.to_bytes(), bytes);
            for (block, orig) in geometry::shapes(&nif) {
                let orig = orig.unwrap();
                let name = format!("{} block {block}", p.display());
                // Three ways converted meshes break: swapped, zeroed, missing.
                for case in ["swapped", "zeroed", "missing"] {
                    let mut broken = orig.clone();
                    let raws: Vec<u32> = orig
                        .vertices
                        .iter()
                        .map(|v| orig.bitangent_x_raw(v.tangent[0]))
                        .collect();
                    for (v, raw) in broken.vertices.iter_mut().zip(raws) {
                        let b = [orig.bitangent_x(v), v.bitangent_y, v.bitangent_z];
                        match case {
                            "swapped" => {
                                v.w_raw = raw;
                                v.bitangent_y = v.tangent[1];
                                v.bitangent_z = v.tangent[2];
                                v.tangent = b;
                            }
                            _ => {
                                v.tangent = [0.0; 3];
                                v.bitangent_y = 0.0;
                                v.bitangent_z = 0.0;
                                v.w_raw = orig.bitangent_x_raw(0.0);
                            }
                        }
                    }
                    if case == "missing" {
                        broken.desc =
                            geometry::layout_desc(orig.attributes() & !attr::TANGENT).unwrap();
                    }
                    let mut n = nif.clone();
                    geometry::store(&mut n, &broken).unwrap();
                    let opts = Options {
                        add_missing: true,
                        ..Options::default()
                    };
                    let mut n = Nif::parse(&n.to_bytes()).unwrap();
                    let rep = mesh(&mut n, &opts);
                    let r = rep.iter().find(|r| r.block == block).unwrap();
                    let want = if case == "missing" { "added" } else { "fixed" };
                    assert_eq!(r.result, want, "{name} {case}: {r:?}");
                    let fixed = geometry::parse(&n, block).unwrap();
                    assert_eq!(fixed.desc, orig.desc, "{name} {case}");
                    let (max, median, over) = compare(&fixed, &orig);
                    eprintln!(
                        "{name} {case}: median {median:.1} max {max:.1} over45 {over:.4} measured {}/{}",
                        r.measured, r.vertices
                    );
                    assert!(median < 5.0, "{name} {case}: median {median}");
                    assert!(over < 0.01, "{name} {case}: {over} over 45 degrees");
                }
                checked += 1;
            }
        }
        assert!(checked > 0, "no FO4 shapes in NNV_REAL_SAMPLES");
    }
}
