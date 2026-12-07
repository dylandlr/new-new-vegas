//! Polygon increase for meshes that got no replacement: curved subdivision of
//! Fallout 4 static shapes.
//!
//! Each level splits every triangle into four. The new vertex on an edge sits
//! on the cubic curve that PN triangles (Vlachos et al., 2001) put through the
//! edge's two vertices and normals, so round objects get rounder silhouettes
//! while flat faces stay flat. An edge is only curved where it is smooth: two
//! triangles share it and agree on the normals at both ends. Hard edges,
//! open borders and non-manifold edges get a straight midpoint, so the mesh
//! cannot crack. UV seams are safe because both sides compute the same point
//! from the same positions and normals.
//!
//! Hard edges between two faces (a can's rim) follow the crease instead: at
//! each end the curve's tangent runs from the crease's previous vertex to
//! its next (as in a Catmull-Rom spline), the same on both sides, so rims
//! get round without opening a gap, a straight run of crease stays straight
//! however its normals are smoothed, and a long edge next to a small
//! rounded corner barely moves.
//!
//! An edge stays straight when the curve would turn by more than
//! `max_angle` along it, or leave the straight line by more than half that
//! at either end. Those are almost always box corners with smoothed normals
//! or bevelled frame corners (on the real FO4 meshes tried, the outline of a
//! cigarette machine and the bezel of an alarm clock); curving them blows
//! flat panels into pillows and pinches rectangles. Later levels keep the
//! halves of a straight edge straight too.

use std::collections::{HashMap, HashSet};

use nnv_formats::geometry::{self, TriShape, Vertex, attr};
use nnv_formats::nif::Nif;

/// Settings.
#[derive(Debug, Clone)]
pub struct Options {
    /// Subdivision levels (each multiplies triangles by 4).
    pub levels: u32,
    /// Leave shapes with more triangles than this alone.
    pub max_triangles: usize,
    /// Skip a shape when no edge moves by more than this fraction of its
    /// size (half its bounding-box diagonal): it is flat or faceted and
    /// would only get heavier.
    pub min_bulge: f32,
    /// Keep an edge straight when its end normals differ by more than this
    /// many degrees.
    pub max_angle: f32,
    /// Also subdivide skinned shapes (armour, bodies, creatures).
    pub include_skinned: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            levels: 1,
            max_triangles: 20_000,
            min_bulge: 0.002,
            max_angle: 40.0,
            include_skinned: false,
        }
    }
}

/// What happened to one shape.
#[derive(Debug, Clone, Default)]
pub struct ShapeReport {
    /// Block index.
    pub block: usize,
    /// Block type.
    pub kind: String,
    /// Vertices and triangles before.
    pub before: (usize, usize),
    /// Vertices and triangles after (same as before when skipped).
    pub after: (usize, usize),
    /// Edges curved and kept straight in the first level.
    pub curved_edges: usize,
    /// Straight edges (hard, open or non-manifold) in the first level.
    pub straight_edges: usize,
    /// Smooth edges kept straight for their wide normal angle, first level.
    pub wide_edges: usize,
    /// Largest distance a new vertex moved off the straight midpoint, as a
    /// fraction of the shape's size (half its bounding-box diagonal).
    pub max_bulge: f32,
    /// Why the shape was left alone, if it was.
    pub skipped: Option<String>,
}

/// Subdivide every eligible shape of a mesh in place.
pub fn mesh(nif: &mut Nif, opts: &Options) -> Vec<ShapeReport> {
    let mut out = Vec::new();
    for (block, parsed) in geometry::shapes(nif) {
        let kind = nif.block_type(block).to_string();
        let mut rep = ShapeReport {
            block,
            kind: kind.clone(),
            ..Default::default()
        };
        let shape = match parsed {
            Ok(s) => s,
            Err(e) => {
                rep.skipped = Some(format!("unreadable: {e}"));
                out.push(rep);
                continue;
            }
        };
        rep.before = (shape.vertices.len(), shape.triangles.len());
        rep.after = rep.before;
        match shape_levels(&shape, &kind, opts, &mut rep) {
            Ok(Some(new)) => {
                if let Err(e) = geometry::store(nif, &new) {
                    rep.skipped = Some(format!("could not write: {e}"));
                } else {
                    rep.after = (new.vertices.len(), new.triangles.len());
                }
            }
            Ok(None) => {}
            Err(why) => rep.skipped = Some(why),
        }
        out.push(rep);
    }
    out
}

fn shape_levels(
    shape: &TriShape,
    kind: &str,
    opts: &Options,
    rep: &mut ShapeReport,
) -> Result<Option<TriShape>, String> {
    if kind != "BSTriShape" && kind != "BSSubIndexTriShape" {
        // LOD shapes list triangle counts per LOD level whose meaning is
        // undocumented.
        return Err(format!("{kind} not supported"));
    }
    let a = shape.attributes();
    if a & attr::SKINNED != 0 && !opts.include_skinned {
        return Err("skinned (see --include-skinned)".into());
    }
    let segmented = kind == "BSSubIndexTriShape";
    if segmented {
        // Check the segment data before doing any work.
        geometry::scale_segments(shape.tail(), shape.triangles.len(), 1)
            .map_err(|e| format!("segment data: {e}"))?;
    }
    if a & attr::NORMAL == 0 {
        return Err("no normals".into());
    }
    if shape.triangles.is_empty() {
        return Err("no geometry".into());
    }
    if shape.triangles.len() > opts.max_triangles {
        return Err(format!(
            "{} triangles, over the {} limit",
            shape.triangles.len(),
            opts.max_triangles
        ));
    }
    let mut cur = shape.clone();
    let mut done = 0u32;
    let mut forced = HashSet::new();
    let angle = opts.max_angle.clamp(0.0, 180.0).to_radians();
    let limits = (angle.cos(), (angle / 2.0).cos());
    for level in 0..opts.levels.max(1) {
        let (next, stats, next_forced) = one_level(&cur, &forced, limits);
        forced = next_forced;
        if level == 0 {
            rep.curved_edges = stats.curved;
            rep.straight_edges = stats.straight;
            rep.wide_edges = stats.wide;
            // Measured against the vertex extent, not the stored bounding
            // sphere: skinned shapes store radius 0.
            let r = extent(shape).max(f32::EPSILON);
            rep.max_bulge = stats.max_bulge / r;
            if rep.max_bulge < opts.min_bulge {
                return Err("flat: no smooth curved edges to round".into());
            }
        }
        if next.vertices.len() > u16::MAX as usize {
            if level == 0 {
                return Err(format!(
                    "would need {} vertices, over 65535",
                    next.vertices.len()
                ));
            }
            break;
        }
        cur = next;
        done += 1;
    }
    if segmented {
        // Each triangle became 4^levels consecutive ones, in order.
        let tail = geometry::scale_segments(shape.tail(), shape.triangles.len(), 4u32.pow(done))
            .map_err(|e| format!("segment data: {e}"))?;
        cur.set_tail(tail);
    }
    Ok(Some(cur))
}

/// Half the diagonal of the vertex bounding box.
fn extent(shape: &TriShape) -> f32 {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for v in &shape.vertices {
        for k in 0..3 {
            lo[k] = lo[k].min(v.position[k]);
            hi[k] = hi[k].max(v.position[k]);
        }
    }
    len(sub(hi, lo)) / 2.0
}

/// Edge counts of one level.
#[derive(Debug, Default)]
struct LevelStats {
    curved: usize,
    straight: usize,
    wide: usize,
    max_bulge: f32,
}

type Key = [u32; 3];

fn key(p: [f32; 3]) -> Key {
    // +0.0 and -0.0 are the same place.
    p.map(|c| if c == 0.0 { 0 } else { c.to_bits() })
}

struct EdgeInfo {
    count: usize,
    n0: [f32; 3],
    n1: [f32; 3],
    smooth: bool,
}

/// How an edge's new vertex is placed.
#[derive(Clone, Copy)]
enum Curve {
    /// Smooth edge: PN offset from the straight midpoint, PN normal.
    Smooth([f32; 3]),
    /// Hard edge (a crease such as a cylinder's rim): offset along the
    /// crease curve, both sides' normals averaged per side.
    Crease([f32; 3]),
}

impl Curve {
    fn offset(self) -> [f32; 3] {
        match self {
            Curve::Smooth(o) | Curve::Crease(o) => o,
        }
    }
}

/// Split every triangle into four. `forced` lists edges (by position) that
/// must stay straight; returns the same list for the next level. `limits`
/// are the cosines of the largest turn along an edge and of the largest
/// angle between an end's tangent and the edge.
fn one_level(
    s: &TriShape,
    forced: &HashSet<(Key, Key)>,
    (min_dot, min_end_dot): (f32, f32),
) -> (TriShape, LevelStats, HashSet<(Key, Key)>) {
    let verts = &s.vertices;
    // Distinct normals at each position, across split vertices.
    let mut normals_at: HashMap<Key, Vec<[f32; 3]>> = HashMap::new();
    for v in verts {
        let ns = normals_at.entry(key(v.position)).or_default();
        if !ns.iter().any(|&n| dot(n, v.normal) >= 0.999) {
            ns.push(v.normal);
        }
    }
    // Geometric edges: by position, across split vertices.
    let mut edges: HashMap<(Key, Key), EdgeInfo> = HashMap::new();
    let mut ends: HashMap<(Key, Key), ([f32; 3], [f32; 3])> = HashMap::new();
    for t in &s.triangles {
        for (i, j) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (va, vb) = (&verts[i as usize], &verts[j as usize]);
            let (ka, kb) = (key(va.position), key(vb.position));
            if ka == kb {
                continue;
            }
            let (k, n0, n1, p0, p1) = if ka < kb {
                ((ka, kb), va.normal, vb.normal, va.position, vb.position)
            } else {
                ((kb, ka), vb.normal, va.normal, vb.position, va.position)
            };
            ends.entry(k).or_insert((p0, p1));
            let e = edges.entry(k).or_insert(EdgeInfo {
                count: 0,
                n0,
                n1,
                smooth: true,
            });
            e.count += 1;
            if dot(e.n0, n0) < 0.999 || dot(e.n1, n1) < 0.999 {
                e.smooth = false;
            }
        }
    }
    // Crease lines: hard edges between exactly two triangles, by position.
    let mut pos_of: HashMap<Key, [f32; 3]> = HashMap::new();
    for v in verts {
        pos_of.entry(key(v.position)).or_insert(v.position);
    }
    let mut crease_nb: HashMap<Key, Vec<Key>> = HashMap::new();
    for (k, e) in &edges {
        if e.count == 2 && !e.smooth {
            crease_nb.entry(k.0).or_default().push(k.1);
            crease_nb.entry(k.1).or_default().push(k.0);
        }
    }
    let crease_end = |at: Key, other: Key, d: [f32; 3]| -> Option<[f32; 3]> {
        if normals_at[&at].len() != 2 {
            return None; // a corner, or not a clean crease
        }
        let [a, b] = crease_nb.get(&at)?.as_slice() else {
            return None; // the crease ends or branches here
        };
        let prev = if *a == other { *b } else { *a };
        crease_handle(d, sub(pos_of[&at], pos_of[&prev]))
    };
    let mut stats = LevelStats::default();
    let mut curve: HashMap<(Key, Key), Curve> = HashMap::new();
    for (k, e) in &edges {
        let (p0, p1) = ends[k];
        let d = sub(p1, p0);
        // Curve tangents at both ends, each pointing along the edge from
        // P0 to P1, scaled as cubic Bezier handles (a third of the edge).
        let handles = if e.count != 2 {
            None // open border or non-manifold
        } else if e.smooth {
            Some((
                tangent_in_plane(d, e.n0),
                scale(tangent_in_plane(scale(d, -1.0), e.n1), -1.0),
            ))
        } else {
            match (
                crease_end(k.0, k.1, d),
                crease_end(k.1, k.0, scale(d, -1.0)),
            ) {
                (Some(h0), Some(h1)) => Some((h0, scale(h1, -1.0))),
                _ => None, // a corner where three or more faces meet
            }
        };
        let Some((h0, h1)) = handles else {
            stats.straight += 1;
            continue;
        };
        let (t0, t1) = (normalize(h0, d), normalize(h1, d));
        let dn = normalize(d, d);
        if forced.contains(k)
            || dot(t0, t1) < min_dot
            || dot(t0, dn) < min_end_dot
            || dot(t1, dn) < min_end_dot
        {
            stats.wide += 1;
            continue;
        }
        // Cubic P0, P0 + h0, P1 - h1, P1 at t = 1/2:
        // (P0 + P1)/2 + 3/8 (h0 - h1).
        let off = scale(sub(h0, h1), 0.375);
        if len(off) < 1e-7 {
            stats.straight += 1;
            continue;
        }
        stats.curved += 1;
        curve.insert(
            *k,
            if e.smooth {
                Curve::Smooth(off)
            } else {
                Curve::Crease(off)
            },
        );
    }
    let mut next_forced: HashSet<(Key, Key)> = HashSet::new();

    let tangents = s.attributes() & attr::TANGENT != 0;
    let mut out = s.clone();
    out.triangles.clear();
    let mut mids: HashMap<(u16, u16), usize> = HashMap::new();
    let mut new_verts: Vec<Vertex> = Vec::new();
    let base = verts.len();
    let mut mid = |i: u16, j: u16, stats: &mut LevelStats| -> usize {
        let k = (i.min(j), i.max(j));
        if let Some(&m) = mids.get(&k) {
            return m;
        }
        let (mut a, mut b) = (&verts[i as usize], &verts[j as usize]);
        // Same order on both sides of a seam, so both compute the same point.
        if key(b.position) < key(a.position) {
            std::mem::swap(&mut a, &mut b);
        }
        let ek = (key(a.position), key(b.position));
        let c = curve.get(&ek).copied();
        let v = midpoint(s, a, b, c, tangents);
        if let Some(c) = c {
            stats.max_bulge = stats.max_bulge.max(len(c.offset()));
        } else if edges.get(&ek).is_some_and(|e| e.count == 2) {
            // Halves of a straight interior edge stay straight next level.
            let km = key(v.position);
            for (p, q) in [(ek.0, km), (km, ek.1)] {
                next_forced.insert((p.min(q), p.max(q)));
            }
        }
        let m = base + new_verts.len();
        new_verts.push(v);
        mids.insert(k, m);
        m
    };
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(s.triangles.len());
    for t in &s.triangles {
        let ab = mid(t[0], t[1], &mut stats);
        let bc = mid(t[1], t[2], &mut stats);
        let ca = mid(t[2], t[0], &mut stats);
        tris.push([ab, bc, ca]);
    }
    out.vertices.extend(new_verts);
    for (t, m) in s.triangles.iter().zip(&tris) {
        let [a, b, c] = t.map(|x| x as usize);
        let [ab, bc, ca] = *m;
        for tri in [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]] {
            // Indices above u16 only occur when the caller rejects the level.
            out.triangles
                .push(tri.map(|x| x.min(u16::MAX as usize) as u16));
        }
    }
    // Skinned shapes store no bounding sphere (radius 0); keep it that way.
    if out.radius > 0.0 {
        let mut r2 = out.radius * out.radius;
        for v in &out.vertices {
            let d = sub(v.position, out.center);
            r2 = r2.max(dot(d, d));
        }
        out.radius = r2.sqrt();
    }
    (out, stats, next_forced)
}

/// PN handle: the edge vector projected into the tangent plane of `n`, over 3.
fn tangent_in_plane(d: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    scale(sub(d, scale(n, dot(d, n))), 1.0 / 3.0)
}

/// Handle at a crease vertex, for the edge vector `d` leaving it and
/// `incoming`, the crease's previous edge arriving at it. The tangent is
/// `d + incoming`, the direction from the previous vertex to the next: on a
/// regular polygon that is the circle's tangent, on a straight run it is
/// the edge itself, and next to a much shorter edge it stays close to the
/// long one. The handle is `d` projected onto it, over 3.
fn crease_handle(d: [f32; 3], incoming: [f32; 3]) -> Option<[f32; 3]> {
    let t = add(d, incoming);
    let lt = len(t);
    if lt < 1e-6 * (len(d) + len(incoming)) || lt == 0.0 {
        return None; // the crease doubles back
    }
    let t = scale(t, 1.0 / lt);
    Some(scale(t, dot(d, t) / 3.0))
}

fn midpoint(s: &TriShape, a: &Vertex, b: &Vertex, curve: Option<Curve>, tangents: bool) -> Vertex {
    let (pa, pb, na, nb) = (a.position, b.position, a.normal, b.normal);
    let lin = scale(add(pa, pb), 0.5);
    let (position, normal) = match curve {
        Some(Curve::Smooth(off)) => {
            // PN triangles quadratic normal: n110 = N1 + N2 - v12 (P2 - P1),
            // v12 = 2 (P2 - P1).(N1 + N2) / |P2 - P1|^2; at the midpoint the
            // normal is N1 + N2 + n110 (normalised).
            let d = sub(pb, pa);
            let nsum = add(na, nb);
            let dd = dot(d, d);
            let n110 = if dd > 0.0 {
                normalize(sub(nsum, scale(d, 2.0 * dot(d, nsum) / dd)), nsum)
            } else {
                nsum
            };
            (add(lin, off), normalize(add(nsum, n110), na))
        }
        Some(Curve::Crease(off)) => (add(lin, off), normalize(add(na, nb), na)),
        None => (lin, normalize(add(na, nb), na)),
    };
    let mut v = *a;
    v.position = position;
    v.normal = normal;
    v.uv = [(a.uv[0] + b.uv[0]) * 0.5, (a.uv[1] + b.uv[1]) * 0.5];
    for k in 0..4 {
        v.color[k] = (a.color[k] as u16 + b.color[k] as u16).div_ceil(2) as u8;
    }
    v.eye = (a.eye + b.eye) * 0.5;
    if s.is_skinned() {
        (v.bone_weights, v.bone_indices) = blend_weights(a, b);
    }
    if tangents {
        let t = orthonormal(scale(add(a.tangent, b.tangent), 0.5), normal, a.tangent);
        v.tangent = t;
        let ba = [s.bitangent_x(a), a.bitangent_y, a.bitangent_z];
        let bb = [s.bitangent_x(b), b.bitangent_y, b.bitangent_z];
        let bt = orthonormal(scale(add(ba, bb), 0.5), normal, ba);
        v.w_raw = s.bitangent_x_raw(bt[0]);
        v.bitangent_y = bt[1];
        v.bitangent_z = bt[2];
    } else {
        // Without tangents the normal's fourth byte is still bitangent Y.
        v.bitangent_y = (a.bitangent_y + b.bitangent_y) * 0.5;
    }
    v
}

/// Bone weights halfway between two vertices: the average per bone, the
/// four heaviest kept, summing to 1.
fn blend_weights(a: &Vertex, b: &Vertex) -> ([f32; 4], [u8; 4]) {
    let mut acc: Vec<(u8, f32)> = Vec::with_capacity(8);
    for v in [a, b] {
        for k in 0..4 {
            let w = v.bone_weights[k];
            if w > 0.0 {
                let i = v.bone_indices[k];
                match acc.iter_mut().find(|(j, _)| *j == i) {
                    Some(e) => e.1 += w * 0.5,
                    None => acc.push((i, w * 0.5)),
                }
            }
        }
    }
    acc.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
    acc.truncate(4);
    let sum: f32 = acc.iter().map(|x| x.1).sum();
    let (mut w, mut idx) = ([0.0f32; 4], [0u8; 4]);
    for (k, (i, x)) in acc.iter().enumerate() {
        idx[k] = *i;
        w[k] = if sum > 0.0 { x / sum } else { 0.0 };
    }
    (w, idx)
}

/// `v` made perpendicular to `n` and unit length; `fallback` if degenerate.
fn orthonormal(v: [f32; 3], n: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    normalize(sub(v, scale(n, dot(n, v))), fallback)
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[cfg(test)]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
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

fn normalize(a: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l = len(a);
    if l > 1e-6 {
        scale(a, 1.0 / l)
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nnv_formats::fixtures::{fo4_cylinder, fo4_shape_mesh};

    /// An octahedron (radius 1) as one BSTriShape: either smooth (one vertex
    /// per corner, normal pointing outwards) or faceted (three copies per
    /// corner, face normals).
    fn octahedron(smooth: bool) -> Vec<u8> {
        let corners: [[f32; 3]; 6] = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let faces: [[usize; 3]; 8] = [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ];
        let mut verts: Vec<([f32; 3], [f32; 3])> = Vec::new();
        let mut tris: Vec<[u16; 3]> = Vec::new();
        if smooth {
            verts = corners.iter().map(|&c| (c, c)).collect();
            tris = faces.iter().map(|f| f.map(|i| i as u16)).collect();
        } else {
            for f in faces {
                let [p, q, r] = f.map(|i| corners[i]);
                let n = normalize(cross(sub(q, p), sub(r, p)), [0.0, 0.0, 1.0]);
                let base = verts.len() as u16;
                verts.extend([(p, n), (q, n), (r, n)]);
                tris.push([base, base + 1, base + 2]);
            }
        }
        fo4_shape_mesh(&verts, &tris)
    }

    fn closed(s: &TriShape) -> bool {
        let mut count: HashMap<(Key, Key), usize> = HashMap::new();
        for t in &s.triangles {
            for (i, j) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (a, b) = (
                    key(s.vertices[i as usize].position),
                    key(s.vertices[j as usize].position),
                );
                *count.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        count.values().all(|&c| c == 2)
    }

    #[test]
    fn cylinder_rims_and_sides_round_out_and_caps_stay_flat() {
        let mut nif = Nif::parse(&fo4_cylinder(12)).unwrap();
        let rep = mesh(&mut nif, &Options::default());
        assert_eq!(rep[0].skipped, None, "{:?}", rep[0]);
        let s = geometry::parse(&nif, 1).unwrap();
        assert!(closed(&s), "cracks along the rims");
        let mut rim_mids = 0;
        for v in &s.vertices {
            let r = (v.position[0].powi(2) + v.position[1].powi(2)).sqrt();
            if r > 0.9 {
                // On the side: the straight midpoint would be at 0.966.
                assert!(r > 0.995 && r < 1.002, "radius {r} at {:?}", v.position);
                if v.position[2].abs() > 0.49 {
                    rim_mids += 1;
                }
            }
            if v.normal[2].abs() > 0.99 {
                assert!(
                    (v.position[2].abs() - 0.5).abs() < 1e-3,
                    "cap left its plane"
                );
            }
        }
        // 12 rim points per ring, top and bottom, each on side and cap
        // (corners included): (12 + 12) * 2 * 2.
        assert_eq!(rim_mids, 96);

        // Two levels: still closed, rims closer to the true circle.
        let mut nif = Nif::parse(&fo4_cylinder(12)).unwrap();
        let opts = Options {
            levels: 2,
            ..Options::default()
        };
        mesh(&mut nif, &opts);
        let s = geometry::parse(&nif, 1).unwrap();
        assert!(closed(&s));
        for v in &s.vertices {
            let r = (v.position[0].powi(2) + v.position[1].powi(2)).sqrt();
            if r > 0.9 {
                assert!(r > 0.997 && r < 1.002, "radius {r} at level 2");
            }
        }
    }

    #[test]
    fn smooth_octahedron_bulges_towards_a_sphere_without_cracks() {
        let mut nif = Nif::parse(&octahedron(true)).unwrap();
        let rep = mesh(&mut nif, &any_angle(1));
        assert_eq!(rep.len(), 1);
        let r = &rep[0];
        assert_eq!(r.skipped, None, "{r:?}");
        assert_eq!(r.before, (6, 8));
        assert_eq!(r.after, (18, 32)); // 12 edges add 12 vertices
        assert_eq!(r.curved_edges, 12);
        // The written file parses and every new vertex moved outwards.
        let bytes = nif.to_bytes();
        let back = Nif::parse(&bytes).unwrap();
        let s = geometry::parse(&back, 1).unwrap();
        for v in &s.vertices[6..] {
            let d = len(v.position);
            // Straight midpoint is at 0.707; the curve pushes it out.
            assert!(d > 0.75 && d < 1.05, "distance {d}");
            let n = v.normal;
            assert!(dot(normalize(v.position, n), n) > 0.97, "normal points out");
        }
        assert!(s.radius >= 1.0);
        assert!(closed(&s), "open or cracked edges");
    }

    /// Options that curve every smooth edge, for the 90-degree octahedron.
    fn any_angle(levels: u32) -> Options {
        Options {
            levels,
            max_angle: 180.0,
            ..Options::default()
        }
    }

    #[test]
    fn shapes_without_a_bounding_sphere_are_measured_by_their_size() {
        // Skinned FO4 shapes store a bounding radius of 0. The flat check
        // must still work, and the radius must stay 0.
        let zero_radius = || {
            let mut nif = Nif::parse(&octahedron(true)).unwrap();
            let (_, s) = geometry::shapes(&nif).into_iter().next().unwrap();
            let mut s = s.unwrap();
            s.radius = 0.0;
            geometry::store(&mut nif, &s).unwrap();
            nif
        };
        // The midpoints move about 0.29 on a shape 1.73 across (0.17).
        let mut nif = zero_radius();
        let strict = Options {
            min_bulge: 0.5,
            ..any_angle(1)
        };
        let rep = mesh(&mut nif, &strict);
        assert!(
            rep[0].max_bulge > 0.1 && rep[0].max_bulge < 0.25,
            "{:?}",
            rep[0]
        );
        assert!(rep[0].skipped.as_deref().unwrap_or("").starts_with("flat"));
        let mut nif = zero_radius();
        let rep = mesh(&mut nif, &any_angle(1));
        assert!(rep[0].skipped.is_none(), "{:?}", rep[0]);
        let s = geometry::parse(&nif, rep[0].block).unwrap();
        assert_eq!(s.radius, 0.0);
    }

    #[test]
    fn faceted_shapes_are_left_alone() {
        let mut nif = Nif::parse(&octahedron(false)).unwrap();
        let before = nif.to_bytes();
        let rep = mesh(&mut nif, &any_angle(1));
        assert!(
            rep[0].skipped.as_deref().unwrap_or("").starts_with("flat"),
            "{:?}",
            rep[0]
        );
        assert_eq!(rep[0].curved_edges, 0);
        assert_eq!(nif.to_bytes(), before);
    }

    #[test]
    fn wide_angle_edges_stay_straight_at_every_level() {
        // The octahedron's corner normals are 90 degrees apart: with a
        // 40-degree limit nothing may move, at any level.
        let mut nif = Nif::parse(&octahedron(true)).unwrap();
        let opts = Options {
            max_angle: 40.0,
            min_bulge: 0.0,
            levels: 2,
            ..Options::default()
        };
        let rep = mesh(&mut nif, &opts);
        assert_eq!(rep[0].wide_edges, 12, "{:?}", rep[0]);
        assert_eq!(rep[0].curved_edges, 0);
        let s = geometry::parse(&nif, 1).unwrap();
        for v in &s.vertices {
            let p = v.position;
            // Every point stays on the flat faces: |x| + |y| + |z| = 1.
            let l1 = p[0].abs() + p[1].abs() + p[2].abs();
            assert!((l1 - 1.0).abs() < 2e-3, "{p:?} left the faces");
        }
        // The default limit also leaves it alone (skipped as flat).
        let mut nif = Nif::parse(&octahedron(true)).unwrap();
        let rep = mesh(&mut nif, &Options::default());
        assert!(rep[0].skipped.is_some());
    }

    #[test]
    fn bone_weights_blend_and_keep_the_four_heaviest() {
        let a = Vertex {
            bone_weights: [0.5, 0.3, 0.2, 0.0],
            bone_indices: [1, 2, 3, 0],
            ..Vertex::default()
        };
        let b = Vertex {
            bone_weights: [0.6, 0.25, 0.1, 0.05],
            bone_indices: [1, 4, 5, 6],
            ..Vertex::default()
        };
        let (w, i) = blend_weights(&a, &b);
        // Bone 1: 0.55, bone 2: 0.15, bone 4: 0.125, bone 3: 0.1 (5 and 6 drop).
        assert_eq!(i, [1, 2, 4, 3]);
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!((w[0] - 0.55 / 0.925).abs() < 1e-6);
    }

    #[test]
    fn real_skinned_segmented_shapes_subdivide_if_present() {
        let Some(dir) = std::env::var_os("NNV_REAL_SAMPLES") else {
            return;
        };
        let opts = Options {
            include_skinned: true,
            min_bulge: 0.0,
            ..Options::default()
        };
        let mut done = 0;
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if !p.extension().is_some_and(|x| x.eq_ignore_ascii_case("nif")) {
                continue;
            }
            let mut nif = Nif::parse(&std::fs::read(&p).unwrap()).unwrap();
            if nif.bs_version() != 130 {
                continue;
            }
            for r in mesh(&mut nif, &opts) {
                if r.kind == "BSSubIndexTriShape" && r.skipped.is_none() {
                    let back = Nif::parse(&nif.to_bytes()).unwrap();
                    let s = geometry::parse(&back, r.block).unwrap();
                    assert_eq!(s.triangles.len(), r.before.1 * 4);
                    geometry::scale_segments(s.tail(), s.triangles.len(), 1)
                        .expect("segment ranges add up after subdividing");
                    for v in &s.vertices {
                        let sum: f32 = v.bone_weights.iter().sum();
                        assert!((sum - 1.0).abs() < 0.01, "weights sum to {sum}");
                    }
                    done += 1;
                }
            }
        }
        assert!(done > 0, "no segmented shape subdivided");
    }

    #[test]
    fn two_levels_and_limits() {
        let mut nif = Nif::parse(&octahedron(true)).unwrap();
        let rep = mesh(&mut nif, &any_angle(2));
        assert_eq!(rep[0].after.1, 128);
        let mut nif = Nif::parse(&octahedron(true)).unwrap();
        let opts = Options {
            max_triangles: 4,
            ..any_angle(1)
        };
        let rep = mesh(&mut nif, &opts);
        assert!(rep[0].skipped.as_deref().unwrap().contains("limit"));
    }
}
