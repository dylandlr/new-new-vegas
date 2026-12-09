//! Reusing a Fallout 4 mesh's collision on another mesh.
//!
//! Meshes ported from Fallout 76 come out of the converter without collision
//! (`--no-collision`), so the player walks through them. When the Fallout 34
//! original of the same object has Fallout 4 collision, [`take`] lifts it and
//! [`give`] attaches it to the port's root node.
//!
//! Layouts (nif.xml, checked on real FO4 meshes): `bhkNPCollisionObject` is
//! 14 bytes (target ptr, flags u16, data ref, body id u32); its data is a
//! `bhkPhysicsSystem` or `bhkRagdollSystem` (u32 size + a self-contained
//! Havok blob, no refs). The collision ref is the last field of NiAVObject.
//!
//! Only the simple, safe case is handled: one collision object in the
//! original, on the root or on a node reached through untransformed nodes,
//! in a mesh without animation controllers. Anything else is refused with a
//! reason, because collision moved to a node with another transform would
//! sit in the wrong place.

use crate::nif::{Nif, read_net_name, skip_av_object};
use crate::reader::{Reader, Writer};
use crate::{Error, Result};

/// BSXFlags bits that describe collision and physics (nif.xml: bit 1 enable
/// collision / bHavok, bit 6 bDynamic, bit 7 bArticulated). On real FO4
/// meshes: a movable alarm clock has 0xC2, an animated machine 0x8B.
pub const BSX_COLLISION_BITS: u32 = 0x2 | 0x40 | 0x80;

/// A collision lifted from a mesh.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Collision {
    /// `bhkNPCollisionObject` flags.
    pub flags: u16,
    /// Body id.
    pub body_id: u32,
    /// `bhkPhysicsSystem` or `bhkRagdollSystem`.
    pub data_type: String,
    /// Raw body of the data block.
    pub data: Vec<u8>,
    /// The original's BSXFlags value, if it had one.
    pub bsx: Option<u32>,
}

const NODE_TYPES: &[&str] = &[
    "NiNode",
    "BSFadeNode",
    "BSLeafAnimNode",
    "BSMultiBoundNode",
    "BSOrderedNode",
    "BSValueNode",
];

const SHAPE_TYPES: &[&str] = &[
    "BSTriShape",
    "BSSubIndexTriShape",
    "BSMeshLODTriShape",
    "BSDynamicTriShape",
];

/// Nodes that bounds walk into but collision is never moved onto: their
/// children start where an NiNode's do (they only add fields after).
const WALK_ONLY_NODE_TYPES: &[&str] = &[
    "NiSwitchNode",
    "NiBillboardNode",
    "NiLODNode",
    "BSBlastNode",
    "BSDamageStage",
];

/// NiAVObject flags bit 0: not drawn.
fn hidden(nif: &Nif, i: usize) -> bool {
    read_net_name(&nif.blocks[i], nif.bs_version(), nif.block_type(i))
        .ok()
        .and_then(|(_, at)| nif.blocks[i].get(at..at + 4))
        .is_some_and(|f| f[0] & 1 != 0)
}

fn is_node(nif: &Nif, i: usize) -> bool {
    NODE_TYPES.contains(&nif.block_type(i))
}

fn is_animated(nif: &Nif) -> bool {
    (0..nif.blocks.len()).any(|i| {
        let t = nif.block_type(i);
        t.ends_with("Controller") || t == "NiControllerManager"
    })
}

/// Translation, rotation (row by row) and scale of a node or shape.
fn transform(nif: &Nif, i: usize) -> Result<([f32; 3], [f32; 9], f32)> {
    let (_, after_net) = read_net_name(&nif.blocks[i], nif.bs_version(), nif.block_type(i))?;
    let mut r = Reader::new(&nif.blocks[i]);
    r.seek(after_net + 4)?; // NiAVObject flags (u32 on FO4)
    let t = r.vec3()?;
    let mut m = [0f32; 9];
    for x in &mut m {
        *x = r.f32()?;
    }
    Ok((t, m, r.f32()?))
}

fn rotation_is_identity(m: &[f32; 9]) -> bool {
    let want = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    m.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-4)
}

/// Bounds `[min x, min y, min z, max x, max y, max z]` of a FO4 mesh's
/// shapes in root space: each shape's bounding sphere, moved and scaled by
/// the nodes above it. `None` when a node or shape is rotated (which way
/// round the stored rotation applies is not something to guess at here), or
/// no shape has a bounding sphere (skinned shapes store radius 0).
pub fn placed_bounds(nif: &Nif) -> Option<[f32; 6]> {
    let root = root(nif).ok()?;
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    let mut seen = vec![false; nif.blocks.len()];
    let mut stack = vec![(root, [0f32; 3], 1f32)];
    while let Some((i, pt, ps)) = stack.pop() {
        if std::mem::replace(&mut seen[i], true) {
            continue;
        }
        let (t, m, s) = transform(nif, i).ok()?;
        if !rotation_is_identity(&m) {
            return None;
        }
        let wt = [0, 1, 2].map(|k| pt[k] + ps * t[k]);
        let ws = ps * s;
        if is_node(nif, i) {
            for c in node_layout(nif, i).ok()?.children {
                if c >= 0 && (c as usize) < nif.blocks.len() {
                    let c = c as usize;
                    if is_node(nif, c) || SHAPE_TYPES.contains(&nif.block_type(c)) {
                        stack.push((c, wt, ws));
                    }
                }
            }
        } else {
            let b = &nif.blocks[i];
            let (_, after_net) = read_net_name(b, nif.bs_version(), nif.block_type(i)).ok()?;
            let at = skip_av_object(b, after_net, nif.bs_version()).ok()?;
            let mut r = Reader::new(b);
            r.seek(at).ok()?;
            let c = r.vec3().ok()?;
            let radius = r.f32().ok()?;
            if radius.is_finite() && radius > 0.0 {
                for k in 0..3 {
                    let wc = wt[k] + ws * c[k];
                    lo[k] = lo[k].min(wc - ws * radius);
                    hi[k] = hi[k].max(wc + ws * radius);
                }
            }
        }
    }
    (lo[0] <= hi[0]).then_some([lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]])
}

/// Vertex bounds `[min x, min y, min z, max x, max y, max z]` of a FO4
/// mesh in root space (the root's own transform included): every readable
/// shape's vertices through the transforms of the nodes above it and its
/// own. A transform maps `v` to `t + s * R v` with `R` read row by row, the
/// convention Mesh Converter uses to build collision (`world()` in its
/// convert_models.py). Left out: editor markers (shapes named
/// `EditorMarker...`), anything flagged hidden (damage-stage debris), and
/// skinned shapes (drawn through their bones, not the node path). Switch
/// and billboard nodes are walked into (every child of a switch counts).
/// `None` when no shape is left.
pub fn placed_vertex_bounds(nif: &Nif) -> Option<[f32; 6]> {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for w in placed_vertices(nif)? {
        for k in 0..3 {
            lo[k] = lo[k].min(w[k]);
            hi[k] = hi[k].max(w[k]);
        }
    }
    (lo[0] <= hi[0]).then_some([lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]])
}

/// Every vertex as placed, by the same rules as [`placed_vertex_bounds`].
/// `None` when a transform can't be read.
pub fn placed_vertices(nif: &Nif) -> Option<Vec<[f32; 3]>> {
    placed_mesh(nif).map(|(v, _)| v)
}

/// Vertices as placed, and triangles as indices into them.
pub type PlacedMesh = (Vec<[f32; 3]>, Vec<[u32; 3]>);

/// Every vertex as placed and the triangles over them (indices into the
/// returned vertices), by the same rules as [`placed_vertex_bounds`].
pub fn placed_mesh(nif: &Nif) -> Option<PlacedMesh> {
    mesh_through(nif, true)
}

/// [`placed_mesh`] the way the game places it: without the root's own
/// transform. Fallout 4 ignores a placed object's root translation (seen
/// in game on the water tower), and a root turn on a static looks ignored
/// too (the Microscope01 original's 180-degree root yaw doesn't show
/// against its NV placements; not yet checked in game).
pub fn placed_mesh_in_game(nif: &Nif) -> Option<PlacedMesh> {
    mesh_through(nif, false)
}

/// Bounds of [`placed_mesh_in_game`].
pub fn placed_vertex_bounds_in_game(nif: &Nif) -> Option<[f32; 6]> {
    let (v, _) = placed_mesh_in_game(nif)?;
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for w in v {
        for k in 0..3 {
            lo[k] = lo[k].min(w[k]);
            hi[k] = hi[k].max(w[k]);
        }
    }
    (lo[0] <= hi[0]).then_some([lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]])
}

fn mesh_through(nif: &Nif, with_root: bool) -> Option<PlacedMesh> {
    type Affine = ([f32; 9], [f32; 3]);
    let shapes: std::collections::HashMap<usize, crate::geometry::TriShape> =
        crate::geometry::shapes(nif)
            .into_iter()
            .filter_map(|(i, s)| s.ok().map(|s| (i, s)))
            .collect();
    let mul = |a: &[f32; 9], b: &[f32; 9]| -> [f32; 9] {
        let mut m = [0f32; 9];
        for r in 0..3 {
            for c in 0..3 {
                m[r * 3 + c] = (0..3).map(|k| a[r * 3 + k] * b[k * 3 + c]).sum();
            }
        }
        m
    };
    let apply = |(m, t): &Affine, v: [f32; 3]| -> [f32; 3] {
        [0, 1, 2].map(|r| t[r] + (0..3).map(|k| m[r * 3 + k] * v[k]).sum::<f32>())
    };
    let root = root(nif).ok()?;
    let mut out = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut seen = vec![false; nif.blocks.len()];
    let identity: Affine = ([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0; 3]);
    let mut stack = vec![(root, identity)];
    let walk = |i: usize| is_node(nif, i) || WALK_ONLY_NODE_TYPES.contains(&nif.block_type(i));
    while let Some((i, parent)) = stack.pop() {
        if std::mem::replace(&mut seen[i], true) {
            continue;
        }
        if i != root && hidden(nif, i) {
            continue;
        }
        let (t, r, s) = if i == root && !with_root {
            ([0.0; 3], identity.0, 1.0)
        } else {
            transform(nif, i).ok()?
        };
        let world: Affine = (mul(&parent.0, &r.map(|x| x * s)), apply(&parent, t));
        if walk(i) {
            for c in node_layout(nif, i).ok()?.children {
                if c >= 0 && (c as usize) < nif.blocks.len() {
                    let c = c as usize;
                    if walk(c) || SHAPE_TYPES.contains(&nif.block_type(c)) {
                        stack.push((c, world));
                    }
                }
            }
        } else if let Some(sh) = shapes.get(&i) {
            if sh.is_skinned() {
                continue;
            }
            let name = read_net_name(&nif.blocks[i], nif.bs_version(), nif.block_type(i))
                .ok()
                .and_then(|(n, _)| nif.string(n))
                .unwrap_or("");
            if name.to_ascii_lowercase().starts_with("editormarker") {
                continue;
            }
            let base = out.len() as u32;
            let n = sh.vertices.len();
            out.extend(sh.vertices.iter().map(|v| apply(&world, v.position)));
            tris.extend(
                sh.triangles
                    .iter()
                    .filter(|t| t.iter().all(|&k| (k as usize) < n))
                    .map(|t| t.map(|k| base + k as u32)),
            );
        }
    }
    Some((out, tris))
}

/// Extra data types that mark where actors sit, lie or lean (nif.xml).
const MARKER_TYPES: [&str; 2] = ["BSFurnitureMarkerNode", "BSFurnitureMarker"];

/// Copy the furniture markers on `from`'s root onto `to`'s root, where
/// `to` has none of that type: without them nobody can use a replaced
/// chair or bed. Marker positions stay in the root's space, so they fit
/// when `to` stands where `from` does. Returns how many were copied.
pub fn carry_markers(from: &Nif, to: &mut Nif) -> Result<usize> {
    let extras = |nif: &Nif| -> Result<Vec<usize>> {
        let r = root(nif)?;
        let l = node_layout(nif, r)?;
        let mut rd = Reader::new(&nif.blocks[r]);
        rd.seek(8)?;
        let mut v = Vec::new();
        for _ in 0..l.n_extra {
            let e = rd.i32()?;
            if e >= 0 && (e as usize) < nif.blocks.len() {
                v.push(e as usize);
            }
        }
        Ok(v)
    };
    let have: Vec<String> = extras(to)?
        .into_iter()
        .map(|e| to.block_type(e).to_string())
        .collect();
    let mut copied = 0;
    for e in extras(from)? {
        let ty = from.block_type(e);
        if !MARKER_TYPES.contains(&ty) || have.iter().any(|h| h == ty) {
            continue;
        }
        let mut body = from.blocks[e].clone();
        if body.len() < 4 {
            continue;
        }
        // The name is an index into the string table: carry the string.
        let idx = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
        if let Some(name) = from.string(idx) {
            let name = name.to_string();
            let i = match to.strings.iter().position(|s| *s == name) {
                Some(i) => i,
                None => {
                    to.strings.push(name);
                    to.strings.len() - 1
                }
            };
            body[0..4].copy_from_slice(&(i as u32).to_le_bytes());
        }
        let x = add_block(to, ty, body);
        let r = root(to)?;
        let l = node_layout(to, r)?;
        let b = &mut to.blocks[r];
        let at = 8 + 4 * l.n_extra;
        b[4..8].copy_from_slice(&(l.n_extra as u32 + 1).to_le_bytes());
        b.splice(at..at, (x as i32).to_le_bytes());
        copied += 1;
    }
    Ok(copied)
}

/// Add `d` to the root node's translation, which moves everything under
/// it, collision attached to the root included (whether Fallout 4 honours
/// a root translation on a placed object is for an in-game check).
pub fn shift_root(nif: &mut Nif, d: [f32; 3]) -> Result<()> {
    let root = root(nif)?;
    let at = node_layout(nif, root)?.transform;
    shift_block(nif, root, at, d)
}

/// Add `d` (root space) to the translation of each node and shape directly
/// under the root, leaving the root and anything attached to it (its
/// collision) where it is. Refused when the root is rotated.
pub fn shift_children(nif: &mut Nif, d: [f32; 3]) -> Result<()> {
    let root = root(nif)?;
    let (_, m, s) = transform(nif, root)?;
    if !rotation_is_identity(&m) || s.abs() < 1e-6 {
        return Err(Error::invalid("the root is rotated or scaled to 0"));
    }
    let local = d.map(|v| v / s);
    for c in node_layout(nif, root)?.children {
        if c < 0 || c as usize >= nif.blocks.len() {
            continue;
        }
        let c = c as usize;
        if is_node(nif, c) {
            let at = node_layout(nif, c)?.transform;
            shift_block(nif, c, at, local)?;
        } else if SHAPE_TYPES.contains(&nif.block_type(c)) {
            let (_, after_net) =
                read_net_name(&nif.blocks[c], nif.bs_version(), nif.block_type(c))?;
            shift_block(nif, c, after_net + 4, local)?;
        }
    }
    Ok(())
}

/// Move everything under the root, collision included, by `t + R v`
/// (`R` row by row, as in [`placed_vertex_bounds`]): a new node named
/// `NNVAlign` with that transform takes the root's children and its
/// collision object, and becomes the root's only child. The root keeps its
/// own transform, extra data (BSXFlags) and controllers. Fallout 4 ignores
/// a placed object's root translation (seen in game), which is why the
/// root itself isn't moved. Refused when the root's own transform isn't
/// the identity. Returns the new node's index.
pub fn wrap_children(nif: &mut Nif, t: [f32; 3], r: [f32; 9]) -> Result<usize> {
    let root = root(nif)?;
    let l = node_layout(nif, root)?;
    // Under a moved, turned or scaled root the shift would be in another
    // space, and the game's handling of a root transform is uncertain.
    if !identity_transform(nif, root, l.transform)? {
        return Err(Error::invalid("the root node is moved, rotated or scaled"));
    }
    let bs = nif.bs_version();
    let flags = {
        let (_, after_net) = read_net_name(&nif.blocks[root], bs, nif.block_type(root))?;
        read_i32(&nif.blocks[root], after_net)? as u32
    };
    let coll = read_i32(&nif.blocks[root], l.collision)?;
    let name = nif.strings.len() as u32;
    nif.strings.push("NNVAlign".into());
    let mut w = Writer::new();
    w.u32(name).u32(0).i32(-1);
    w.u32(flags);
    for v in t {
        w.f32(v);
    }
    for v in r {
        w.f32(v);
    }
    w.f32(1.0).i32(coll);
    w.u32(l.children.len() as u32);
    for &c in &l.children {
        w.i32(c);
    }
    let node = add_block(nif, "NiNode", w.into_inner());
    // The root: no collision, one child.
    let b = &mut nif.blocks[root];
    b[l.collision..l.collision + 4].copy_from_slice(&(-1i32).to_le_bytes());
    let kids = l.collision + 4;
    let end = kids + 4 + 4 * l.children.len();
    let mut new_kids = Vec::with_capacity(8);
    new_kids.extend_from_slice(&1u32.to_le_bytes());
    new_kids.extend_from_slice(&(node as i32).to_le_bytes());
    b.splice(kids..end, new_kids);
    // The collision object's target is its owner.
    if coll >= 0 && (coll as usize) < nif.blocks.len() {
        let o = &mut nif.blocks[coll as usize];
        if o.len() >= 4 {
            o[0..4].copy_from_slice(&(node as i32).to_le_bytes());
        }
    }
    Ok(node)
}

fn shift_block(nif: &mut Nif, i: usize, at: usize, d: [f32; 3]) -> Result<()> {
    let b = &mut nif.blocks[i];
    if b.len() < at + 12 {
        return Err(Error::invalid("block too short for a transform"));
    }
    for (k, dv) in d.iter().enumerate() {
        let o = at + 4 * k;
        let v = f32::from_le_bytes(b[o..o + 4].try_into().unwrap()) + dv;
        b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

fn root(nif: &Nif) -> Result<usize> {
    let mut r = Reader::new(&nif.footer);
    let n = r.u32()?;
    let first = if n > 0 { r.i32()? } else { -1 };
    if first < 0 || first as usize >= nif.blocks.len() || !is_node(nif, first as usize) {
        return Err(Error::invalid("the root is not a node"));
    }
    Ok(first as usize)
}

/// What a node block holds where: extra-data count, transform start,
/// collision ref offset, children.
struct NodeLayout {
    n_extra: usize,
    transform: usize,
    collision: usize,
    children: Vec<i32>,
}

fn node_layout(nif: &Nif, i: usize) -> Result<NodeLayout> {
    let bs = nif.bs_version();
    let b = &nif.blocks[i];
    let (_, after_net) = read_net_name(b, bs, nif.block_type(i))?;
    let mut r = Reader::new(b);
    r.seek(4)?;
    let n_extra = r.u32()? as usize;
    let end = skip_av_object(b, after_net, bs)?;
    r.seek(end)?;
    let n = r.u32()? as usize;
    let mut children = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        children.push(r.i32()?);
    }
    Ok(NodeLayout {
        n_extra,
        // NiAVObject flags (u32 on FO4) come first.
        transform: after_net + 4,
        collision: end - 4,
        children,
    })
}

fn identity_transform(nif: &Nif, i: usize, at: usize) -> Result<bool> {
    let mut r = Reader::new(&nif.blocks[i]);
    r.seek(at)?;
    let mut v = [0f32; 13];
    for x in &mut v {
        *x = r.f32()?;
    }
    let want = [
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0,
    ];
    Ok(v.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-4))
}

fn read_i32(b: &[u8], at: usize) -> Result<i32> {
    let mut r = Reader::new(b);
    r.seek(at)?;
    r.i32()
}

fn bsx_block(nif: &Nif, node: usize) -> Result<Option<usize>> {
    let l = node_layout(nif, node)?;
    let mut r = Reader::new(&nif.blocks[node]);
    r.seek(8)?;
    for _ in 0..l.n_extra {
        let e = r.i32()?;
        if e >= 0 && (e as usize) < nif.blocks.len() && nif.block_type(e as usize) == "BSXFlags" {
            return Ok(Some(e as usize));
        }
    }
    Ok(None)
}

fn bsx_value(nif: &Nif, block: usize) -> Result<u32> {
    let mut r = Reader::new(&nif.blocks[block]);
    r.seek(4)?;
    r.u32()
}

/// The collision of a FO4 mesh, if it has one that can be moved to another
/// mesh's root. `Ok(None)`: no collision at all.
pub fn take(nif: &Nif) -> Result<Option<Collision>> {
    if nif.bs_version() != 130 {
        return Err(Error::invalid("not a Fallout 4 mesh"));
    }
    let objects: Vec<usize> = (0..nif.blocks.len())
        .filter(|&i| nif.block_type(i).starts_with("bhk") && nif.block_type(i).contains("Object"))
        .collect();
    match objects.len() {
        0 => return Ok(None),
        1 => {}
        n => return Err(Error::invalid(format!("{n} collision objects"))),
    }
    let obj = objects[0];
    if nif.block_type(obj) != "bhkNPCollisionObject" {
        return Err(Error::invalid(format!(
            "{} is not Fallout 4 collision",
            nif.block_type(obj)
        )));
    }
    if is_animated(nif) {
        return Err(Error::invalid(
            "animated mesh: its collision may move with an animated part",
        ));
    }
    let root = root(nif)?;
    // Walk from the root to the node that holds the collision; every node on
    // the way must be untransformed.
    let mut path = vec![root];
    let mut found = None;
    let mut stack = vec![(root, 0usize)];
    let mut seen = vec![false; nif.blocks.len()];
    while let Some((n, depth)) = stack.pop() {
        if seen[n] {
            continue;
        }
        seen[n] = true;
        path.truncate(depth);
        path.push(n);
        let l = node_layout(nif, n)?;
        if read_i32(&nif.blocks[n], l.collision)? == obj as i32 {
            found = Some(path.clone());
            break;
        }
        for &c in &l.children {
            if c >= 0 && (c as usize) < nif.blocks.len() && is_node(nif, c as usize) {
                stack.push((c as usize, depth + 1));
            }
        }
    }
    let path = found.ok_or_else(|| Error::invalid("the collision object is not on a node"))?;
    for &n in &path {
        let l = node_layout(nif, n)?;
        if !identity_transform(nif, n, l.transform)? {
            return Err(Error::invalid(
                "the collision sits under a moved, rotated or scaled node",
            ));
        }
    }
    let b = &nif.blocks[obj];
    if b.len() != 14 {
        return Err(Error::invalid("bhkNPCollisionObject is not 14 bytes"));
    }
    let mut r = Reader::new(b);
    r.i32()?; // target
    let flags = r.u16()?;
    let data = r.i32()?;
    let body_id = r.u32()?;
    if data < 0 || data as usize >= nif.blocks.len() {
        return Err(Error::invalid("collision without data"));
    }
    let data = data as usize;
    let data_type = nif.block_type(data).to_string();
    if !matches!(data_type.as_str(), "bhkPhysicsSystem" | "bhkRagdollSystem") {
        return Err(Error::invalid(format!("collision data is {data_type}")));
    }
    let bsx = match bsx_block(nif, root)? {
        Some(x) => Some(bsx_value(nif, x)?),
        None => None,
    };
    Ok(Some(Collision {
        flags,
        body_id,
        data_type,
        data: nif.blocks[data].clone(),
        bsx,
    }))
}

fn add_block(nif: &mut Nif, ty: &str, body: Vec<u8>) -> usize {
    let t = match nif.block_types.iter().position(|x| x == ty) {
        Some(t) => t,
        None => {
            nif.block_types.push(ty.to_string());
            nif.block_types.len() - 1
        }
    };
    nif.block_type_index.push(t as u16);
    nif.blocks.push(body);
    nif.blocks.len() - 1
}

/// Attach `c` to the root of a FO4 mesh that has no collision, and carry the
/// collision bits of BSXFlags over (adding BSXFlags if the mesh has none).
/// When the original had no BSXFlags, bit 1 (collision) is set: both real
/// FO4 meshes with collision checked have it. Nothing changes on error.
pub fn give(nif: &mut Nif, c: &Collision) -> Result<()> {
    if nif.bs_version() != 130 {
        return Err(Error::invalid("not a Fallout 4 mesh"));
    }
    if (0..nif.blocks.len()).any(|i| nif.block_type(i).starts_with("bhk")) {
        return Err(Error::invalid("the mesh already has collision"));
    }
    if is_animated(nif) {
        return Err(Error::invalid(
            "animated mesh: a fixed collision would not follow its moving parts",
        ));
    }
    let root = root(nif)?;
    let l = node_layout(nif, root)?;
    if !identity_transform(nif, root, l.transform)? {
        return Err(Error::invalid("the root node is moved, rotated or scaled"));
    }
    if read_i32(&nif.blocks[root], l.collision)? != -1 {
        return Err(Error::invalid(
            "the root already points at a collision object",
        ));
    }

    // BSXFlags first: adding one changes the root's length.
    {
        let orig = c.bsx.unwrap_or(0x2);
        match bsx_block(nif, root)? {
            Some(x) => {
                let v = bsx_value(nif, x)?;
                let v = (v & !BSX_COLLISION_BITS) | (orig & BSX_COLLISION_BITS);
                nif.blocks[x][4..8].copy_from_slice(&v.to_le_bytes());
            }
            None => {
                let name = match nif.strings.iter().position(|s| s == "BSX") {
                    Some(i) => i,
                    None => {
                        nif.strings.push("BSX".into());
                        nif.strings.len() - 1
                    }
                };
                let mut w = Writer::new();
                w.u32(name as u32).u32(orig & BSX_COLLISION_BITS);
                let x = add_block(nif, "BSXFlags", w.into_inner());
                let b = &mut nif.blocks[root];
                let at = 8 + 4 * l.n_extra;
                b[4..8].copy_from_slice(&(l.n_extra as u32 + 1).to_le_bytes());
                b.splice(at..at, (x as i32).to_le_bytes());
            }
        }
    }

    let data = add_block(nif, &c.data_type, c.data.clone());
    let mut w = Writer::new();
    w.i32(root as i32)
        .u16(c.flags)
        .i32(data as i32)
        .u32(c.body_id);
    let obj = add_block(nif, "bhkNPCollisionObject", w.into_inner());
    let l = node_layout(nif, root)?;
    nif.blocks[root][l.collision..l.collision + 4].copy_from_slice(&(obj as i32).to_le_bytes());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn real(name: &str) -> Option<Nif> {
        let dir = PathBuf::from(std::env::var_os("NNV_REAL_SAMPLES")?);
        let b = std::fs::read(dir.join(name)).ok()?;
        Some(Nif::parse(&b).unwrap())
    }

    #[test]
    fn moves_a_real_collision_onto_meshes_without_one() {
        let Some(clock) = real("tests_tests_FO4_AlarmClock.nif") else {
            eprintln!("NNV_REAL_SAMPLES not set; skipped");
            return;
        };
        let c = take(&clock)
            .unwrap()
            .expect("the alarm clock has collision");
        assert_eq!((c.flags, c.body_id), (0x80, 0));
        assert_eq!(c.data_type, "bhkPhysicsSystem");
        assert_eq!(c.data.len(), 1572);
        assert_eq!(c.bsx, Some(0xC2));

        // A helmet with BSXFlags 0x200 and no collision.
        let mut helmet = real("tests_tests_FO4_Helmet.nif").unwrap();
        assert_eq!(take(&helmet).unwrap(), None);
        let before = helmet.blocks.len();
        give(&mut helmet, &c).unwrap();
        let back = Nif::parse(&helmet.to_bytes()).unwrap();
        assert_eq!(back.blocks.len(), before + 2);
        assert!(back.summary().has_collision);
        let again = take(&back).unwrap().unwrap();
        assert_eq!(again.data, c.data);
        assert_eq!(
            again.bsx,
            Some(0x200 | 0xC2),
            "own bits kept, collision bits added"
        );
        // The collision object points back at the root.
        let obj = back.blocks.len() - 1;
        assert_eq!(read_i32(&back.blocks[obj], 0).unwrap(), 0);

        // A helmet without BSXFlags gets one.
        let mut gear = real("tests_tests_FO4_HeadGear1.nif").unwrap();
        give(&mut gear, &c).unwrap();
        let back = Nif::parse(&gear.to_bytes()).unwrap();
        assert_eq!(take(&back).unwrap().unwrap().bsx, Some(0xC2));
        assert_eq!(node_layout(&back, 0).unwrap().n_extra, 2);
        assert!(give(&mut gear, &c).is_err(), "only once");

        // Placed bounds: the clock's single shape hangs off the root, so
        // they are its own bounds.
        assert_eq!(placed_bounds(&clock), clock.summary().bounds);

        // The cigarette machine is animated: refused, not guessed.
        let machine = real("tests_tests_FO4_CigaretteMachine.nif").unwrap();
        let e = take(&machine).unwrap_err().to_string();
        assert!(e.contains("animated"), "{e}");
        // Its drum (scale 0.85) sits under a node moved (0, -14.8, 27.7);
        // moved there, its sphere stays inside the body's, so the placed
        // bounds are the body's.
        assert_eq!(placed_bounds(&machine), machine.summary().bounds);
    }

    #[test]
    fn shifting_moves_the_vertex_bounds() {
        let Some(n) = real("tests_tests_FO4_AlarmClock.nif") else {
            eprintln!("NNV_REAL_SAMPLES not set; skipped");
            return;
        };
        let b = placed_vertex_bounds(&n).expect("the clock has vertices");
        // Inside its bounding sphere's box.
        let sb = placed_bounds(&n).unwrap();
        for k in 0..3 {
            assert!(b[k] >= sb[k] - 1e-3 && b[k + 3] <= sb[k + 3] + 1e-3);
        }
        assert!(b[0] <= b[3] && b[2] <= b[5]);
        let mut up = n.clone();
        shift_root(&mut up, [1.0, 2.0, 30.0]).unwrap();
        let u = placed_vertex_bounds(&Nif::parse(&up.to_bytes()).unwrap()).unwrap();
        for k in 0..6 {
            let d = [1.0, 2.0, 30.0][k % 3];
            assert!((u[k] - b[k] - d).abs() < 1e-3, "{k}: {b:?} -> {u:?}");
        }
        let mut kids = n.clone();
        shift_children(&mut kids, [0.0, 0.0, -5.0]).unwrap();
        let k = placed_vertex_bounds(&kids).unwrap();
        assert!((k[2] - b[2] + 5.0).abs() < 1e-3 && (k[5] - b[5] + 5.0).abs() < 1e-3);
        // A root turned 90 degrees about Z (rows (0 -1 0)(1 0 0)(0 0 1))
        // maps x to y and y to -x.
        let mut turned = n.clone();
        let at = node_layout(&turned, root(&turned).unwrap())
            .unwrap()
            .transform
            + 12;
        for (k, v) in [0.0f32, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            .iter()
            .enumerate()
        {
            turned.blocks[0][at + 4 * k..at + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
        // As the game places it, the root's turn doesn't count.
        assert_eq!(placed_vertex_bounds_in_game(&turned), Some(b));
        assert_eq!(placed_vertex_bounds_in_game(&up), Some(b));
        let t = placed_vertex_bounds(&turned).unwrap();
        let want = [-b[4], b[0], b[2], -b[1], b[3], b[5]];
        for k in 0..6 {
            assert!((t[k] - want[k]).abs() < 1e-3, "{k}: {t:?} vs {want:?}");
        }
        // A hidden shape isn't drawn: the clock's only one leaves nothing.
        let mut hid = n.clone();
        let sh = crate::geometry::shapes(&hid)[0].0;
        let (_, at) = read_net_name(&hid.blocks[sh], hid.bs_version(), hid.block_type(sh)).unwrap();
        hid.blocks[sh][at] |= 1;
        assert_eq!(placed_vertex_bounds(&hid), None);
        // Wrapped: bounds move, collision follows to the new node.
        let mut wrapped = n.clone();
        let node = wrap_children(
            &mut wrapped,
            [0.0, 0.0, -7.0],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let back = Nif::parse(&wrapped.to_bytes()).unwrap();
        let wb = placed_vertex_bounds(&back).unwrap();
        assert!((wb[2] - b[2] + 7.0).abs() < 1e-3, "{wb:?}");
        let r0 = root(&back).unwrap();
        assert_eq!(node_layout(&back, r0).unwrap().children, vec![node as i32]);
        let rl = node_layout(&back, r0).unwrap();
        assert_eq!(read_i32(&back.blocks[r0], rl.collision).unwrap(), -1);
        let nl = node_layout(&back, node).unwrap();
        let obj = read_i32(&back.blocks[node], nl.collision).unwrap();
        assert!(obj >= 0, "collision moved to the new node");
        assert_eq!(
            read_i32(&back.blocks[obj as usize], 0).unwrap(),
            node as i32
        );
        // Same collision object (only its target changed); `take` now
        // refuses it because its owner is moved, which is the point.
        let rn = root(&n).unwrap();
        let on = read_i32(&n.blocks[rn], node_layout(&n, rn).unwrap().collision).unwrap();
        assert_eq!(obj, on);
        assert_eq!(back.blocks[obj as usize][4..], n.blocks[on as usize][4..]);
        assert!(take(&back).is_err());
        // Under a moved root the shift would land elsewhere: refused.
        let mut moved = n.clone();
        shift_root(&mut moved, [1.0, 0.0, 0.0]).unwrap();
        assert!(
            wrap_children(
                &mut moved,
                [0.0; 3],
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            )
            .is_err()
        );
        // The root itself stays put in children mode.
        assert_eq!(
            transform(&kids, root(&kids).unwrap()).unwrap(),
            transform(&n, root(&n).unwrap()).unwrap()
        );
    }

    #[test]
    fn furniture_markers_are_carried_to_a_mesh_without_them() {
        let Some(n) = real("tests_tests_FO4_AlarmClock.nif") else {
            return;
        };
        // A chair-like original: one marker set named FRN on the root.
        let mut chair = n.clone();
        chair.strings.push("FRN".into());
        let name = (chair.strings.len() - 1) as u32;
        let mut w = Writer::new();
        w.u32(name)
            .u32(1)
            .f32(1.0)
            .f32(2.0)
            .f32(3.0)
            .f32(0.5)
            .u16(1)
            .u16(3);
        let body = w.into_inner();
        let x = add_block(&mut chair, "BSFurnitureMarkerNode", body.clone());
        let r = root(&chair).unwrap();
        let l = node_layout(&chair, r).unwrap();
        let b = &mut chair.blocks[r];
        b[4..8].copy_from_slice(&(l.n_extra as u32 + 1).to_le_bytes());
        let at = 8 + 4 * l.n_extra;
        b.splice(at..at, (x as i32).to_le_bytes());
        let chair = Nif::parse(&chair.to_bytes()).unwrap();

        let mut to = n.clone();
        assert_eq!(carry_markers(&chair, &mut to).unwrap(), 1);
        let back = Nif::parse(&to.to_bytes()).unwrap();
        let r = root(&back).unwrap();
        let l = node_layout(&back, r).unwrap();
        assert_eq!(
            l.n_extra,
            node_layout(&n, root(&n).unwrap()).unwrap().n_extra + 1
        );
        let m = (0..back.blocks.len())
            .find(|&i| back.block_type(i) == "BSFurnitureMarkerNode")
            .unwrap();
        let idx = u32::from_le_bytes(back.blocks[m][0..4].try_into().unwrap());
        assert_eq!(back.string(idx), Some("FRN"));
        assert_eq!(back.blocks[m][4..], body[4..]);
        // Once there, not copied again; a mesh without markers gives none.
        assert_eq!(carry_markers(&chair, &mut to).unwrap(), 0);
        let mut plain = n.clone();
        assert_eq!(carry_markers(&n, &mut plain).unwrap(), 0);
    }

    #[test]
    fn give_refuses_animated_meshes_and_changes_nothing_then() {
        let c = Collision {
            flags: 0x80,
            body_id: 0,
            data_type: "bhkPhysicsSystem".into(),
            data: vec![0, 0, 0, 0],
            bsx: None,
        };
        let mut n = Nif::parse(&crate::fixtures::fo4_mesh()).unwrap();
        let mut animated = n.clone();
        animated.block_types.push("NiControllerManager".into());
        animated
            .block_type_index
            .push(animated.block_types.len() as u16 - 1);
        animated.blocks.push(Vec::new());
        let before = animated.blocks.clone();
        let e = give(&mut animated, &c).unwrap_err().to_string();
        assert!(e.contains("animated"), "{e}");
        assert_eq!(animated.blocks, before);

        // No BSXFlags on the original: the collision bit is set anyway.
        give(&mut n, &c).unwrap();
        let back = Nif::parse(&n.to_bytes()).unwrap();
        assert_eq!(take(&back).unwrap().unwrap().bsx, Some(0x2));
    }
}
