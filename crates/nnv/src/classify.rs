//! Path-based classification: what kind of asset a file is, what part of the
//! world it belongs to, which texture map it is, and a first guess at its
//! surface material. These are keyword rules; a person or a language model
//! reviews the low-confidence ones.

use serde::Serialize;

/// Broad asset kind from the extension and top folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// `.nif` under `meshes/` (not LOD).
    Mesh,
    /// Distant-object or terrain LOD mesh or texture.
    Lod,
    /// `.dds`
    Texture,
    /// `.bgsm` / `.bgem`
    Material,
    /// `.hkx` / `.kf`
    Animation,
    /// Voice lines (`sound/voice/...`)
    Voice,
    /// Other `.wav/.xwm/.fuz/.ogg/.mp3`
    Sound,
    /// `.swf` and other `interface/` files
    Interface,
    /// `.pex` / `.psc`
    Script,
    /// `.esm/.esp/.esl`
    Plugin,
    /// Anything else.
    Other,
}

/// Classify by canonical path.
pub fn kind(path: &str) -> Kind {
    let ext = nnv_formats::paths::extension(path).to_ascii_lowercase();
    let top = path.split('/').next().unwrap_or("");
    let is_lod = path.contains("/lod/")
        || path.starts_with("meshes/lod/")
        || path.starts_with("textures/lod/")
        || path.contains("terrain/");
    match ext.as_str() {
        "nif" | "btr" | "bto" if is_lod || ext != "nif" => Kind::Lod,
        "nif" => Kind::Mesh,
        "dds" if is_lod => Kind::Lod,
        "dds" => Kind::Texture,
        "bgsm" | "bgem" => Kind::Material,
        "hkx" | "kf" => Kind::Animation,
        "wav" | "xwm" | "fuz" | "ogg" | "mp3" | "lip"
            if top == "sound" && path.starts_with("sound/voice/") =>
        {
            Kind::Voice
        }
        "wav" | "xwm" | "fuz" | "ogg" | "mp3" | "lip" => Kind::Sound,
        "swf" => Kind::Interface,
        _ if top == "interface" => Kind::Interface,
        "pex" | "psc" => Kind::Script,
        "esm" | "esp" | "esl" => Kind::Plugin,
        _ => Kind::Other,
    }
}

/// Which map a texture is, from its file-name suffix (Bethesda convention).
pub fn texture_role(path: &str) -> &'static str {
    let stem = nnv_formats::paths::stem(path).to_ascii_lowercase();
    let suffix = stem.rsplit('_').next().unwrap_or("");
    if stem == suffix {
        return "diffuse";
    }
    match suffix {
        "d" => "diffuse",
        "n" => "normal",
        "s" => "specular",
        "g" => "glow",
        "e" => "envmap",
        "em" | "m" => "envmask",
        "l" => "lighting",
        "r" => "reflectance",
        "p" => "parallax",
        "h" => "height",
        "sk" => "skin",
        "msn" => "model_space_normal",
        "f" => "flow",
        "grad" => "gradient",
        _ => "diffuse",
    }
}

/// Part of the world, from folder names. First match wins.
pub fn category(path: &str) -> &'static str {
    const RULES: &[(&str, &[&str])] = &[
        ("weapons", &["weapons", "weapon"]),
        (
            "armor",
            &[
                "armor", "clothes", "clothing", "outfits", "headgear", "helmet",
            ],
        ),
        (
            "characters",
            &[
                "characters",
                "actors",
                "character",
                "hair",
                "eyes",
                "head",
                "body",
            ],
        ),
        ("creatures", &["creatures", "creature"]),
        ("power_armor", &["powerarmor"]),
        ("vehicles", &["vehicles", "vehicle", "cars", "vertibird"]),
        ("effects", &["effects", "fx", "decals", "blood", "impacts"]),
        ("interface", &["interface", "menus", "hud", "pipboy"]),
        (
            "landscape",
            &[
                "landscape",
                "terrain",
                "rocks",
                "rock",
                "cliffs",
                "plants",
                "trees",
                "tree",
                "grass",
                "flora",
                "water",
            ],
        ),
        (
            "architecture",
            &[
                "architecture",
                "buildings",
                "building",
                "interiors",
                "dungeons",
                "strip",
                "casino",
                "freeside",
                "bridges",
                "roads",
            ],
        ),
        ("furniture", &["furniture", "chairs", "beds", "workbenches"]),
        (
            "clutter",
            &["clutter", "setdressing", "props", "junk", "items", "misc"],
        ),
        ("signs", &["signs", "sign", "billboards", "posters"]),
        ("lights", &["lights", "lighting", "lamps"]),
        ("sky", &["sky", "skies", "clouds"]),
    ];
    let parts: Vec<&str> = path.split('/').collect();
    for (name, keys) in RULES {
        if parts
            .iter()
            .take(parts.len().saturating_sub(1))
            .any(|p| keys.contains(p))
        {
            return name;
        }
    }
    "other"
}

/// Surface material classes used for lighting profiles.
#[cfg_attr(not(test), allow(dead_code))]
pub const MATERIAL_CLASSES: &[&str] = &[
    "metal", "wood", "stone", "concrete", "brick", "glass", "fabric", "leather", "skin", "plastic",
    "paper", "foliage", "ground", "rubber", "other",
];

/// Keyword guess at the surface material of a texture or material path.
/// Returns the class and a confidence in 0..1 (low when nothing matched).
pub fn material_class(path: &str) -> (&'static str, f32) {
    const RULES: &[(&str, &[&str])] = &[
        (
            "glass",
            &["glass", "window", "windows", "bottle", "lens", "screen"],
        ),
        (
            "skin",
            &["skin", "body", "head", "face", "hand", "hands", "torso"],
        ),
        (
            "metal",
            &[
                "metal",
                "steel",
                "iron",
                "rust",
                "rusty",
                "chrome",
                "tin",
                "can",
                "pipe",
                "pipes",
                "barrel",
                "girder",
                "rebar",
                "sheetmetal",
                "copper",
                "brass",
                "aluminum",
                "gun",
                "rifle",
                "pistol",
                "robot",
                "securitron",
                "car",
                "truck",
                "vent",
                "duct",
                "locker",
                "safe",
                "fence",
                "chainlink",
                "wire",
            ],
        ),
        (
            "wood",
            &[
                "wood", "wooden", "plank", "planks", "crate", "board", "boards", "log", "logs",
                "barn", "shack", "table", "pallet",
            ],
        ),
        ("brick", &["brick", "bricks"]),
        (
            "concrete",
            &[
                "concrete", "cement", "asphalt", "road", "sidewalk", "curb", "pillar", "bunker",
            ],
        ),
        (
            "stone",
            &[
                "stone", "rock", "rocks", "cliff", "marble", "granite", "boulder", "mesa",
            ],
        ),
        (
            "fabric",
            &[
                "fabric", "cloth", "clothes", "cotton", "rag", "rags", "tarp", "canvas", "curtain",
                "mattress", "pillow", "rug", "carpet", "outfit", "uniform", "flag",
            ],
        ),
        (
            "leather",
            &[
                "leather", "hide", "boot", "boots", "belt", "glove", "gloves", "holster", "saddle",
            ],
        ),
        (
            "plastic",
            &["plastic", "vinyl", "rubberized", "nuka", "toy", "terminal"],
        ),
        (
            "paper",
            &[
                "paper",
                "book",
                "books",
                "magazine",
                "newspaper",
                "poster",
                "cardboard",
                "box",
                "boxes",
                "sign",
                "billboard",
                "label",
            ],
        ),
        (
            "foliage",
            &[
                "leaf", "leaves", "tree", "trees", "grass", "bush", "shrub", "plant", "plants",
                "cactus", "yucca", "joshua", "flower",
            ],
        ),
        (
            "ground",
            &[
                "dirt",
                "sand",
                "ground",
                "mud",
                "gravel",
                "desert",
                "soil",
                "terrain",
                "landscape",
            ],
        ),
        ("rubber", &["rubber", "tire", "tires", "hose"]),
    ];
    let toks = tokens(path);
    let mut best: (&'static str, usize) = ("other", 0);
    for (class, keys) in RULES {
        // Exact token match, or substring match for keys of five letters or more,
        // since Bethesda paths are often lowercase compounds (`rustymetalbarrel01`).
        let hits = toks
            .iter()
            .filter(|t| {
                keys.iter()
                    .any(|k| t.as_str() == *k || (k.len() >= 5 && t.contains(k)))
            })
            .count();
        if hits > best.1 {
            best = (class, hits);
        }
    }
    match best.1 {
        0 => ("other", 0.0),
        1 => (best.0, 0.5),
        _ => (best.0, 0.8),
    }
}

/// Lowercase word tokens from a path: split on separators, camelCase and digit
/// boundaries; drop extensions, texture suffixes and noise words.
pub fn tokens(path: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "meshes",
        "textures",
        "materials",
        "data",
        "nif",
        "dds",
        "bgsm",
        "bgem",
        "d",
        "n",
        "s",
        "g",
        "e",
        "m",
        "l",
        "r",
        "p",
        "the",
        "and",
        "of",
        "a",
        "an",
        "nv",
        "fnv",
        "fallout",
        "falloutnv",
        "fo3",
        "fo4",
        "fo76",
        "dlc",
        "dlc01",
        "dlc02",
        "dlc03",
        "dlc04",
        "dlc05",
        "dlc06",
        "static",
        "stat",
        "mesh",
        "new",
        "old",
        "lod",
        "lo",
        "hi",
        "low",
        "high",
        "var",
        "version",
        "copy",
        "test",
        "x",
    ];
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut prev: Option<char> = None;
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        if !cur.is_empty() {
            let t = cur.to_ascii_lowercase();
            if !STOP.contains(&t.as_str()) && !t.chars().all(|c| c.is_ascii_digit()) {
                out.push(t);
            }
            cur.clear();
        }
    };
    for c in path.chars() {
        if !c.is_ascii_alphanumeric() {
            flush(&mut cur, &mut out);
        } else {
            if let Some(p) = prev {
                let boundary = (p.is_ascii_lowercase() && c.is_ascii_uppercase())
                    || (p.is_ascii_digit() != c.is_ascii_digit());
                if boundary {
                    flush(&mut cur, &mut out);
                }
            }
            cur.push(c);
        }
        prev = Some(c);
    }
    flush(&mut cur, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_by_extension_and_folder() {
        assert_eq!(kind("meshes/clutter/can01.nif"), Kind::Mesh);
        assert_eq!(kind("meshes/lod/wasteland/rock01_lod.nif"), Kind::Lod);
        assert_eq!(kind("textures/clutter/can01_d.dds"), Kind::Texture);
        assert_eq!(kind("materials/clutter/can01.bgsm"), Kind::Material);
        assert_eq!(
            kind("sound/voice/falloutnv.esm/maleadult01/x.fuz"),
            Kind::Voice
        );
        assert_eq!(kind("sound/fx/gun.wav"), Kind::Sound);
        assert_eq!(kind("interface/pipboy.swf"), Kind::Interface);
    }

    #[test]
    fn texture_roles() {
        assert_eq!(texture_role("textures/a/wall_d.dds"), "diffuse");
        assert_eq!(texture_role("textures/a/wall.dds"), "diffuse");
        assert_eq!(texture_role("textures/a/wall_n.dds"), "normal");
        assert_eq!(texture_role("textures/a/wall_s.dds"), "specular");
        assert_eq!(texture_role("textures/a/wall_l.dds"), "lighting");
        assert_eq!(texture_role("textures/a/wall_r.dds"), "reflectance");
        assert_eq!(texture_role("textures/a/wall_m.dds"), "envmask");
    }

    #[test]
    fn tokens_split_camel_and_digits_and_drop_noise() {
        assert_eq!(
            tokens("meshes/Architecture/StripCasino/LuckyThirtyEight01_d.dds"),
            vec![
                "architecture",
                "strip",
                "casino",
                "lucky",
                "thirty",
                "eight"
            ]
        );
        assert_eq!(tokens("NV_Securitron01.nif"), vec!["securitron"]);
    }

    #[test]
    fn material_guess() {
        for p in ["a/b/rustymetal_d.dds", "x/y/zzz.dds", "wood/plank.dds"] {
            assert!(MATERIAL_CLASSES.contains(&material_class(p).0), "{p}");
        }
        assert_eq!(
            material_class("textures/clutter/rustymetalbarrel01_d.dds").0,
            "metal"
        ); // lowercase compound
        assert_eq!(
            material_class("textures/clutter/RustyMetalBarrel01_d.dds").0,
            "metal"
        );
        assert_eq!(
            material_class("textures/architecture/WoodPlanks_d.dds").0,
            "wood"
        );
        assert_eq!(material_class("textures/x/y.dds"), ("other", 0.0));
    }

    #[test]
    fn categories() {
        assert_eq!(
            category("meshes/architecture/strip/casino01.nif"),
            "architecture"
        );
        assert_eq!(category("meshes/weapons/9mm/9mm.nif"), "weapons");
        assert_eq!(category("meshes/clutter/can01.nif"), "clutter");
        assert_eq!(category("meshes/somethingelse/a.nif"), "other");
    }
}
