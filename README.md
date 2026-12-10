# New New Vegas tools (`nnv`)

Command-line tools for a modernization layer on top of the
[Fallout 34](https://github.com/cobaltmods/Fallout34_Installer) conversion:
Fallout New Vegas and Fallout 3 played inside Fallout 4, with their assets
replaced or upgraded in this order:

1. a Fallout 4 asset,
2. a Fallout 76 asset, converted to Fallout 4's formats,
3. a fan-made Fallout 4 asset (meshes and textures only, never the mod's plugin),
4. the original, upscaled and with more polygons.

Everything `nnv` writes goes into a separate output folder that works as an
override mod, so a Fallout 34 update never overwrites it. Personal use only.
This repository contains code only, never game files.

## What is here

| Command | What it does |
|---|---|
| `nnv selftest` | Runs every reader against your real game folders and writes a pass/fail report. **Run this first.** |
| `nnv inventory` | Classifies every file of a data folder (archives and loose files), counts how often each mesh is placed in the world, flags problems (FNV-era meshes, low-res textures, missing files, old material versions) and ranks what to work on. |
| `nnv profile` | Measures Fallout 4's own materials per surface class (metal, wood, stone...): brightness, specular, gloss, environment maps. |
| `nnv match` | Proposes a FO4, FO76 or fan-made replacement for every mesh, in the order above, and flags NCR, Legion, Strip and securitron assets with the fan-made mods to check. A FO76 pick whose path Fallout 4 also has (FO76 reuses many FO4 meshes) becomes a FO4 match. With a source's plugins given (`--fo4-plugins`: Fallout4.esm and the DLC masters), meshes the game never uses are not proposed: no record field names them, or only statics that are never placed name them as their own model (Fallout 4's leftover toilet01.nif draws magenta). A mesh named by any other field, such as a destruction stage, an armour addon or a race's body, counts as used. Workshop-only statics are left out too. Meshes the engine loads by name alone (some markers) can still be left out. Writes a review table. |
| `nnv review` | Merges a language model's answers to the review questions into the review table, refusing any answer that is not one of the asset's candidates. |
| `nnv convert76` | Converts Fallout 76 materials and textures to Fallout 4 (BGSM v20-22 to v2; `_l` + `_r` to `_s`; metal diffuse darkened) and corrects their lighting against the profile. |
| `nnv calibrate76` | Fits convert76's `_s` mapping on materials both games ship under the same path, texel by texel: FO76 smoothness to FO4 gloss, and FO4 specular from FO76 smoothness on non-metal texels (where FO4 keeps its specular detail) or from F0 on metal ones (blended between F0 0.1 and 0.2). Each table admits pairs on its own correlation; pairs whose textures don't line up, whose maps are missing or placeholders (uniform pure white/black FO76 maps), whose FO4 material has no `_s`, or whose scalars run past 1 (FO76 smoothness, FO4 smoothness) or 2 (FO4 specular), are reported and left out, and materials sharing the same maps count once. A held-out check (by material folder, every predictor on the same texels) scores the tables against the built-in formulas; the gloss table ships only if it beats gloss = smoothness by more than 0.005. Writes a table file for `convert76 --calibration`. |
| `nnv lightfix` | Checks FO4-format materials (Fallout 34 output, ported assets) against the profile and writes fixed copies. With `--meshes`, does the same for meshes whose shaders carry their own lighting values instead of a `.bgsm`, and patches those values in the mesh. Turns the material's receive-shadows flag on where most FO4 materials of the same kind have it on. On your PC no sampled FO4, FO76 or Fallout 34 `.bgsm` has it on, so in practice this changes nothing. |
| `nnv nif retarget` | Points converted meshes at the converted materials and textures. |
| `nnv upscale` | Enlarges low-resolution textures: an AI upscaler you supply (such as Real-ESRGAN) for colour maps, bicubic plus renormalizing for normal maps, bicubic for other data maps. |
| `nnv subdivide` | Adds polygons to meshes that got no replacement: rounds curved surfaces and rims, leaves flat faces and boxy shapes alone. |
| `nnv tangents` | Rebuilds broken tangent frames (missing, zero, swapped or flipped), the usual cause of wrong normal-map lighting on converted meshes. Leaves good ones alone. Fallout 34's bitangents are mostly wrong, so expect it to rebuild most of its shapes. |
| `nnv testcell` | Writes `NNVTestCell.esp`: one interior cell with even lighting where every changed mesh stands next to Fallout 34's original, for checking in game. |
| `nnv ground` | Reads the heightmaps and exterior placements of a load order and writes, per mesh, where the terrain meets it in its own space (median over its untilted placements) for `apply --ground`. `--show <mesh>` prints each placement with the terrain height under it. |
| `nnv apply` | Writes the replacements you accepted in the review table into the override mod, at the Fallout 34 paths they replace. Skips skinned meshes unless asked. Gives a replacement without collision the original's, when the sizes match. Keeps the original where the replacement would float or sink (its lowest point more than 10 units or 10% of the height off the original's, editor markers ignored) or be turned 90 degrees (long side on the other axis), modelled along another axis (lying flat where the original stands on edge, or the reverse), or more than 2x bigger or smaller (likely another object); the report says why and how far (`--no-fit-check` to write them anyway). Before keeping the original it tries to line a floating, sinking or turned replacement up: under a new `NNVAlign` node (Fallout 4 ignores a moved root; collision moves with the node, checked in game on the water tower), turned +90 or -90 degrees (whichever overlaps the original's volume more, sampled over the surfaces; the report says when it can't tell), or turned round when that clearly fits better, and centred, with its ground put on the original's: the original's from the terrain under its placements (`--ground`), the replacement's from its own game's placements (`--candidate-ground`, e.g. `nnv ground` over Fallout 4's masters) or else its origin when it stands on it; a measured ground outside its mesh's lower half is ignored. Vehicles, and rows without usable grounds, line up the lowest points, by at most 32 units or a quarter of the height unless the tops then line up too or the replacement stands on its origin (`--no-align` to keep the originals instead). Roots with their own transform are left alone. Meshes are measured as the game places them, without the root's own transform. `--overrides` takes a CSV (`path,action,note`) of rows settled by hand: `keep`, or the replacement's turn in degrees. Furniture markers on the original's root are copied to a replacement without them; Fallout 4 takes seats from the FURN record, so that likely changes nothing. Rotations are applied the way Mesh Converter applies them. |
| `nnv ba2`, `nnv bsa` | List, extract and (BA2 only) pack archives. |
| `nnv extract` | Copy listed files out of a whole data folder, whichever archive they are in. |
| `nnv nif bounds`, `nnv nif shift` | Print a mesh's vertex bounds as placed (through its node transforms); move a mesh by an offset, at the root (collision moves with it; Fallout 4 ignores this on placed objects), with `--children` below it (collision stays), or with `--wrap` through a new `NNVAlign` node that takes the children and the collision (`--yaw` turns it about Z). For lining up replacements whose origin sits elsewhere than the original's. |
| `nnv nif info`, `nnv material info`, `nnv material from-json`, `nnv plugin`, `nnv dds` | Inspect single files; edit a material as JSON. |

Run `nnv help` or `nnv <command> --help` for every option.

The code is two Rust crates: `nnv-formats` (file formats) and `nnv` (the tool).

## Status: what is verified and what is not

Verified:
- All readers and writers pass tests on small synthetic files built from the
  format documentation, including one test that runs the whole command chain
  end to end. CI runs them on Linux and Windows.
- Real files made by Bethesda's tools, from the public
  [LOOT test repository](https://github.com/Ortham/testing-plugins): a FO4
  general BA2 and texture BA2, BSA versions 103, 104 (the Fallout 3/New Vegas
  format, here from Skyrim) and 105, and FO4 and Skyrim plugins. Every file
  extracts byte for byte; the BA2 texture rebuilt from its chunks matches the
  loose original exactly.
- Real FO4 `.bgsm`/`.bgem` files (7) and FO4 and FNV meshes (7) from public
  NIF test sets parse and write back byte for byte, and so does the vertex
  and triangle data of all 6 shapes in the 4 FO4 meshes (3 of them skinned).
  The segment data of the 3 segmented shapes reads in full and adds up.
- Tangent convention: on those 6 shapes the stored tangent runs along the
  texture's V direction and the bitangent along U, for every vertex whose
  UVs define them. `nnv tangents` leaves all 6 untouched, and when their
  frames are swapped, zeroed or removed it rebuilds them to within 1 to 3
  degrees of Bethesda's (median), with at most 0.11% of vertices more than
  45 degrees off.

Not verified yet (needs your game files; `nnv selftest` checks most of it):
- Anything from Fallout 76: meshes, materials, archives.
- The real game archives and the master plugins (`Fallout4.esm`,
  `FalloutNV.esm`, `Fallout3.esm`, `SeventySix.esm`) at full size.
- What Fallout 34's output looks like: whether its meshes use `.bgsm` files
  or shader settings inside the mesh. `nnv inventory` flags the second kind
  as `inline_shader`, and `nnv lightfix --meshes` checks them. The inline
  shader layout parses exactly on the 5 shaders of 4 real FO4 meshes;
  `nnv selftest` checks it on many more.
- Colour space of converted FO76 diffuse maps. `nnv convert76` writes the
  ones it changes as plain (non-sRGB) BC1/BC3. That is right if Fallout 4's
  own colour textures are plain too; the texture lines of `nnv selftest`
  list every format seen per game, which settles it. `upscale` and
  `lightfix` keep each texture's own sRGB flag, so they never change how
  bright a texture samples.
- How converted FO76 assets look in game. The conversion formulas are a
  reasoned starting point (see below), not tuned against screenshots.
- How subdivided meshes look in game. On two real FO4 meshes the output
  parses, writes back, and looks right in an offline render (a rounder
  alarm-clock top and cigarette-machine drum, panels and screen outline
  unchanged), but nobody has looked at it under the game's lighting. The
  same holds for skinned, segmented meshes (`--include-skinned`): two real
  FO4 helmets come out rounder in an offline render, with segment ranges
  and bone weights that check out, but nobody has worn one in game.
- How rebuilt tangents look in game. Measured on 300 Fallout 34 meshes:
  their tangents are right, but the bitangent is typically 45 to 55
  degrees off (the median per shape is 55), so `nnv tangents` rebuilds
  1,201 of their 1,302 shapes. A later 400-mesh sample found the same
  fault on all 1,340 shapes with tangents: every vertex stores bitangent
  Y and Z as 0. On Fallout 34's large crate 891 of 1,118 vertices are
  off; Fallout 4's own copy of that crate passes with none off. In game,
  under one side light, the rebuilt crate's relief is lit like vanilla's
  (east face correlation +0.95), and the original's is reversed (-0.76).
  Only that crate has been looked at in game. On 233 of Bethesda's own FO4 meshes it
  rebuilds 1 shape of 768 (a machine gun receiver whose frames really are
  off by about 50 degrees).
- Fallout 4's own assets are all in its archives, and mod managers deploy
  mods (Fallout 34 included) into its Data folder as loose files. So
  everything that uses Fallout 4 as the reference (`profile`, `match`,
  `selftest`) reads only its archives and plugins.
- Fallout 34 saves 47,516 of its 47,553 materials as JSON text. nnv reads
  them (the 8 real ones tried all parse) and keeps them JSON when it
  rewrites one. Fallout 4's executable holds the same key names, so the
  game very likely reads them; not seen in game.
- The test cell plugin has not been loaded by the game, the Creation Kit
  or xEdit. Its header is byte for byte the one the Creation Kit writes
  (checked against a real FO4 plugin), its cell group nesting and block
  numbers match a Creation Kit-made Starfield plugin, and `nnv`'s own
  plugin reader finds every reference and its mesh, but the cell, lighting
  and static records are built from xEdit's definitions only. Open it in
  xEdit first; it should load with no errors.
- Match quality on real names. Matching is by file and editor-ID names, so it
  finds `MetalBarrel01` for `NVMetalBarrel01` but cannot know that two
  differently named objects look alike.
  The language-model pass (`nnv review`) is meant to catch that; the merge
  is tested, the quality of a model's answers is not.
- Precombined meshes: the check has only run on synthetic plugins, and
  whether Fallout 34 ships any is unknown (`nnv selftest` and
  `nnv inventory` report it).

Not done:
- Mesh conversion from Fallout 76 (NIF stream 155) to Fallout 4 (130). Use
  [Mesh Converter](https://github.com/private200516/MeshConverter) (GPL-3.0,
  Windows) for that step; it keeps the `meshes\...` paths and does not touch
  materials or textures, which is the part `nnv convert76` does. Not tested
  here. Its README says collision is not migrated (`--no-collision`) and that
  skinned meshes need a target skeleton. `nnv apply` makes up for the
  collision: a replacement without any gets the Fallout 34 original's
  collision when their sizes are within 1.25x of each other, their centres
  are within a quarter of that size of each other, the original
  has exactly one Fallout 4 collision object on untransformed nodes, and it
  has no animation, and neither has the replacement. Sizes and centres are
  measured where the shapes are drawn (through node offsets and scales;
  meshes with rotated parts are not compared). Otherwise the report says
  why not. The collision object
  and its Havok data are copied as they are (the layout checks out on a real
  FO4 alarm clock moved onto two real helmets), and BSXFlags bits 1, 6 and 7
  (collision, dynamic, articulated) are carried over (bit 1 is set when the
  original has no BSXFlags); that those are the
  bits that matter is from nif.xml, not tested in game. `nnv selftest`
  counts how many game meshes have collision it could reuse.
- Placement fixes. `nnv apply` warns when a replacement's size differs from
  the original by more than 1.5x, and `nnv testcell` flags a replacement
  whose lowest point sits higher or lower than the original's
  (`bottom_shift`). `apply` lines up floating, sinking and turned
  replacements (see its row above); the terrain rule is checked on one
  mesh in game so far, and rotated parts of static collections aren't
  measured.
- AI upscaling quality. `nnv upscale` only runs the program you give it; the
  default arguments are Real-ESRGAN ncnn-vulkan's (`-i -o -n -s`), so check
  them against your upscaler's `--help`. Without one it uses bicubic.
- Polygon increase for LOD shapes (`BSMeshLODTriShape`): the meaning of
  their per-level triangle counts is undocumented, so `nnv subdivide`
  reports and skips them.
- Collision for animated originals or replacements of another size, new
  collision shapes, animations, LOD.

## Get `nnv.exe`

Either download it: open the repository's **Actions** tab, open the latest
**CI** run, and download the `nnv-windows-x64` artifact.

Or build it: install Rust from <https://rustup.rs>, then in this folder run

```powershell
cargo build --release
# the tool is target\release\nnv.exe
```

## Step 1: check the readers on your files

Paths below are Steam defaults; change them to yours. Leave out games you do
not have. This reads only and takes a few minutes.

```powershell
$steam = "C:\Program Files (x86)\Steam\steamapps\common"
.\nnv.exe selftest `
  --fo4  "$steam\Fallout 4\Data" `
  --fnv  "$steam\Fallout New Vegas\Data" `
  --fo3  "$steam\Fallout 3 goty\Data" `
  --fo76 "$steam\Fallout76\Data" `
  --out nnv-selftest.md
```

Send `nnv-selftest.md` back. Any `FAIL` line names the files that failed.

## Step 2: the pipeline

```powershell
$fo4  = "$steam\Fallout 4\Data"
$fo76 = "$steam\Fallout76\Data"
$fo34 = "D:\Fallout34\Data"      # wherever Fallout 34 put its files
$work = "D:\nnv-work"

# What needs work, ranked. Placement counts come from the plugins
# (use the plugin names Fallout 34 installed).
.\nnv.exe inventory --data $fo34 --plugins "$fo34\Fallout34.esm" `
  --fallback $fo4 --out "$work\inventory"

# Fallout 4's own lighting, per surface class.
.\nnv.exe profile --data $fo4 --out "$work\fo4-profile.json"

# Replacement proposals. Fan-made mods: unpack each into its own folder.
.\nnv.exe match --data $fo34 --plugins "$fo34\Fallout34.esm" `
  --fo4 $fo4 --fo4-plugins "$fo4\Fallout4.esm" `
  --fo76 $fo76 `
  --fanmade "68882=D:\mods\ncr-ranger" "52147=D:\mods\create-a-bot" `
  --out "$work\match"
# review.jsonl has one question per asset. Give it to a language model and
# ask for one JSON line per asset back:
#   {"asset": "<asset>", "answer": "<one candidate path, or none>", "why": "<one sentence>"}
# then merge the answers (anything that is not a listed candidate is refused):
.\nnv.exe review --matches "$work\match\matches.csv" --answers "$work\match\answers.jsonl"
# That writes match\matches-reviewed.csv with a "review" column (agreed,
# changed, rejected). Look it over and edit what you disagree with; the
# commands below read it. (No language-model pass? Copy matches.csv to
# matches-reviewed.csv and edit that.)

# Convert the FO76 materials used by the meshes the review picked. When
# materials share a texture but would change it differently (other _l/_r,
# smoothness or lighting fix), each gets its own copy, named after the
# material path (barrel_d.dds -> barrel_<folder>_<material>_d.dds).
#
# First (once), fit its specular and gloss on the materials Fallout 4 and
# Fallout 76 both ship under the same path (FO76 reused many FO4 assets):
.\nnv.exe calibrate76 --fo4 $fo4 --fo76 $fo76 --out "$work\calibration76.json"
.\nnv.exe convert76 --fo76 $fo76 --meshes "$work\match\matches-reviewed.csv" `
  --profile "$work\fo4-profile.json" --calibration "$work\calibration76.json" --out "$work\mod"

# Copy the FO76 meshes the review picked out of the FO76 archives, convert
# them to FO4 format with Mesh Converter (its CLI, from its README):
.\nnv.exe extract --data $fo76 --list "$work\match\matches-reviewed.csv" --out "$work\fo76-picked"
#   python batch_nif.py "$work\fo76-picked\meshes" "$work\fo76-fo4" --direction 76-to-4 --no-collision
# then point them at the converted materials:
.\nnv.exe nif retarget "$work\fo76-fo4\meshes" "$work\fo76-ready\meshes" --converted "$work\mod"

# Write the accepted replacements (fo4, fo76, fanmade rows of the table)
# at the Fallout 34 paths. Edit decision/best_path in the CSV first to
# overrule a proposal. Replacements without collision (all FO76 ports) get
# the original's when it fits; walk into them in the test cell.
.\nnv.exe apply --matches "$work\match\matches-reviewed.csv" --fo34 $fo34 --fo4 $fo4 `
  --fo76-meshes "$work\fo76-ready" `
  --fanmade "68882=D:\mods\ncr-ranger" "52147=D:\mods\create-a-bot" `
  --out "$work\mod" --report "$work\apply-report.csv"

# Lighting check of Fallout 34's own materials; fixed copies go to the mod.
.\nnv.exe lightfix --data $fo34 --fallback $fo4 --profile "$work\fo4-profile.json" `
  --out "$work\lightfix.jsonl" --apply "$work\mod"
# The same for meshes with lighting values inside them (inline_shader in the
# inventory). Environment maps cannot be switched on this way; the report
# says where one is missing.
.\nnv.exe lightfix --meshes --data $fo34 --fallback $fo4 --profile "$work\fo4-profile.json" `
  --out "$work\lightfix-meshes.jsonl" --apply "$work\mod"
```

Textures and meshes that got no replacement are improved last:

```powershell
# Low-res textures from the inventory, 2x, AI for colour maps:
.\nnv.exe upscale --data $fo34 --list "$work\inventory\inventory.csv" --out "$work\mod" `
  --ai-exe "D:\tools\realesrgan\realesrgan-ncnn-vulkan.exe" --report "$work\upscale-report.csv"

# More polygons for the meshes the review left at "upscale". Add
# --include-skinned to do armour, clothing and creatures too.
.\nnv.exe subdivide --data $fo34 --list "$work\match\matches-reviewed.csv" --out "$work\mod" `
  --report "$work\subdivide-report.csv"

# Last: rebuild broken tangent frames, on every Fallout 34 mesh (or pass
# --list with a mesh list or inventory.csv). Add --add-missing to give
# tangents to shapes that have none.
.\nnv.exe tangents --data $fo34 --out "$work\mod" --report "$work\tangents-report.csv"

# Look at the results in game: a test plugin with every changed mesh next
# to its original (at most 200; --filter clutter to pick some).
.\nnv.exe testcell --data $fo34 --mod "$work\mod" --out "$work\testcell"
```

Install the mod folder, then `testcell` as a second mod after it, enable
`NNVTestCell.esp`, and in the console type `coc NNVTestCell`, then `tcl` to
fly (the cell has no floor). Each row has Fallout 34's original on the left
(negative X) and the changed mesh on the right, both placed at the same
height by their origin, the way the game places them: a replacement whose
origin differs floats or sinks next to the original just as it would in
the world. `nnvtest-index.csv` lists the rows and flags those
(`bottom_shift`). The original keeps its own mesh but uses the same texture and
material paths, so with lighting fixes installed both sides show the fixed
materials: the comparison shows shape, tangent and in-mesh shader changes.
Skinned meshes are left out (they need a body to show properly; wear
them). The lighting is a fixed grey ambient plus one warm light from above,
not a game location's.

All steps write into the same mod folder. The steps that change Fallout
34's own files (`lightfix --apply`, `upscale`, `subdivide`, `tangents`)
start from the mod folder's copy when an earlier step already wrote one, so
a lighting fix survives the polygon increase, and a mesh `apply` replaced
gets its lighting checked instead of being overwritten with Fallout 34's
original. Run them in the order above. Running `upscale` or `subdivide`
again skips files that are already bigger in the mod folder, and a second
`tangents` run finds nothing left to rebuild. A second `lightfix` pass
over its own fixes changes nothing in the tests (a material and an inline
shader; not yet seen on real files). To redo a step from scratch, delete
its files from the mod folder first.

How `nnv subdivide` works: each level (`--levels`, default 1) splits every
triangle into four. New points on smooth edges sit on the curve the
neighbouring normals describe (PN triangles); on hard edges such as a can's
rim they follow the rim. Flat faces stay flat, and a shape where nothing
would move is left alone rather than made heavier. Edges that would turn by
more than `--max-angle` (40 degrees) stay straight, because those are
usually box corners with smoothed shading, and curving them puffs panels
into pillows. Collision stays as it was. The report lists every shape, what
moved, and why a shape was skipped.

Skinned meshes (armour, clothing, bodies, creatures) are left alone unless
you pass `--include-skinned`. With it, each new point gets the average of
its edge's two end points' bone weights (the four heaviest bones kept,
rescaled to add up to 1), so it moves with the same bones. That is an
approximation: check bends such as elbows and knees in game. Open borders
stay straight, so a subdivided piece still meets the body or armour next to
it without a gap in the rest pose; whether a hairline gap shows when the
joint bends is untested. Segmented shapes (`BSSubIndexTriShape`, the ones
with dismemberment and armour-slot segments) keep their segments: each
triangle becomes four in the same place in the list, so every segment's
triangle range is scaled by 4 per level.

How `nnv tangents` works: a normal map is lit through each vertex's
tangent and bitangent, and converters often leave those missing, zero,
swapped or mirrored, which shows as shading that is too dark, too bright
or lit from the wrong side. For every shape with UVs and normals it works
out the frame the UVs imply and compares it with the stored one. A shape is
rebuilt only when more than `--max-share` (20%) of its vertices are more than
`--max-angle` (45 degrees) off or have a zero-length frame. The bitangent
must follow +U. The tangent may follow +V, or be square to the normal and
bitangent: Bethesda's meshes do the latter, so where UVs are sheared their
tangent leans off +V by the shear angle (up to 70 degrees measured). Shapes without tangent data are reported, and get them with
`--add-missing` (the vertex layout this writes matches all 6 real FO4
shapes checked). Where a vertex's UVs collapse to a point or a line, the
texture there is a smear and its frame is borrowed from its neighbours.

Precombined meshes: Fallout 4 draws objects that are part of a cell's
[precombined meshes](https://falloutck.uesp.net/wiki/Precombined_References)
from the files under `meshes\precombined\`, not from the object's own mesh,
so a replaced or subdivided mesh does not show on those objects until the
precombines are rebuilt. `nnv inventory` reads each cell's precombined
reference list and marks meshes placed inside one as `precombined:<n>`
(n placements), and `summary.md` counts the precombined files; `nnv
selftest` reports the cells per plugin. Not checked yet: whether Fallout 34
ships any. Only a cell and references in the same plugin are matched, so a
later patch plugin that rebuilds a cell's precombines is not seen.

`$work\mod` is the override mod. For testing, copy its folders into the
Fallout 4 `Data` folder as loose files; Fallout 4 only lets loose files
override archives with `bInvalidateOlderFiles=1` and `sResourceDataDirsFinal=`
under `[Archive]` in `Fallout4Custom.ini`. To ship it as archives instead:

```powershell
.\nnv.exe ba2 pack "$work\mod" "NNV - Main.ba2"
.\nnv.exe ba2 pack "$work\mod" "NNV - Textures.ba2" --textures
```

Fallout 4 loads archives named after a plugin, so these also need an empty
`NNV.esp` (made in xEdit or the Creation Kit) loaded after Fallout 34.

## How the FO76 conversion works

Fallout 76 materials are physically based: `_l` holds smoothness (red) and
ambient occlusion (green), `_r` holds the reflectance colour F0. Fallout 4
uses one `_s` map: specular level in red, gloss in green.

- `_s` red = square root of the F0 luminance (linear): about 0.2 for paint,
  plastic or wood (F0 = 0.04), about 0.9 for bright metal.
- `_s` green = smoothness times the material's smoothness value. Unchanged by
  default; `--gloss-curve ggx` matches the highlight width instead, through
  the GGX-to-Phong relation and a FO4 exponent of 2^(9 x gloss). That
  exponent is the approximation fo76utils uses, unverified against FO4.
- Diffuse is multiplied by (1 - F0 luminance) in linear light. Fallout 76
  blends metal diffuse toward the reflection, so bare metal albedo barely
  shows there; at full strength under Fallout 4's model, metals look like
  painted plastic.
- `--bake-ao 0.5` multiplies diffuse by the AO map at half strength; FO4
  materials have no AO slot. Off by default.
- The material's specular colour is the average F0 hue of its metal texels.
- With `--profile`, the result is pulled into the band (10th to 90th
  percentile) of FO4 materials of the same class: `specular_mult` and
  `smoothness` move to the nearest edge, environment mapping is turned on with
  FO4's usual cubemap where most FO4 materials of that class use one, and the
  diffuse is rescaled when its brightness is outside the band.
- Output goes under `materials\NNV76\` and `textures\NNV76\` so it never
  replaces a Fallout 4 file of the same name.

## Formats and sources

| Format | Source |
|---|---|
| BA2 (FO4/FO76) | the `bsa` C++ library (Ryan-rsm-McKenzie), xEdit's archive reader |
| BSA v103-105 | the `bsa` library, xEdit's archive reader |
| NIF | niftools `nif.xml` |
| BGSM/BGEM v1-22 | ousnius' Material Editor |
| Plugins | xEdit record definitions |
| DDS | Microsoft DirectX documentation |
| FO76 material model | fo76utils |
| Mesh vertex data (`BSVertexDesc`, `BSVertexData`) | niftools `nif.xml` |
| Curved subdivision | PN triangles (Vlachos, Peters, Boyd, Mitchell, 2001) |

## Tests

```sh
cargo test --workspace
```

Optional real-file tests, skipped unless the variable is set:

- `NNV_TESTING_PLUGINS`: a clone of <https://github.com/Ortham/testing-plugins>.
- `NNV_REAL_SAMPLES`: a folder of `.nif`, `.bgsm` and `.bgem` files (any
  you have); each must parse and write back byte for byte.
