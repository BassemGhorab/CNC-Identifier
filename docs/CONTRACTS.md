# Contracts

How the stages talk to each other. Shapes are enforced by `cncid/contracts/schemas.py`; this page gives the meaning.
Correct examples, typed in by hand: `examples/T01_motor_shaft/` and `examples/M01_mounting_plate/`.
Only the Lead changes a contract. Every schema object that has an `info` field accepts anything inside it.

## 1. Functions

| Stage | Function |
|---|---|
| Geometry | `cncid.geometry.load(path, axis=None) -> Part` |
| Features | `cncid.features.recognise(part: Part) -> features` |
| Planner | `cncid.planning.make_plan(part, features, material="aluminium") -> plan` |
| Tooling | `cncid.tooling.select(part, features, plan) -> tools`; `part` may be the `Part`, which gives better clearances |
| Turning, Milling | `cncid.toolpath.turning.make(op, assignment, tool, job) -> moves`, same for `milling` |
| Output | `cncid.output.write_cnci(records, path)`, `write_gcode(records, path) -> [paths]`, `read_gcode(path) -> records` |
| Verifier | `cncid.verify.run(part: Part, features, records) -> verify` |

`Part` = `part.json` in `.data`, the solid in `.shape`, `.faces["f1"]`; everything else is plain dicts. A maker may add plain sentences to `job["warnings"]`; they reach
the report. `op`, `assignment`
and `tool` are one entry each of `plan.operations`, `tools.assignments` and `tools.tools`; `job` holds `part`, `features`,
`plan`, `tools` and `solid` (the `Part`, for stages that need the real geometry). `moves` are only `rapid`, `line`, `arc` and `cycle` records: `cncid/pipeline.py` adds the headers.

## 2. Frames (`cncid/contracts/frames.py`; use it, do not rewrite it)

- **PART**: Z is the main axis, `Z0` the finished front face, material at `Z <= 0`. Used by part, features and plan.
- **SETUP**: the same rule for the side being machined. `setup_from_part` is in the plan. Setup 1 is normally the part
  frame; the back side is `flip(length)`, turned over about X.
- **PLANE**: the setup seen by a tilted tool. All toolpath coordinates are here. `B0 C0` is the setup frame.

Z ranges, `top` and `bottom`: `z_range` (turning) is `[start, end]` in the **PART** frame. `top` / `bottom` (milling) are
heights along the tool axis in the **PLANE** frame.

## 3. part.json

- Face ids `f1, f2, ...` follow `TopExp_Explorer` order of the solid.
- `normal` of a plane points out of the material. `outward` of a curved face is true on the outside of a shaft and false
  inside a hole or an internal fillet.
- `box` is the tight bounding box, `[min, max]`.
- A torus: `radius` is the major one. A cone: `radius` is taken at `origin`, `half_angle` in degrees.

## 4. features.json

- Every face is in exactly one feature or in `unrecognised`. `check_chain` enforces it.
- `at` = centre of the mouth, `dir` = unit vector **into** the material. Equal features form one entry with `count` and
  every position in `at`.
- `depth` of a hole is the full-diameter depth from the mouth; a drilled tip is `tip` (its included angle) and not in `depth`.
- `z` = `[front, back]` of a turned feature. An `od_step` runs from the shoulder in front to its own shoulder.
- A shoulder face belongs to the smaller step it ends. Groove walls belong to the groove.
- `turned_profile`: the finished half-section as `[radius, z]`, front to back, `outer` from the axis (or
  the edge of the bore) at the front to the same at the back; `inner` from the front of the bore to its back; `[]` if there is none. Grooves included.
  The centre of an arc may lie beyond the axis: a negative radius (ball ends, waists).
- `contour` of a milled feature: at the mouth, in PART coordinates, counter-clockwise **seen from the tool**.
- `depth` of a hole that breaks into another one ends where the last of its wall ends, not where it first breaks through.
- `size` = `[x, y]` in the frame of the plane whose tool cuts along `dir`.
- Stacked holes measure `depth` from the shared outer mouth and carry `parent`.
- Grouped features: `contour` belongs to `at[0]`; `info.contours` has one per position.
- Steps and open pockets: `contour` is the open run of walls, with the removed material on its left.
- `chamfer`, `fillet`: `contour` is the sharp edge as if it were not broken. `width` is taken off the top face, `depth` off
  the wall, `angle` is measured from the tool axis; `info.material` is the side of the contour that has the material.
  Outlines, pockets and end faces are sized as if their edges were sharp.
- A ring groove in a face is a `pocket` with an island; `turned_profile` passes over it.
- A keyway open at the end has `closed: false`. A channel with several wall runs lists them in `info.runs`.
- A through hole countersunk at both ends has the far one in `info.back`: `csink_dia`, `csink_angle`, `at`, `dir`.
- `info.bridged`: an `od_step` where milling has removed all of the round; the profile runs at the largest radius left there.
- A curved face that no rule takes is a `freeform_surface` with `dir`; `info.dirs` when it takes several directions to see
  all of it, `info.levels` the heights in each. A flat one is a `flat_face` or `angled_face`; `info.wall` means it is cut with
  the side of the tool. Only what no straight tool can see stays in `unrecognised`.
- An `outer_profile` whose walls are interrupted by steps or bosses follows its largest upright cross-section;
  `info.levels` = `[top, low]` says where that holds (also on a `pocket` with posts in its walls). `info.wall` also marks an
  upright `freeform_surface` or `fillet`. `contour` is missing, with a warning, when no clean outline exists.
- `floor_r` is the smallest fillet at the foot of the walls; `info.sharp_foot` when another part of the foot is sharp.
- An `id_groove` across the main axis, such as a circlip groove in a cross bore, has `at`, `dir` and `depth` like a hole. A
  slotting cutter mills it (`t_slot_mill`), if one fits down the hole and is no wider than the groove.
- `dovetail`: flat walls that lean over a flat floor and run straight out at one end or both; a groove (two walls), a slide
  that stands between two of them, or one wall alone. `at` on the floor, `dir`, `depth`, `angle` between floor and wall inside
  the material that is removed (45, 55, 60), `floor_width` and `width` (at the mouth) for a groove. `info.walls`: one per wall
  `{"foot": [p, q], "into": [x, y, z]}`: the sharp edge between floor and wall, and the direction from it into the material.
- `info.open_floor`: a closed pocket, slot or keyway whose floor is partly open, because it breaks into a bore.
- A hole with several countersinks has the further ones in `info.sinks`: `at`, `dir`, `csink_dia`, `csink_angle`, `dia` each.
  The edge where it opens into the floor of a larger hole belongs to the smaller one.
- `flat`: `at` lies on the round envelope, `info.normals` has the directions.
- `thread_hint`: such as `"M6 tap drill"`. A hint only.

## 5. plan.json

- `leave` is material left for finishing: `x` per side for turning (a radius value), `wall` / `floor` for milling.
- Every feature is in an operation or in `not_planned` with a reason. One operation uses one tool.
- `info.reach`: how far a grooving insert must reach so that its holder clears a shoulder beside the groove.
- `info.long`, `info.narrow`: this way was tried and the holder, or the width of the tool, was in the way: take a longer or
  slimmer one; on finish turning `narrow` is the next smaller nose. `info.faces`: only these faces. `info.half`: one of two halves that meet in the middle of the part.
- `info.gap`: narrowest gap between bosses that the cutter must pass; `info.floor_r`: radius at the foot of a wall that the
  cutter must have. The header of `cncid/planning/__init__.py` lists every other `info` field.
- `info.drilled`, `info.mouth`: the hole is already drilled to that diameter from that height; the `bore_mill` only takes out
  the cone at its bottom. `info.point`: angle of the cone drawn at the end of a drilled hole. `info.hand: left`: the insert
  feeds from the chuck to the free end. `info.groove` with `info.hole_dia`: a `t_slot_mill` op that cuts a ring groove in a
  hole of that diameter; `dia` is the groove's.
- `holding.z` is the gripped zone, PART frame. No part of a tool may enter it, a drill's tip
  included, not even in the middle of the stock. The plan must hold low enough for the tip of every through drill to break out.

## 6. tools.json

- One assignment or one refusal per operation. A refusal names the reason and the closest tool.
- `rpm` for constant speed; `css` (m/min) with `max_rpm` for constant surface speed.
- `info.notes`: short plain sentences for the operator. They appear in the report and as `(NOTE - ...)` in the G-code.
- `info.reach`: how deep the tool may work: longer than `flute_len` for a necked mill, shorter for a drill (room for the
  chips). Missing = `flute_len`.
- `lead_angle`: between the feed direction and the main cutting edge. With `insert_angle` it gives the free angle behind
  the nose: `180 - lead_angle - insert_angle`. A descending profile steeper than that needs another tool.

## 7. The neutral toolpath, `.cnci`

One JSON record per line: `program`, every `setup`, every `tool`, then operations: `op`, moves, `end_op`.

- `p` is `[x, y, z]` in the PLANE frame. **X is a radius, always.**
- Every operation starts and ends with a `rapid` to a point clear of stock and holding.
- `arc`: `centre` absolute, `axis` `"z"` for milling and `"y"` for turning, `ccw` seen from the positive end of that axis.
  For both this makes `ccw: true` a `G03`. An arc in the XY plane may change Z evenly: that is a helix.
  Equal start and end mean a full circle; the G-code writer splits it.
- `cycle`: `at` = `[x, y]` positions, `clear` and `bottom` = heights of the tool point, `peck` = step. The tool goes at
  rapid to each position at `clear`, feeds to `bottom`, and returns to `clear`.
- `f` is in the `feed_unit` of its `op`.

- `setup.holding_z`: the gripped zone from the plan, PART frame. The Verifier fails a tool that enters it.

**The programmed point**

| Tool | Point |
|---|---|
| End mill, bull mill, ball mill, face mill | centre of the lowest point, on the axis |
| Drill, spot drill, centre drill, tap, reamer | the very tip |
| Turning insert | the imaginary sharp corner. Nose centre = `p - nose_r * tip`, as `(x, z)`; `tip` is `[-1, -1]` for an outside tool feeding to -Z, `[-1, 1]` for a left-hand one feeding to +Z (`info.hand: left` in the plan), `[1, -1]` for a boring bar |
| Grooving insert | the cutting corner on the -Z side: `tip` `[-1, -1]` outside, `[1, -1]` inside. The insert spans `z` to `z + width` |

## 8. verify.json

`max` values are distances in mm from the finished surface. `passed` is true only without gouges, collisions and uncut
material above `tolerance`. `safe` is true when there is no gouge, no
collision and nothing that could not be checked, whatever material is left.

Pipeline rule: `passed` writes `<part>_OP10.NC`; `safe` only writes `<part>_INCOMPLETE_OP10.NC` and the report lists what is
left; neither writes nothing, unless forced (`_FAILED`).

**Sharp inner corners.** A design corner drawn with no radius cannot be cut sharp: an insert leaves its nose radius. Such a
corner is accepted when what remains is a fillet of **0.4 mm radius or less**, and every one is listed in `corners` and
shown to the user. It is an assumption about the drawing, not a pass by tolerance: anything larger, or any uncut material
that is not such a corner fillet, fails as usual. A corner that the design gives a radius gets no allowance.

## 9. Rules for complete parts (stages C and D)

**Setups.** The target is a mill-turn machine: B tilts the tool from 0 to 90 degrees and C turns the part. Side, radial and
angled features are cut in setup 1 or 2 in a tilted plane, `frames.plane_for(direction in the SETUP frame)`; there is no
extra setup for them. A direction that needs more than B90 in one setup is within B90 in the other. Two setups at most.
`setups` in the samples' manifest counts setups on a 3-axis machine and is not a target.

**Order on turned parts.** Face, rough outside, drill, bore, finish outside, grooves, then milling and drilling with the
live tool, all in the setup where the zone is free. On-axis holes are drilled with the rotating tool (`mode: "mill"`,
`drill`, at X0 Y0). The drill op of a `bore`, which has no `at`, carries `info.at` in the PART frame. Bores: drill the largest suitable size, then `id_rough`, `id_finish`; a bore too small for a boring bar
is drilled to size and only its chamfers are bored.

**Area milling.** `area_rough` and `area_finish` clear, from `top` to `bottom` in the op's plane, all stock that is not
under the finished part: at height z the tool must stay clear of the part's shadow, the outline of everything of the
finished solid above z, taken from `job["solid"]`. They cover outer profiles with steps, open slots, open pockets, bosses,
flats and ears in one go, and every flat floor is met exactly. `leave` as usual. `info.limit` = `[xmin, ymin, xmax, ymax]`
in the plane frame, when given, bounds where material is removed (the cutter may overhang into air, never into material
outside it). Closed pockets and plain outlines may keep their own operations.

**Free-form.** `area_rough` in levels, `surface_finish` with a ball mill over the surface, `waterline_finish` with an end
mill where a ball cannot reach the foot of a steep wall.

**T-slot.** The neck as an open slot, then `t_slot_mill`, entered from the open end.
**Dovetail.** First all that a straight cutter can take between the upper edges, down to the floor; then `dovetail_mill` along each
foot, entered from an open end, never from above. The `dovetail_cutter` has its largest `dia` at the bottom, measured
at the sharp corner where bottom and flank would meet (`corner_r` only rounds it, so a real cutter measures less), `angle` between
its bottom and its flank, `flute_len` as the height of the cone, `corner_r` at the tip, and `neck_dia` where the cone ends. Its
angle must be the wall's within 0.1 degree and its cone at least as high as the wall.

**What no tool can do.** A sharp vertical corner in a pocket is milled with a sensible small cutter; the assignment carries
`info.leaves_corner_r`, and the part ends `safe` but not `passed`.

**Tapping.** `make_plan(..., tap=True)` adds a `tap` operation after the drill of every hole with a `thread_hint`.

**Tilted planes and the grip.** Tool, shank and holder must stay above `holding.z`. For a tool at B90 that is its radius,
so the plan leaves at least 32 mm between the axis of a side feature and the grip, or the feature's half-width plus 10 mm
where that is more, by using longer stock.

**Rapids.** Controls may move the axes at their own rates, so a rapid must also be free of material when both axes first move
at the same rate and the longer one then finishes alone. The Verifier checks the straight line and that dogleg.
In an oblique plane (B strictly between 0 and 90) the control's axes are not the plane's, so even a move along the tool
would sag. The G-code writer therefore writes every rapid there as `G01 F5000.`, which is always straight, and the reader
turns it back into a `rapid`. The Verifier checks only the straight line in those planes.
