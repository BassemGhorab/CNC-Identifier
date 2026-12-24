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
| Tooling | `cncid.tooling.select(part, features, plan) -> tools` |
| Turning, Milling | `cncid.toolpath.turning.make(op, assignment, tool, job) -> moves`, same for `milling` |
| Output | `cncid.output.write_cnci(records, path)`, `write_gcode(records, path) -> [paths]`, `read_gcode(path) -> records` |
| Verifier | `cncid.verify.run(part: Part, features, records) -> verify` |

`Part` = `part.json` in `.data`, the solid in `.shape`, `.faces["f1"]`; everything else is plain dicts. `op`, `assignment`
and `tool` are one entry each of `plan.operations`, `tools.assignments` and `tools.tools`; `job` holds `part`, `features`,
`plan` and `tools`. `moves` are only `rapid`, `line`, `arc` and `cycle` records: `cncid/pipeline.py` adds the headers.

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
- `contour` of a milled feature: at the mouth, in PART coordinates, counter-clockwise **seen from the tool**.
- `depth` of a hole that breaks into another one ends where the last of its wall ends, not where it first breaks through.
- `size` = `[x, y]` in the frame of the plane whose tool cuts along `dir`.
- Stacked holes measure `depth` from the shared outer mouth and carry `parent`.
- Grouped features: `contour` belongs to `at[0]`; `info.contours` has one per position.
- Steps and open pockets: `contour` is the open run of walls, with the removed material on its left.
- `flat`: `at` lies on the round envelope, `info.normals` has the directions.
- `thread_hint`: such as `"M6 tap drill"`. A hint only.

## 5. plan.json

- `leave` is material left for finishing: `x` per side for turning (a radius value), `wall` / `floor` for milling.
- Every feature is in an operation or in `not_planned` with a reason. One operation uses one tool.
- `holding.z` is the gripped zone, PART frame. No part of a tool may enter it, a drill's tip
  included, not even in the middle of the stock. The plan must hold low enough for the tip of every through drill to break out.

## 6. tools.json

- One assignment or one refusal per operation. A refusal names the reason and the closest tool.
- `rpm` for constant speed; `css` (m/min) with `max_rpm` for constant surface speed.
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
| Turning insert | the imaginary sharp corner. Nose centre = `p - nose_r * tip`, as `(x, z)`; `tip` is `[-1, -1]` for an outside tool feeding to -Z, `[1, -1]` for a boring bar |
| Grooving insert | the cutting corner on the -Z side: `tip` `[-1, -1]` outside, `[1, -1]` inside. The insert spans `z` to `z + width` |

## 8. verify.json

`max` values are distances in mm from the finished surface. `passed` is true only without gouges, collisions and uncut
material above `tolerance`. Pipeline rule: **no G-code is written when `passed` is false**, unless forced.

**Sharp inner corners.** A design corner drawn with no radius cannot be cut sharp: an insert leaves its nose radius. Such a
corner is accepted when what remains is a fillet of **0.4 mm radius or less**, and every one is listed in `corners` and
shown to the user. It is an assumption about the drawing, not a pass by tolerance: anything larger, or any uncut material
that is not such a corner fillet, fails as usual. A corner that the design gives a radius gets no allowance.
