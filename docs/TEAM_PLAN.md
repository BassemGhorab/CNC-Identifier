# Team plan

Goal: load a `.stp` file and, from only that, get the part's orientation, its features, the process (turning, milling or
both), a choice of standard tools, and the cutting coordinates, ending in G-code in the style of the reference programs.

## 1. The chain

```
.stp -> ORIENT -> FEATURES -> PLAN (process, stock, setups, order) -> TOOLS -> TOOLPATHS -> VERIFY -> neutral file -> G-code
        Geometry   Features    Planner                                Tooling   Turning      Verifier   Output
                                                                                Milling
```

Each arrow is a JSON file with a fixed shape (a *contract*). Every stage can then be run alone, inspected by eye and
tested with a hand-written input, and nobody waits for the stage before them.

## 2. The team

One lead and eight specialists. Each owns one folder and its tests, and edits nothing outside them.

| # | Role | Owns | Your requirement it covers |
|---|---|---|---|
| 0 | **Lead** | `cncid/contracts/`, `cncid/cli.py`, CI | Everything fits together |
| 1 | **Geometry** | `cncid/geometry/` | Load the `.stp`, fix its orientation |
| 2 | **Features** | `cncid/features/` | Find and separate the features |
| 3 | **Planner** | `cncid/planning/` | Turning, milling or both; the assumed raw material; the order of work |
| 4 | **Tooling** | `cncid/tooling/` | Choose from standard off-the-shelf tools |
| 5 | **Turning** | `cncid/toolpath/turning/` | Coordinates for turned features |
| 6 | **Milling** | `cncid/toolpath/milling/` | Coordinates for milled and drilled features |
| 7 | **Output** | `cncid/output/` | NCI-like file, then G-code |
| 8 | **Verifier** | `cncid/verify/`, `samples/` | Proof that the coordinates make the part |

### 0. Lead
- Write the contracts, the package skeleton, and one hand-made example of every contract file for `T01` and `M01`.
- The only one who changes a contract. Merges the work, runs the whole chain, decides disputes.
- Command line: `python -m cncid part.stp -o out/`, with a readable report of what was found, assumed and left uncut.

### 1. Geometry
- Read STEP AP203, AP214 and AP242, in mm or inch; repair small faults; reject non-solids and assemblies clearly.
- Orientation, in this order (evidence in section 5):
  1. Is the outermost surface a cylinder that spans the part's full radius? Its axis is Z.
  2. Otherwise score the flat-face normals by how many features open towards each, then by face area.
  3. Longest axis only breaks ties.
  Not for a part that would stand more than 3 times as high as its longer footprint side (2 times above 120 mm): it lies
  down. Surface hidden from both ends costs score; a tilted direction must reach waste that the straight ones do not.
- Choose the front end, put `Z0` on the finished front face, fix the C zero on a feature, and report the confidence and
  the runner-up. A `--axis` option overrides it.
- **Done when** every sample's axis is within 0.01 degrees of truth, also after 50 random rotations of each.

### 2. Features
- Build the graph of faces and their convex or concave edges; assign faces to features by rules.
- Turned: faces, steps, tapers, grooves, bores, undercuts. Milled: outer profile, step, slot, keyway, T-slot, open and
  closed pocket, boss, flat, angled face. Holes: through, blind, counterbored, countersunk, on a circle or grid.
- Join features interrupted by others (the pin hole through two ears, a gallery crossed by ports).
- **Every face belongs to one feature or is listed as `unrecognised`.** Nothing is dropped silently.
- **Done when** every feature in `manifest.json` is found with dimensions within 0.01 mm, and nothing is invented.

### 3. Planner
- Process: all surfaces turnable = turning; a turned envelope with other features = both; no turned envelope = milling.
- Raw material: smallest standard bar, plate or block that covers the part plus a machining allowance.
- Setups (each side the part must be held from), then order: face, rough, drill, finish, groove, thread; big to small.
- State what is held where. The `.stp` does not say, so this is always reported as an assumption.
- **Done when** process, setup count and stock match the manifest, and no feature is cut before it can be reached.

### 4. Tooling
- `catalogue.yaml` of standard sizes: ISO turning inserts and holders (CNMG, DNMG, VNMG, grooving, threading), DIN 338
  drills, ISO taps, end mills (flat, bull-nose, ball), face mills, chamfer and T-slot cutters, reamers.
- Choice by hard limits first (corner radius, reach, neck and holder clearance, insert angle), then the most rigid tool, then
  the fewest tool changes. If nothing fits, say why and name the closest.
- Speeds and feeds per material group, each value with its source.
- **Done when** every choice in the samples passes the limits, and the sharp pocket in `E01` is refused with a reason.

### 5. Turning
- Work in the (radius, Z) half-section: facing, roughing, finishing with nose-radius compensation, grooving, boring,
  threading, cut-off.
- Keep the insert's back angle clear of the profile; leave what it cannot reach for another tool.
- **Done when** `T01` to `T03` simulate clean within 0.02 mm.

### 6. Milling
- 2.5D in any tilted plane: facing, contours, pockets with islands, slots, helical entry, lead-in and lead-out, depth passes.
- Drilling cycles, including tilted holes, radial holes and holes on a circle.
- `E02` (free-form) is reported as not supported at first; surface finishing with a ball mill comes last.
- **Done when** `M01` to `M04` and the milled features of `X01` to `X03` simulate clean within 0.05 mm.

### 7. Output
- Write both formats in [OUTPUT_FORMAT.md](OUTPUT_FORMAT.md). The reference programs are used for format only.
- Write a small reader for the G-code, so that the output can be read back and compared.
- **Done when** the G-code, read back, gives the same moves as the neutral file to 0.001 mm.

### 8. Verifier
- Remove material from the stock along the coordinates and compare the result with the `.stp`: uncut material, gouges,
  rapid moves through material, holder collisions.
- Works from the neutral file and the `.stp` only, never from the toolpath code, so the check stays independent.
- Owns the sample parts, and keeps 6 more **hidden** ones that the others do not see until the end of each stage. This
  shows whether the rules work in general or were only fitted to the 12 known parts.
- **Done when** it catches a set of deliberately broken toolpaths, and passes the good ones.

**Exams so far.** Exam 1 (H, 8 parts) and exam 2 (J, 10 parts) were run unseen; exam 3 (K, 12 parts) was opened to the team
before it was used. Exam 4 (L, 12 parts) was
run unseen on frozen code: 6 right, 6 not (4 unfinished, 2 faults in the program), none unsafe. All are development
material now. Because hand-made parts keep finding new gaps, `tests/random_parts.py` generates them by the hundred. On commit 3ba9938 the
Lead's count on 200 untouched seeds (1001-1200) gave 197 complete, 3 safe but incomplete, none unsafe. Exam 5 (P, 16 parts,
sealed, same commit): 11 right, 5 unfinished, none unsafe with G-code; one unsafe plan was stopped by the Verifier.
On 150 untouched seeds of the harder generator (2001-2150, commit 1b4e75a) 135 were complete, 15 safe but incomplete, none
unsafe; the independent check agreed on all 135. Exam 6 (Q, 16 parts, sealed, same commit): only 9 right, one crash, one sound
file refused. So 40 more realistic parts were drawn for development, R and S, and run once before anyone saw them.
On first sight 24 of these 40 came out as expected.
Exam 7 (T, 16 parts, sealed, commit 845715c): 9 right; one unsafe plan was stopped by the Verifier. It led to dovetails, inch drills and
several rules. Acceptance test (U, 16 parts, sealed, commit beb084b): 11 right, one plan stopped by the Verifier. On the same commit
136 of 150 untouched seeds (2201-2350) were complete and 14 safe but incomplete; the independent check agreed on all 136.

**Final state** (commit 6aadf7c): of all 158 parts 148 are complete and 10 safe but incomplete: seven for sharp inner corners, two for
a keyway in a bore, one for a bore 37 diameters deep. On 100 untouched seeds (2351-2450) 92 are complete, 7 safe but incomplete, and one
(2361, a groove 0.04 mm deeper than the insert reaches) was stopped by the Verifier. The independent check agrees on every
complete part. All parts are open now; a further exam needs new ones.

## 3. The contracts

| File | Written by | Main fields |
|---|---|---|
| `part.json` | Geometry | setup frame, `file_from_setup`, envelope, confidence, faces with ids |
| `features.json` | Features | id, type, dimensions, position, direction, face ids, `unrecognised` |
| `plan.json` | Planner | process, stock, setups, ordered operations with feature ids, assumptions |
| `tools.json` | Tooling | per operation: catalogue id, geometry, speed, feed, reason, or why refused |
| `<part>.cnci` | Turning, Milling | the neutral toolpath, one record per line |
| `verify.json` | Verifier | uncut volume, gouges, collisions, pass or fail per feature |

Shared rules: mm, right-handed, tool axis +Z, X as a radius everywhere except in the final G-code.

## 4. Order of work

| Stage | Who | Result | Gate |
|---|---|---|---|
| **A. Contracts** | Lead | Contracts, skeleton, hand-made examples | Examples validate |
| **B. Thin slice** | All eight in parallel | `T01` and `M01` go from `.stp` to G-code | Both simulate clean |
| **C. Breadth** | All eight in parallel | `T02` `T03` `M02` `M03` `X01` `X02` | All clean, plus 3 hidden parts |
| **D. Hard cases** | Features, Tooling, Milling, Verifier | `M04` `X03` `E01`; `E02` honestly refused | All clean, plus 3 hidden parts |
| **E. Later** | To be decided | Free-form surfaces, sub-spindle, a 3D viewer | - |

**Status.** Stages A to D are done, and of E the free-form surfaces. What the program can and cannot do is in the
[README](../README.md); how it did in every test is at the end of section 2.

Stage B is narrow on purpose: a wrong contract should show up on two parts, not on twelve.

## 5. What was checked before planning

**The CAD kernel works here.** OpenCASCADE (`cadquery-ocp`) installs on Python 3.13, and wrote and re-read all 12 samples
in three STEP versions and two units, with volumes, faces and hole positions intact.

**Orientation by longest axis is not enough.** Error against the true axis, in degrees:

| Part | Longest axis | Biggest flat face | Round envelope first, then flat face |
|---|---|---|---|
| T01 shaft, X01 flanged shaft, X02 hex fitting | 0 | 0 | 0 |
| T02 sleeve, T03 pulley, X03 nozzle flange | **90** | 0 | 0 |
| M01 plate, M03 manifold, E01 fixture, E02 core | 90 | 0 | 0 |
| M02 bearing block, M04 clevis | 90 | **90** | **90** |

Short, wide round parts defeat the longest-axis rule. M02 and M04 have their biggest flat on the side, which is why the
Geometry role scores by features as well. The same trial also got turning, milling or both right on all 12. That is a good
sign and no more: the parts are few and were made for this project.

## 6. What a `.stp` file does not contain

These are assumed and always printed in the report, never hidden.

| Missing | Default |
|---|---|
| Material | Aluminium, `--material` to change it |
| Threads (usually exported as plain holes) | Drilled only, and flagged "matches M6 tap drill"; `--tap` to cut them |
| Tolerances and surface finish | One finishing pass everywhere |
| How the part is held | Three-jaw chuck or vice |

The output is a starting point for a programmer. It has not been proven on a machine and must be simulated and dry-run
first.
