# Output format

Two outputs, written from the same data:

1. **Neutral toolpath** (`<part>.cnci`): the generic cutting coordinates, playing the role of Mastercam's NCI.
2. **G-code** (`<part>.NC`): the final stage, in the Mastercam "Generic Fanuc Mill-Turn" style.

The G-code rules below were read from the five reference programs in MatrixPost `REFERENCES/Verification`. The
baseline is the single-spindle style of `11-1.NC`, `O7709.nc` and `O7710.NC`. The two SMX programs add a sub-spindle,
two turrets and polar mode; those are not specified here (see the last section).

## 1. Neutral toolpath

One JSON record per line, so that it can be read by eye, compared with `diff` and streamed. It is inspired by NCI but is
not a Mastercam file: Mastercam will not open it.

```
{"rec":"program","part":"X01_flanged_shaft","units":"mm","stock":{"form":"round_bar","dia":95,"len":97}}
{"rec":"setup","id":1,"file_from_setup":[[...],[...],[...]],"spindle":"main"}
{"rec":"tool","t":1,"catalogue":"DRILL_D9_HSS_DIN338","kind":"drill","dia":9,"point_angle":118}
{"rec":"op","n":4,"name":"AXIAL_DRILLING","mode":"mill","features":["F07"],"t":1,"plane":{"B":0,"C":0},"rpm":3500,"feed":[100,"mm/min"]}
{"rec":"rapid","p":[35,0,10]}
{"rec":"line","p":[35,0,-12]}
{"rec":"arc","p":[40,5,-12],"centre":[35,5,-12],"axis":[0,0,1],"ccw":true}
{"rec":"cycle","kind":"peck","clear":5,"depth":-15.6,"peck":3,"at":[[35,0,0],[17.5,30.311,0]]}
{"rec":"end_op"}
```

Rules:

- Coordinates are tool-tip positions in the active plane, in mm. X is always a **radius** here, turning included.
  Conversion to diameter happens in the G-code writer and nowhere else.
- Arcs carry an absolute centre. Feeds carry their unit.
- Each `op` names the features it cuts. That link is what makes the output explainable and checkable.

## 2. G-code: general

| Item | Rule |
|---|---|
| Frame | mm, `Z0` = finished front face, material at `Z` negative, `G54` |
| Lines | CRLF; first and last lines `%`; ends `M05`, `M01`, `M30` |
| Header | `O0000 ( UPPER TURRET )`, bracketed comments, one tool line per tool, `G28 U0. V0.`, `G28 W0.` |
| Numbers | at most 3 decimals, trailing point kept on whole numbers (`X65.`), no leading zero on X Y Z I J K (`-.566`) |
| Modal | a motion code or coordinate that has not changed is not repeated |
| Sequence numbers | `N100`, then steps of 10, at each tool call and at the `P` / `Q` lines of a turning cycle |
| Comments | must not carry personal names or file-server paths, which the reference headers do |

**Diameter or radius.** In turning operations X is a **diameter** while I is a radius value. In milling and drilling X is
a **radius**.

**Arcs.** `I J K` are incremental from the arc's start. All 12,802 arcs checked in the three baseline programs agree.

## 3. G-code: one operation

```
N130
(OPERATION # 3)
(AXIAL_DRILLING_XC)
G00 G28 U0. V0.                         retract
(T001001 | D5_DRILL |  DIA. -  5)
M35                                     milling mode; M34 = turning mode
G54
T001 T004 M6 D001                       tool, next tool, change, offset
G97 S3500 M03 R12                       live-tool spindle; R11 = main spindle
...
G00 G28 U0. V0.
M05 R12
M01
```

An operation that keeps the previous tool has no tool-call block; it starts at its comment and carries on.

| Case | Form |
|---|---|
| Turning speed | `G97 S<rpm> M03 R11`, approach, `G92 S2000`, `G96 S<m/min> R11`, feed `G95` (mm/rev) |
| Milling speed | `G97 S<rpm> M03 R12`, feed `G94` (mm/min) |
| Rough turning | `G71 U<depth> R<retract>` then `G71 P Q U<X allowance, diameter> W<Z allowance> F`; negative U for a bore |
| Rough facing | `G72 W R` then `G72 P Q U W F` |
| Thread turning | `G76 P010060 Q100 R020` then `G76 X<root dia> Z<end> P Q F<pitch>` |
| Drill, tap, ream | `G83 Z R0. Q<peck, microns> F`, `G84 ... F<rpm x pitch>`, `G85 Z R F`; then one line per further position; `G80` |
| Holes on a circle | X fixed, one `C` angle per hole, `M89` on every cycle line, `M90` first |
| C axis | `M90` before it turns; `M89` / `M88` hold it (read from use, not from a manual: confirm) |
| B axis | `M107` before it turns, `M106` after (read from use: confirm) |

**Tilted plane.** `B<angle>`, then `G68.1 X0. Y0. Z0. I0. J1. K0. R<angle>`, cancelled by `G69.1`. Inside it:

```
x_local = X cos B - Z sin B        y_local = Y        z_local = X sin B + Z cos B
```

All 89 tilted-plane blocks in the five programs obey this to 0.01 mm. B90 gives a radial hole, B45 a 45 degree face.

## 4. Not specified yet

- Sub-spindle and lower turret (`R21`, `R22`, `M134`, `M135`, wait codes, part transfer).
- Polar milling `G12.1` / `G13.1`, where X follows a different convention from the baseline.
- `G87` / `G88` / `G89` radial cycles in `G19`. The baseline drills radially in a tilted `G17` plane instead.
- Simultaneous 5-axis (`G43.4`).
