# CNC-Identifier

Reads a `.stp` file and nothing else, works out how the part is oriented, which features it has and whether it needs
turning, milling or both, then writes the cutting coordinates using standard off-the-shelf tools.

**Nothing has been run on a machine.** Every program is simulated here before it is written, but simulate it again in your
own software and dry-run it first.

## Use

```bash
pip install -r requirements.txt
```

```bash
python -m cncid samples/parts/T01_motor_shaft.stp -o out/shaft
```

Half the parts take less than 10 seconds; some with many curved surfaces take several minutes. The output folder then holds:

| File | What it is |
|---|---|
| `report.txt` | what was found, assumed, chosen and not done, in plain words |
| `<part>.cnci` | the cutting coordinates, one move per line (like a Mastercam NCI file, but readable) |
| `<part>_OP10.NC`, `_OP20.NC` | G-code, one program for each side the part is held from |
| `part`, `features`, `plan`, `tools`, `verify` `.json` | the result of each stage |

| Outcome | Exit code | G-code |
|---|---|---|
| Complete: the simulated part matches the `.stp` | 0 | written |
| Safe, but some material is left; the report says where and why | 2 | written, named `_INCOMPLETE` |
| The simulation found a gouge or a collision, or the file cannot be used | 1 | none |

| Option | Meaning |
|---|---|
| `--material steel` | `aluminium` (default), `steel` or `stainless`; the `.stp` does not say |
| `--tap` | cut metric threads too, where a hole has the size of a tap drill; otherwise it is only drilled |
| `--axis -Z` | set the main axis yourself, in the file's coordinates |
| `--force` | write G-code even if the simulation fails (named `_FAILED`; never cut with it) |

Tools and cutting data are in `cncid/tooling/`, stock sizes and allowances in `cncid/planning/stock.yaml`. Both are plain
text: put in the tools you own.

## What it can do

- **Turning:** faces, steps, tapers, curved profiles, grooves, bores, undercuts, from both ends.
- **Milling, also in tilted planes:** outlines, steps, slots, keyways, T-slots, dovetails, pockets with islands, bosses, flats,
  angled faces, chamfers, roundings, free-form surfaces with a ball cutter.
- **Holes** in any direction: drilled, bored, counterbored, countersunk, stepped, ring grooves inside; metric threads on request.
- **Both together** on parts that are round outside, with driven tools on the lathe.

## How well it works

| Parts | Complete | Safe but incomplete | Stopped by the simulation |
|---|---|---|---|
| 158 realistic parts (shafts, brackets, housings, valves ...), all known during development | 148 | 10 | 0 |
| 100 new computer-generated parts, never seen before | 92 | 7 | 1 |

On **ordinary parts it has never seen** expect less. In the last test, 16 parts drawn by someone who had not seen the program,
11 came out as they should at the first try, and 9 of 16 in each of the two tests before. The misses were then mended, so they
are in the first row now, but the next new part may well bring up something else. No unsafe G-code was written in any of these
tests: what does not work ends as an incomplete program with a list of what is left, or without G-code.

A second, independent check, which follows the finished G-code with the tool sizes and compares with the `.stp`, agrees with the result on all complete parts.

## What it cannot do

- Threads on the lathe, inch threads, cutting the part off, keyways in bores, more than two clampings, and anything that no
  standard cutter reaches, such as sharp inner corners in deep pockets. The report names what is left.
- Sharp inner corners keep the tool's radius of up to 0.4 mm. That counts as complete; the report mentions it.
- Tolerance: a part passes within 0.02 mm if only turned, 0.05 mm if milled. Fits and surface finish are not in a `.stp`.

## Check before you cut

- Material, raw stock and clamping are assumed and listed in the report. Chuck and vice grips can be short.
- The G-code follows the style of the reference programs. Four things could not be confirmed from them: the spindle direction of
  turning tools and the angle of the tilting head (the program header says `CHECK`), what `M248` does, and whether the
  control taps in steps when `G84` carries a `Q` value.
- Some tool sizes (holder diameters, necks, tip radii of dovetail cutters) are marked as unverified in `catalogue.yaml`. Compare
  them with your tools. A warning also tells where an end mill plunges straight into solid material.
- Badly damaged `.stp` files can stop the CAD library with an error, or in rare cases be read wrongly. Look at the report's sizes.

## Read more

- [docs/TEAM_PLAN.md](docs/TEAM_PLAN.md): how the work was divided, and all test results
- [docs/CONTRACTS.md](docs/CONTRACTS.md): the files and rules between the stages
- [docs/OUTPUT_FORMAT.md](docs/OUTPUT_FORMAT.md): the toolpath and the G-code
- [samples/](samples/): 12 sample parts with their ground truth in `manifest.json`

```bash
python -m pytest -q -n 4
```

```bash
python tests/nc_check_any.py part.stp out/part
```

The second one is an independent check: it follows the G-code and compares with the `.stp`.

![The sample parts](docs/samples.png)
