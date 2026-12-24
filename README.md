# CNC-Identifier

Reads a `.stp` file and nothing else, works out how the part is oriented, which features it has and whether it needs
turning, milling or both, then writes the cutting coordinates using standard off-the-shelf tools.

**Status: early.** Simple turned shafts (outside only) and 2.5D milled plates work from `.stp` to G-code. Bores, threads,
side features and mill-turn parts are recognised and planned in part, but not cut yet: such a part gets a report and no
G-code. Nothing has been run on a machine. Simulate and dry-run every program first.

## Use

```bash
pip install -r requirements.txt
```

```bash
python -m cncid samples/parts/T01_motor_shaft.stp -o out/shaft
```

The folder then holds `report.txt` (what was found, assumed and not done), the coordinates (`.cnci`), one G-code program
per side (`_OP10.NC`, `_OP20.NC`) and each stage's result as `.json`. G-code is written only if the simulation passes.

| Option | Meaning |
|---|---|
| `--material steel` | speeds and feeds for another material (default aluminium) |
| `--axis -Z` | set the main axis yourself, in the file's coordinates |
| `--force` | write G-code even if the simulation fails |

Tools and cutting data are in `cncid/tooling/`, stock sizes and allowances in `cncid/planning/stock.yaml`.

## Read more

- [docs/TEAM_PLAN.md](docs/TEAM_PLAN.md): how the work is divided, what is done and what comes next
- [docs/CONTRACTS.md](docs/CONTRACTS.md): the files and rules between the stages
- [docs/OUTPUT_FORMAT.md](docs/OUTPUT_FORMAT.md): the toolpath and the G-code
- [samples/](samples/): 12 sample parts with their ground truth in `manifest.json`

```bash
python -m pytest -q
```

![The sample parts](docs/samples.png)
