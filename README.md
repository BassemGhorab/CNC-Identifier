# CNC-Identifier

Reads a `.stp` file and nothing else, works out how the part is oriented, which features it has and whether it needs
turning, milling or both, then writes the cutting coordinates using standard off-the-shelf tools.

**Status: planned, not built.** What exists today is the plan, the output specification and the sample parts.

- [docs/TEAM_PLAN.md](docs/TEAM_PLAN.md): the team, who owns what, the order of work and how each stage is accepted
- [docs/OUTPUT_FORMAT.md](docs/OUTPUT_FORMAT.md): the neutral toolpath and the G-code of the final stage
- [samples/](samples/): 12 sample parts as `.stp`, with their ground truth in `manifest.json`

```bash
pip install -r requirements.txt
```

```bash
python samples/build.py --check
```

![The sample parts](docs/samples.png)
