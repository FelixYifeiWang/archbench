# archbench

AI models design a house. Each model gets a client's brief, a site survey and the local rules, works in a
sandbox for up to two hours, and delivers the house as a 3D model (`model.glb` with `design.json`) with plans
and sections. A deterministic grader then reviews the design the way a building permit review would: it
measures the geometry and simulates people, cars, light and loads on it.

**Results:** https://felixyifeiwang.github.io/archbench/ (provisional)

## How a design is scored (grader v3.1)

Two results per design, in the manner of Agents' Last Exam:

- **Pass**: the permit is granted (approved, or approved with conditions): no blocking check fails. A check
  blocks only if the model was told the rule, the grader measures it exactly, and failing it is serious; other
  failures are conditions. Models are ranked by their pass rate.
- **Score, 0 to 100**: a weighted checklist. Life-safety 40, code 20, the client's brief 30, drawings 10.
  Life-safety and code checks count as passed or failed; brief and drawing checks keep partial credit.
  Checks the grader could not settle (inconclusive) are left out.
  - Category gates (grader 5.2): a failed blocking check sets its whole category, life-safety or code, to 0;
    the brief and drawings keep partial credit. A blocking check the grader cannot decide is marked needs review.
  - Completeness (grader 5.3): life-safety and code are multiplied by the share of the brief's required rooms
    that are built, so a design cannot keep that credit by building less.
  - A design whose own claims (areas, footprint, height, weight, build-ups) disagree with what is measured,
    under every reading the delivery contract allows, is capped at 50. Claims it cannot measure are left out.
  - A design missing its model or plans scores 0.
- **Style**: two LLM judges from two providers rate renders and plans against the brief. Their rating is
  shown and not scored; it is the only judged step.

Each check names its clause and measured value, so a report reads like a plan-review letter. Grader
modules (`archbench/grader2/`, see its README):

| Module | Measures |
|---|---|
| `walk.py` | rooms reachable on foot, door and hall widths, stairs step by step, headroom, ramps, guards at drops, routes |
| `light.py` | roof cover, ceiling height, daylight, sun hours, ventilation, escape windows, privacy |
| `structure.py`, `plate.py` | loads and combinations per local code, plate finite elements for floors and roofs, shear and punching, walls and columns, foundations against the soil, lateral system |
| `rules.py` | height, coverage, floor area ratio, setbacks, boundary walls, trees, U-values, flood rules |
| `program.py` | the brief: required spaces, furniture and cars fit, sleeping places, relations, drawings match the model |
| `vehicle.py` | the design car driven from the site access into every parking bay and out again, with its turning circle |

## Tasks

### Permit review (grader v5.0, rule review 2026-12-12)

Every life-safety and code check was judged on three questions: was the model told the rule and its number
(in the brief, site survey or local rules it was given), does the grader measure it exactly, and is failing it
serious? Each project's `tasks-v2/<project>/spec/safety.yaml` records the three findings and a decision for every
check: **block** (a failure rejects the design), **block-gross** (strength checks; rejects only when the worst
element carries at least twice its limit), **score** (a failure is a condition and lowers the score) or **drop**
(a note). A check the grader cannot decide is NOT_VERIFIED: it never blocks and is left out of the score, unless it is a
blocking check left undecided because the design omits what the delivery contract requires (room polygons, the
spaces built in the model, a type and material per element): that fails as incomplete and blocks. A
design passes unless a blocking check fails; there is no cap on conditions. Implemented in
`archbench/grader2/safety.py`; the tables are copied into the [rule specification](web2/evaluation-rules.json) and
the results page by `web2/rules_table.py`.

The six Drawing metrics (rule revision 2026-12-11, first in grader v4.0) are unchanged: spatial information
completeness (20%), cut/projection semantics (20%), geometric fidelity (20%), architectural symbol correctness
(15%), cross-view consistency (15%) and annotation/legibility (10%), within Drawing's 10% of the total, measured
at a declared 1:100. Results under earlier graders stay online:
[v4.0](https://felixyifeiwang.github.io/archbench/v4.0/), [v3.1](https://felixyifeiwang.github.io/archbench/v3.1/).

`tasks-v2/` holds three briefs, each on a real site with its local rules:

| Task | Site | Rules |
|---|---|---|
| `city-lot-house` | Bandung, Indonesia | SNI structural standards, Bandung Perda and RDTR |
| `meadow-villa` | Poissy, France | PLUi GPS&O, Eurocodes (French annexes), RE2020 |
| `stream-retreat` | Stewart Township, Pennsylvania, USA | Pennsylvania UCC (IRC 2021, IECC 2021), township zoning, state stream rules |

Each task has `brief.md`, `site_report.md`, `regulations.md` (what the model reads), `site.json` (the
survey), and `spec/*.yaml` (every number the grader uses, with the clause it comes from). The briefs are
adapted from documented houses; `tasks-v2/PROVENANCE.md` and `notes/research/` give the sources and mark
what is documented, adapted or estimated. The delivery contract is `tasks-v2/_shared/contract.md`.

## Layout

| Path | What |
|---|---|
| `archbench/grader2/` | the grader (and its tests) |
| `archbench/style/` | renders for the style judges, and the judges |
| `archbench/stress2.py`, `calibrate2.py` | negative controls: a design broken in known ways must lose points |
| `archbench/collect2.py` | gathers graded runs into `results.json` for the page |
| `harness/archbench_agent/` | the agent harness (native tool use, OpenAI and Anthropic adapters) for Harbor |
| `tasks-v2/build.py` | builds the Harbor task directories |
| `infra/` | scripts for the benchmark host: runs, regrading, style judging, calibration |
| `web2/` | the results page (`index.html`) and its build scripts |
| `tasks/`, `archbench/grader/` | version 1, superseded |

## Running

The grader needs embree ray casting. It and its tests run in the image `archbench-env:0.2`:

```bash
docker build -t archbench-env:0.1 -f tasks/_shared/base.Dockerfile .
docker build -t archbench-env:0.2 -f infra/env-0.2.Dockerfile .
docker run --rm -v "$PWD":/w -w /w archbench-env:0.2 python3 -m pytest -q archbench/grader2/tests
```

Grade one submission (a directory laid out as the contract asks):

```bash
docker run --rm -v "$PWD":/w -w /w archbench-env:0.2 python3 archbench/grader2/run.py \
  --spec tasks-v2/meadow-villa/spec --site tasks-v2/meadow-villa/site.json --output <submission dir> \
  --report report.json --reward reward.json
```

Models run through Harbor with the harness in `harness/`
(`infra/run_v2.sh`). API keys come from an env file on the host and are never committed. The host scripts
read `infra/ssh_config` and `infra/host.env`; copy the `.example` files and fill them in.

The page: `collect2.py`, then `web2/posters.py` (stills of each 3D model taken by the page's own viewer),
`web2/pack.py`, and `web2/build_gh.py` for the static site.

## Status

Provisional. The results cover OpenAI models for now, mostly one run per task and model, so the spread
between runs is not yet known for most of them. The grader is checked by hand after each regrade: frequent
failures are traced to the geometry before they are trusted.

## License

MIT, see `LICENSE`.
