# grader v2: measurement and simulation of a submitted house

The grader reads a model's `/app/output` (see `tasks-v2/_shared/contract.md`) and the task's
`site.json`, `spec.yaml`. It writes a report and a reward, deterministically and offline. The
only exception is the style judge, an LLM step run separately on the host.

## Layout

| File | Owner | What |
|---|---|---|
| `model.py` | core | Submission loader (`load_submission`), `Element`, `Space`, `Plan`, `Section`, `Check`, `RayScene` (embree ray casting, face -> element), sampling and sun helpers |
| `site.py` | site | `Site.load(path)`: terrain `ground_z`, ground zones and bearing, flood levels, trees, access, neighbours, street, `terrain_mesh()` |
| `walk.py` | walk | Navigation mesh from the geometry: rooms reachable on foot from the site access, clear widths, stairs measured step by step, headroom, ramps, guards at drops, routes (staff not through family rooms) |
| `light.py` | light | Rays: roof cover, clear ceiling height, enclosure, glazing and openable ratios, daylight (CIE overcast), sun hours, views, privacy, rain shelter, morning sun, escape windows, cross-ventilation |
| `structure.py` | structure | Weight, loads, support and load path, spans and deflection, cantilevers, foundations against the soil, footing depth, flood levels, lateral system |
| `rules.py` | structure | Planning and site rules: height as each regulation measures it, footprint and coverage, floor area ratio, green area, setbacks, boundary walls, light wells, floodway piers, earth disturbance, trees, U-values, roof falls |
| `program.py` | program | The brief: required spaces, capacities (tables, beds, cars fit), sleeping count, space per person, relations (together / close / never through), drawings consistency and honesty |
| `vehicle.py` | program | Cars: drive from the site access to the garage and back with the design car's turning circle, with or without reversing |
| `run.py` | core | Runs every module, scores, writes report.json and reward.json |

Each module exposes `run(sub, site, spec) -> list[Check]`. A module never raises: each check is
wrapped, and a failure becomes a 0 score with the error in `detail`. `spec` is the task's merged
`spec.yaml`; a module reads only its own section (`spec["walk"]`, `spec["light"]` and so on).
Each owner writes its section for each task as `tasks-v2/<task>/spec/<module>.yaml`, taking every
number from that task's `regulations.md`, `brief.md` and `site_report.md`, with a comment naming
the clause.

## Rules for checks

- Measure the geometry. Never trust `design.json` for anything that can be measured; use it only
  for labels (space types, users, element types, materials, declared capacities).
- Scores are continuous in [0, 1]: partial credit by fraction of rooms or steps that pass, or by
  how far a value is from its limit (`model.ramp_score`).
- Every check states its source (`brief`, `site`, `regulations A`, `regulations B`) and a short
  `detail` saying what was measured. The report is read by people.
- Budget on the verifier: 1 CPU, 4 GB, the whole grade in under 15 minutes. Keep each module
  under about 4 minutes on a 400 m² house.
- Input is messy: meshes that are not closed, elements missing or untyped, Y-up files, rooms not
  drawn. Degrade gracefully.

## Testing

The grader runs in the task image `archbench-env:0.2` (Python 3.12, numpy, scipy, shapely,
trimesh with embree, rtree, manifold3d, ezdxf, scikit-image, pyamg, networkx, pytest). The
laptop lacks embree, so run tests on the host:

    infra/gtest.sh python3 -m pytest -q archbench/grader2/tests/test_walk.py

`gtest.sh` pushes the workspace to the host and runs the command in the image with the source
at `/src`.
