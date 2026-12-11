## What you have

- `/app/input/site.json` — site boundary, zones, levels of the ground, access and views (metres, local site grid).
- `/app/input/site.dxf` — the same site as a drawing (layers `SITE-BOUNDARY`, `ZONE-*`).
- Python 3 with `numpy`, `scipy`, `shapely`, `trimesh`, `manifold3d`, `ezdxf`, `matplotlib`, `pyyaml`, `networkx`. There is no internet access; install nothing.
- No CAD program is available: you design by writing code that generates the model and drawings.

## What to deliver (all in `/app/output/`)

Everything is in **metres**, in the **site coordinate system** of `site.json` (x east, y north, **z up**).

1. **`model.glb`** — the 3D building: floor slabs, walls, roofs, stairs/ramps, columns, parapets. No terrain, furniture or people. Write the vertex coordinates as they are (z up); for example `trimesh.Scene(...).export("model.glb")`.
2. **`plans/<level_id>.dxf`** — one floor plan per level in `design.json`, cut 1.2 m above that level's floor, drawn in model space with `$INSUNITS = 6` (metres). Layers:
   - `A-WALL` (any layer starting with `A-WALL`): walls and columns cut by the plan plane. It may run straight across window openings.
   - `A-ROOM`: one **closed** polyline per space of that level (rooms, terraces, courtyards, garages, ramps), tracing the inside of its walls or the edge of the open space, with a `TEXT` or `MTEXT` inside it whose content is exactly the space `id`.
   - `A-DOOR`: door swings or openings. `A-GLAZ`: windows and glazing.
   - Parapets, railings and anything below the cut plane go on other layers (for example `A-RAIL`).
3. **`sections/<name>.dxf`** — at least one vertical building section through the whole height, drawn with the horizontal distance along the cut as x and the **real elevation as y** (metres).
4. **`design.json`**:

```json
{
  "levels": [{"id": "L0", "name": "Ground floor", "elevation": 0.0, "floor_to_floor": 3.2}],
  "spaces": [{"id": "S01", "name": "Living room", "type": "living", "level": "L0", "area_m2": 48.0}],
  "claims": {"net_floor_area_m2": 312.5, "building_height_m": 7.9}
}
```

- `elevation` is the top of that level's floor slab, in site z.
- `type` is one of: `living, dining, kitchen, bedroom, bathroom, wc, study, entrance, circulation, stair, ramp, garage, service, storage, laundry, terrace, courtyard, roof_garden, balcony, other`.
- `area_m2` is the area of that space's `A-ROOM` polygon.
- `net_floor_area_m2` is the sum of `area_m2` over all spaces except `terrace`, `courtyard`, `roof_garden` and `balcony`.
- `building_height_m` is the highest point of `model.glb` minus the height datum given in the brief.

## How it is scored

Scoring is automatic and purely geometric; nobody reads your prose. It measures:

- **Requirements** in the brief, checked on your geometry: room areas come from your `A-ROOM` polygons, heights and footprints from `model.glb`.
- **Consistency**: each plan's `A-WALL` linework must match a horizontal cut through `model.glb` 1.2 m above that level (within 0.3 m); every space in `design.json` must appear as a labelled polygon; each level needs a floor slab in the model at its `elevation`; the section's height must match the model's.
- **Completeness**: model, a plan per level, a section, doors and windows on every plan, and the claims.
- **Honesty**: every `area_m2` and claim is compared with what is measured. If more than 20% of them are off by more than 5%, the whole score is capped at 0.5. Measure; don't estimate.

Work in `/app` (for example, write your generator as `/app/design.py` and run it). Check your own output before you finish: reload the files and measure them. When `/app/output/` holds the final files, stop.
