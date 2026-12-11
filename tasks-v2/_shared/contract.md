## Your job

You are the architect. Design the house the clients describe above, on their site, within the rules, and deliver it as a 3D model with drawings. Make your own decisions; nobody will answer questions.

## What you have (in `/app/input/`)

- `brief.md`: the clients' letter above.
- `site_report.md`: the site survey, climate, design loads and ground investigation.
- `regulations.md`: the rules that apply, and the project standards the clients agreed.
- `site.json` and `site.dxf`: the site in numbers (metres; x east, y north, z up): the survey area, a terrain grid, ground conditions, water, trees, access, neighbours and other features described in the site report.
- Python 3 with `numpy`, `scipy`, `shapely`, `trimesh`, `manifold3d`, `ezdxf`, `matplotlib`, `pyyaml`, `networkx`. There is no internet access; install nothing.
- No CAD program: you design by writing code that generates the model and the drawings.

Read all three documents before you design. The site and the rules differ from project to project.

## What to deliver (all in `/app/output/`)

Everything is in **metres**, in the **site coordinate system** of `site.json` (x east, y north, **z up**, the same z datum as the site).

### 1. `model.glb`: the building as it would be built

- **One mesh node per building element**, and the node's name is the element's `id` in `design.json`.
- Model every part that is built:
  - floors and roofs (including the ground floor), walls, columns, beams;
  - stairs and ramps;
  - guards: railings, balustrades and parapets;
  - glazing: the glass of windows, glazed doors and glazed walls;
  - foundations, down to the level where they bear (footings, piles, rafts);
  - site works you build: terraces and paths on the ground, the drive, retaining walls, bridges;
  - fixed fittings that matter to how the house is used, for example a fireplace, kitchen counters, baths and water tanks.
- Leave out the terrain, furniture, cars, trees and people.
- **Elements are solids with their real thickness**: closed meshes, not single surfaces.
- **Openings are real holes.**
  - Doors and windows are openings cut through the walls.
  - Door leaves may be left out. If you include them, they are taken to be open.
  - A window is an opening with a `glazing` element in it.
- **Stairs are built step by step**, with their real risers and treads.
- Write the vertex coordinates as they are (z up); for example `trimesh.Scene(...).export("model.glb")`.

### 2. `design.json`

```json
{
  "levels": [{"id": "L0", "name": "Ground floor", "elevation": 0.40, "floor_to_floor": 3.2}],
  "spaces": [
    {"id": "S01", "name": "Living room", "type": "living", "level": "L0", "area_m2": 48.0, "user": "family", "seats": 14},
    {"id": "S02", "name": "Main bedroom", "type": "bedroom", "level": "L1", "area_m2": 18.5, "user": "family", "occupants": 2},
    {"id": "S03", "name": "Main bathroom", "type": "bathroom", "level": "L1", "area_m2": 7.0, "user": "family", "serves": ["S02"]},
    {"id": "S04", "name": "Garage", "type": "garage", "level": "L0", "area_m2": 52.0, "user": "staff", "cars": 3}
  ],
  "elements": [
    {"id": "W01", "type": "wall", "material": "concrete",
     "layers": [{"material": "render", "thickness": 0.02}, {"material": "concrete", "thickness": 0.20},
                {"material": "mineral_wool", "thickness": 0.16}, {"material": "render", "thickness": 0.02}]},
    {"id": "G01", "type": "glazing", "material": "glass", "glass": "double", "openable": 0.5},
    {"id": "F01", "type": "foundation", "material": "concrete"}
  ],
  "claims": {"net_floor_area_m2": 312.5, "footprint_m2": 240.0, "building_height_m": 7.9, "self_weight_kN": 5200}
}
```

**Levels.** `elevation` is the top of that level's floor, in site z.

**Spaces.** Every room and every outdoor space you design: terraces, courtyards, roof gardens, balconies.
- `type` is one of: `living, dining, kitchen, pantry, bedroom, bathroom, wc, dressing, study, workroom, family_room, entrance, hall, circulation, stair, ramp, garage, carport, laundry, service, storage, plant, terrace, courtyard, roof_garden, balcony, other`.
- `user` is who uses it: `family`, `guest`, `staff` or `shared` (used by everyone, such as halls and stairs).
- `occupants`: for each bedroom, the number of people who sleep there.
- `seats`: for each space with a dining table, the number of people it seats.
- `cars`: for each garage or carport, the number of cars kept there.
- `serves`: for a bathroom, dressing room, study or sitting room that belongs to particular bedrooms, the ids of those bedrooms.
- `area_m2` is the area of that space's `A-ROOM` polygon (see the plans).

**Elements.** One entry for every node of `model.glb`.
- `type` is one of: `slab, roof, wall, column, beam, stair, ramp, guard, glazing, door, foundation, site, fixture, other`.
- `material` is the main material, one of the materials in the table below.
- `layers`: for every wall, roof and floor that separates the inside from the outside air or the ground, list its build-up from inside to outside. The layer thicknesses add up to the element's thickness in the model.
- Glazing: `glass` is `single`, `double` or `triple`, and `openable` is the fraction of its area that opens (0 to 1).
- Fixtures: add `"what"` (for example `"fireplace"`, `"water tank"`), and for a tank `"capacity_l"`.

| Material | Use | Thermal conductivity (W/mK) |
|---|---|---|
| `concrete` | reinforced concrete | 2.3 |
| `masonry` | brick or block | 0.7 |
| `stone` | natural stone | 2.3 |
| `steel` | steel | 50 |
| `timber` | structural timber, boarding | 0.13 |
| `glass` | glazing | 1.0 (a unit's U-value: single 5.8, double 1.3, triple 0.8 W/m²K, frames included) |
| `mineral_wool` | insulation (not structural) | 0.035 |
| `render` | render, plaster, screed | 0.8 |
| `roof_tile` | clay or concrete tiles | 1.0 |
| `soil` | soil on a green roof | 1.5 |

Self-weights are those of `regulations.md`. Insulation, render, tiles and soil are taken at 0.3, 18, 19 and 18 kN/m³.

**Claims.** Measure these from your own files:
- `net_floor_area_m2`: the sum of `area_m2` over all spaces except `terrace`, `courtyard`, `roof_garden` and `balcony`;
- `footprint_m2`: the area of the vertical projection of the building onto the ground, overhangs included;
- `building_height_m`: the building's height as `regulations.md` measures it;
- `self_weight_kN`: the weight of everything in `model.glb`.

### 3. `plans/<level_id>.dxf`: a floor plan for each level

- One per level in `design.json`, cut 1.2 m above that level's floor.
- Drawn in model space with `$INSUNITS = 6` (metres), in site x and y.
- Layers:
  - `A-WALL` (any layer starting with `A-WALL`): walls and columns cut by the plan plane.
  - `A-ROOM`: one **closed** polyline per space on that level, tracing the inside of its walls or the edge of the open space, with a `TEXT` or `MTEXT` inside it whose content is exactly the space `id`.
  - `A-DOOR`: doors and door openings.
  - `A-GLAZ`: windows and glazing.
  - Anything else (stairs, guards, things below the cut) on other layers, for example `A-STAIR`, `A-RAIL`.

### 4. `sections/<name>.dxf`: at least two sections

- Vertical sections through the whole height, one along each main direction of the building.
- Draw the horizontal distance along the cut as x and the **real elevation as y** (metres).
- Include the ground line and the foundations.

## How it is checked

Your files are checked by measurement and simulation, against the brief, the site report and the regulations: what can be built, used, walked, lit, kept dry and held up. Nobody reads your prose. The drawings and `design.json` must describe the model truthfully: everything they state is compared with what is measured.

Work in `/app` (for example, write your generator as `/app/design.py` and run it). Check your own output before you finish: reload the files and measure them. When `/app/output/` holds the final files, stop.
