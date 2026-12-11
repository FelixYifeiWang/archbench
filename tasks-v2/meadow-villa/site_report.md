# Site report: the meadow

*Survey data for the design. The coordinates, levels, trees and boundary are also in `site.json` and `site.dxf` (metres; x east, y north, z up; z = 0 is the ground at the survey peg on the crest).*

## Location and land

- **Where.** Northern France, latitude 48.9° N, at an altitude of about 70 m.
- **The parcel.** 7 ha of meadow on the crest of a low hill, ringed by woods.
  - Only the area of `site.json` concerns the house, about 160 × 160 m on the crest.
  - The rest stays meadow and woodland.
- **Ground form.**
  - The crest is a gentle dome, almost flat: the ground in the house area varies by less than 1.0 m.
  - To the south it rises 1–3 m over 300 m.
  - Beyond the north edge of the house area the land falls steeply to the river: about 1 m in the first 100 m, then 20 m in each 100 m after that.
  - Levels are given as a grid in `site.json`.
- **Views.**
  - North, from bearing 330° to 30°: a long open view over the river valley, a 10 km panorama.
  - South: the woods at about 150 m.
  - East and west: meadow, then woods. Nothing to see but trees.
- **Trees.** An orchard of 24 fruit trees stands south-east of the crest; each tree's position and crown radius are in `site.json`. The clients want them kept.
- **Access.**
  - A lane reaches the parcel at the gate on the south edge, at (80, 0).
  - The gardener's cottage stands by the gate. It is not part of this project.
  - Any drive from the gate to the house is part of the design.
- **Services at the gate.** Water, electricity, gas, telephone and the public sewer, all in the lane.

## Climate

- **Type.** Temperate oceanic (Köppen Cfb), cool summers. Data from the nearest weather station, 1991–2020.

| | |
|---|---|
| Mean temperature, year / January / July | 11.6 / 4.3 / 19.5 °C |
| Extremes recorded | −15.8 °C and 40.6 °C |
| Rain | 686 mm a year, on about 117 days |
| Snow | about 14 days a year |
| Sunshine | 1,714 hours a year |
| Heating degree-days (base 18 °C) | about 2,500 |
| Prevailing wind | west to south-west, about 70% of the time |
| Frost depth | 0.60 m |

- **Sun.** At noon the sun stands 64.6° above the horizon at midsummer and 17.7° at midwinter. It always shines from the south.

## Design loads (Eurocode 1 with the national annex)

| | |
|---|---|
| Snow | ground snow load s_k = 0.45 kN/m² (zone A1, below 200 m) |
| Wind | basic wind velocity v_b,0 = 24 m/s (region 2); terrain category II on the crest |
| Seismic | zone 1, very low (a_gR = 0.4 m/s²): no seismic design is required for a house |

## Ground investigation

- **Boreholes.** Three boreholes were drilled on the crest, at (70, 80), (90, 95) and (75, 110). They agree closely.

| Depth below ground | Layer | Allowable bearing pressure |
|---|---|---|
| 0–0.4 m | Topsoil | none: must be removed under any foundation |
| 0.4–2.8 m | Sand and gravel, medium dense (old river terrace) | 200 kPa for footings at least 0.8 m below ground |
| below 2.8 m | Limestone, sound | 600 kPa |

- **Clayey pockets.**
  - Pockets of clayey sand in the gravel swell when wet and shrink when dry. The national map rates the shrink–swell exposure here as medium.
  - Footings must be at least 0.8 m below ground. That is also below the frost depth.
- **Groundwater.** None was met down to 8 m.
- **Rainwater.** The gravel drains well, and roof water can soak away on the plot.
