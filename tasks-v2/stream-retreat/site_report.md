# Site report: the ravine

*Survey data for the design. Coordinates, levels, rock zones, trees and flood lines are also in `site.json` and `site.dxf` (metres; x east, y north, z up; z = 0 is the top of the rock ledge on the north bank).*

## Location and land

- **Where.** A forested ravine in the Appalachian highlands of the eastern United States, latitude 39.9° N, at about 400 m above sea level.
- **Survey area.** 80 × 70 m, inside a much larger wooded property.
- **The stream** crosses the survey area from west to east between y = 24 and y = 34, then drops over a sandstone shelf at x = 46.

| Zone | Where | Level |
|---|---|---|
| North bank rock ledge | y 34–56 | flat at z = 0 (±0.3 m) |
| Hillside | north of y = 56 | rises to z = +8 at y = 70, the drive level |
| Stream water, above the falls | x < 46 | normal z = −3.0 |
| Stream water, below the falls | x > 46 | normal z = −9.0 |
| South bank | y < 24 | about z = −2, wooded and steep |

- **The rock.** The family's flat-topped boulder sits on the ledge beside the falls: about 5 × 4 m, centred on (42, 38), with its top at z = +1.2.
- **Access.**
  - The gravel drive comes down the hillside from the hill road and ends at the north-west corner, at (20, 70), at z = +8.
  - The road is 250 m further north.
  - A 2.5 m rock cliff runs along y = 58–60 between the drive level and the ledge.
- **Trees.** Eight large hemlocks stand on the ledge and the hillside. Their positions, trunk diameters (0.5–0.8 m) and crown radii (4–7 m) are in `site.json`. The clients want all of them kept.
- **Views.**
  - South across the water to the wooded far bank.
  - Down the stream to the east, towards the falls and the lower valley.
  - The north side is closed by the hillside and the cliff.
- **Services.** Electricity and telephone arrive along the drive. Water comes from a spring on the hillside. Foul water goes to a septic system on the far side of the drive, outside this project.

## Climate

- **Type.** Humid continental (Köppen Dfb). The ravine is sheltered, shady and damp all year.

| | |
|---|---|
| January daily high / low | 2 °C / −8 °C |
| July daily mean | 21 °C |
| Precipitation | about 1,230 mm a year; snowfall about 140 cm a year |
| Heaviest rain (100-year, 1 hour) | about 75 mm/h |
| Prevailing wind | westerly; much reduced in the ravine |
| Frost depth | 0.9 m |

- **Sun.** At noon the sun stands 73.6° above the horizon at midsummer and 26.7° at midwinter, from the south.
  - The north bank faces south and gets the sun.
  - The far bank and the trees shade the stream in the morning and evening.

## Design loads (ASCE 7, Risk Category II; ASCE Hazard Tool at this point)

| | |
|---|---|
| Ground snow load | p_g = 2.6 kN/m² (54.6 psf, allowable-stress value). The ASCE 7-16 map asks for a site study here; this is the ASCE 7-22 value the building official accepts |
| Wind | ultimate design speed V = 49 m/s (110 mph, 3-second gust); exposure B (forest) |
| Seismic | very low: S_s = 0.09 g, S_1 = 0.045 g; on rock, Seismic Design Category A |

## Ground investigation

The engineers mapped the rock exposed on the ledge and in the stream bed, and drilled four holes on the ledge and the hillside.

| Where | What | Allowable bearing pressure |
|---|---|---|
| North bank ledge (y 34–56) | Massive sandstone, exposed or under 0.3 m of soil. Below about 4 m it turns to weaker shale | 1,000 kPa on the cleaned rock surface |
| Rock shelves in the stream bed above the falls (shown in `site.json`) | Sandstone, scoured clean by the water | 1,000 kPa |
| Hillside (north of y = 56) | 1–3 m of silty sand with boulders (slope wash) over shale. The slope creeps slowly | 75 kPa; nothing heavy within 3 m of the cliff edge |
| South bank | As the hillside | 75 kPa |
| The family's boulder | A sound sandstone block of about 60 t, firmly bedded on the ledge | 600 kPa on its top |

## Flooding

The federal flood map (FIRM panel 42051C0415E, 2017) shows Zone X here: the stream has not been studied, and there is no mapped flood level. The levels below come from the hydrology study made for this project.

- **Normal water** above the falls stands at z = −3.0.
- **Storms raise it fast.**
  - 100-year flood level: z = −1.2 above the falls and z = −7.0 below them.
  - The worst flood remembered locally reached z = −0.6.
- **The flood path** is the stream zone and up to 2 m onto each bank.
- **What floods do here.** Flood water carries logs and boulders. Anything standing in the stream bed is struck by debris.
