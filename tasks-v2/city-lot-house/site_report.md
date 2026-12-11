# Site report: the city lot

*Survey data for the design. The lot, levels and neighbours are also in `site.json` and `site.dxf` (metres; x east, y north, z up; z = 0 is the crown of the street in front of the lot).*

## Location and lot

- **Where.** Bandung, West Java, Indonesia, latitude 6.9° S, at about 720 m above sea level. The city plan puts the lot in zone R-3 (medium-density housing), below the North Bandung Area.
- **The lot.** A rectangle 12.2 m wide (x 0–12.2) and 25.0 m deep (y 0–25.0), 305 m².
  - The street runs along the south edge (y = 0).
  - The ground is flat at z = +0.15, slightly above the street.
- **The street.**
  - A residential street with a 6 m right-of-way: carriageway and gutters, no pavement.
  - Light traffic, with school runs in the morning and afternoon.
- **The neighbours.**
  - **East and west:** two-storey houses built right up to the shared boundaries, with blank walls 7 m high. They have upstairs windows facing their own gardens, 3–6 m back from our rear boundary line.
  - **Behind (north):** the back garden of a two-storey house, whose upstairs bedroom windows look south towards our lot from 8 m beyond our rear boundary.
  - Heights and window positions are in `site.json`.
- **Views.** None worth having: walls on both sides and a neighbour behind. The house must make its own outlook.
- **Services in the street.** Water, electricity, telephone and fibre. There is a city drain in the street. There is no foul sewer, so a septic tank and an infiltration well go inside the lot. The rules require them to be 10 m from any well. No well is planned.

## Climate

- **Type.** Tropical monsoon (Köppen Am), mild because of the altitude.

| | |
|---|---|
| Daily high / low | 28.9 °C / 19.9 °C, nearly the same all year |
| Humidity | 75–85% |
| Rain | about 2,300 mm a year, on about 150 days. Wet season October–May; wettest month March (about 340 mm), driest August (about 60 mm) |
| Storm rainfall intensity (design, 5-year) | 150 mm/h |
| Wind | light, 1–3 m/s. West to north-west in the wet season, east to south-east in the dry season |
| Snow | none |

- **Sun.**
  - The sun passes nearly overhead twice a year, around early March and mid-October.
  - From March to October it is in the north (noon altitude down to 60° in June). From October to March it is in the south (noon altitude up to 73° in December).
  - Days last 11.7–12.4 hours.
  - The roof and any open court take most of the sun. Low morning and evening sun reaches the south (street) and north (rear) faces.

## Earthquake and loads

- **Hazard.** High.
  - Indonesia's 2017 hazard map, the basis of SNI 1726:2019, gives a bedrock peak ground acceleration of 0.5–0.6 g for this basin.
  - An active strike-slip fault runs less than 10 km to the north and can produce about M 6.8.
- **Design values.** From the national spectral map (SNI 1726:2019) for this part of the city: S_s = 1.12 g and S_1 = 0.49 g. The cone tests put the lot in site class SD (stiff soil), which gives S_DS = 0.78 g and S_D1 = 0.59 g. The house falls in Seismic Design Category D.
- **Other loads.** Wind loads are low (basic speed 25 m/s, SNI 1727:2020). There is no snow load.

## Ground investigation

- **Testing.** Two cone penetration tests and one hand-auger hole, at the front and the back of the lot.

| Depth below lot level | Layer | Allowable bearing pressure |
|---|---|---|
| 0–0.5 m | Fill and topsoil | none |
| 0.5–3.5 m | Stiff silty clay (old lake deposits, volcanic ash) | 100 kPa for footings at least 1.0 m deep |
| 3.5–9 m | Soft to firm clay, compressible | 50 kPa; settles under load |
| below 9 m | Dense tuffaceous sand | end-bearing for piles: 2,500 kPa |

- **Groundwater.** 2.5 m below the lot in the wet season and 4 m in the dry season.
- **Subsidence.** The basin subsides slowly from groundwater pumping. Here, at the north edge of the basin, it is about 1 cm a year.

## Flooding and drainage

- **Street flooding.** In the heaviest storms the street floods to about z = +0.20 for up to an hour.
- **Water from the neighbours.** The neighbours' roofs drain to their own lots.
- **Water on our lot.** Rain falling on our lot must be kept on the lot before any overflow goes to the street drain. With the city's design rainfall, SNI 03-2453-2002 asks for about 4.6 m³ of infiltration-well volume for every 100 m² of roof and paving. The stiff clay soaks water in slowly; the water table is deep enough (more than 1.5 m) for wells.
