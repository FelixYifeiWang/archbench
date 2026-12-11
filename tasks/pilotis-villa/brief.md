# Design brief: a country villa lifted above the meadow

A couple who drive out from the city every weekend want a country villa in the middle of a large, flat meadow (see `site.json`). They arrive by car and want the arrival to be part of the architecture: the car drives right up under the house, drops them at the door, and is parked out of sight. They want to live **above** the meadow, with a long, continuous view of the horizon, an outdoor room they can use in any weather, and a sun terrace on the roof. Walking up through the house should be a slow promenade, not a climb.

Design the villa: a 3D model, floor plans, a section and a structured description, as set out below.

## Site

- Flat meadow at **z = 0**. All rooms must sit inside the `buildable` square (x 25–75, y 25–75).
- The drive enters from the south at (50, 0).
- Height datum: **z = 0**.

## Programme

| Level | Space | Number | Minimum area each |
|---|---|---|---|
| Ground (lowest level) | Garage for 3 cars | 1 | 40 m² |
| Ground | Entrance hall | 1 | 12 m² |
| Ground | Service rooms (driver, housekeeper, laundry) | 2 | 6 m² |
| Main (second level) | Living room | 1 | 50 m² |
| Main | Kitchen | 1 | 10 m² |
| Main | Open-air terrace ("outdoor room") | 1 | 60 m² |
| Any | Bedrooms | 3 | 12 m² |
| Any | Bathrooms | 2 | 4 m² |
| Roof (third level) | Roof garden / solarium | 1 | 40 m² |

Add circulation, stairs and storage as the design needs.

## Hard requirements (all checked)

1. Exactly **3 levels**: ground, main and roof.
2. The main floor's elevation is between **3.0 and 4.2 m**: it is lifted on columns.
3. The ground floor is mostly open: its enclosed rooms cover **no more than 55%** of the main floor's area. The rest of the ground level is open space under the house, among the columns.
4. The main floor is a compact near-square, each side **17–24 m**, the short side at least 80% of the long one.
5. The main-floor terrace lies **inside** the main floor's outline, like a room without a roof, not as a balcony sticking out.
6. A **ramp** (slope 3–12°) links the floors: at least **25 m²** of sloping walking surface in the model.
7. Net floor area (all spaces except terraces and roof garden) between **300 and 520 m²**.
8. Highest point no more than **11 m** above the datum; everything within the site boundary.
