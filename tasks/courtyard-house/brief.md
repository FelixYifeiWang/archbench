# Design brief: a family house around a courtyard on a narrow lot

A young family has bought a narrow lot in a dense residential street (see `site.json`): 12.2 m of frontage, 25.7 m deep, neighbours built right up to both side boundaries, and nothing to look at from the street. They want a simple, clean, versatile family house in concrete, brick and render. Since there is no outside worth looking at, the house has to **make its own inside**: a green courtyard at its heart that brings light, air and privacy to the rooms around it.

Design the house: a 3D model, floor plans, a section and a structured description, as set out below.

## Site

- Flat lot at **z = 0**; the street runs along the south edge (y = 0).
- Building may go right up to the east and west boundaries (party walls) and to the street line, but must keep a **1.5 m** rear setback: rooms only within zone `buildable` (y ≤ 24.2).
- Height datum: **z = 0**.

## Programme

| Level | Space | Number | Minimum area each |
|---|---|---|---|
| Ground | Garage, one car each | 2 | 13 m² |
| Ground | Entrance | 1 | 4 m² |
| Ground | Living room | 1 | 20 m² |
| Ground | Dining | 1 | 12 m² |
| Ground | Kitchen | 1 | 8 m² |
| Ground | Study | 1 | 8 m² |
| Ground | Service / maid's room | 1 | 6 m² |
| Ground | Guest WC | 1 | 2.5 m² |
| Ground | Courtyard (open to the sky, planted) | 1 | 55 m² |
| Upper | Bedrooms (one of them the parents' room) | 4 | 10 m² |
| Upper | Bathrooms | 3 | 4 m² |

Add circulation, stairs and storage as the design needs. Common rooms and services go on the ground floor, private rooms upstairs.

## Hard requirements (all checked)

1. Exactly **2 levels**.
2. The courtyard is **open to the sky**: at most **30%** of it may be covered by anything above its floor (for example a bridge linking the front and back of the upper floor).
3. Every bedroom faces the courtyard or the front or rear facade: its room polygon comes within 0.6 m of the courtyard or of the building's front or rear edge.
4. Net floor area (all spaces except the courtyard) between **240 and 380 m²**.
5. Highest point no more than **8.5 m** above the datum; everything within the lot.
