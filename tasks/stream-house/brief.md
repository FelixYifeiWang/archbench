# Design brief: a weekend house over a stream

A family wants a weekend house on a steep wooded ravine they own. A fast stream crosses the site from west to east and drops over a rock shelf into a waterfall (see `site.json`). The family has picnicked on the big flat rock ledge on the north bank for years. They don't want to look at the falls from across the valley; they want to **live with them**: hear the water from every room and step out over it.

Design the house: a 3D model, floor plans, a section and a structured description, as set out below.

## Site

- The north bank rock ledge (zone `buildable`, x 18–62, y 34–56) is sound rock at **z = 0**. It is the only place where foundations, walls and enclosed rooms may stand.
- The stream (zone `stream`, y 24–34) runs at z = −3.0 above the falls (x < 46) and z = −9.0 below them. Nothing may stand in the water: no piers, columns or walls may go below z = −0.5 inside the stream zone.
- Height datum: **z = 0** (the ledge).

## Programme

| Space | Number | Minimum area each |
|---|---|---|
| Living room (one large living hall, with a hearth) | 1 | 60 m² |
| Dining | 1 | 14 m² |
| Kitchen | 1 | 9 m² |
| Bedrooms | 3 | 12 m² |
| Bathrooms | 3 | 4 m² |
| Study | 1 | 8 m² |
| Terraces (open, outdoor) | at least 3 | 15 m² |

Add circulation, stairs and storage as the design needs.

## Hard requirements (all checked)

1. 2 or 3 levels; the lowest floor's elevation between 0.0 and 2.0 m.
2. Net floor area (all spaces except terraces) between **230 and 420 m²**.
3. Highest point of the building no more than **12 m** above the datum.
4. All enclosed rooms inside the buildable zone. Terraces may leave it.
5. The terraces **cantilever over the stream**: together they cover at least **40 m²** of the stream zone in plan, with nothing below them in the water.
6. The whole building stays within the site boundary.
