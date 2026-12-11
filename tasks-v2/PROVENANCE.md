# Where the brief numbers come from (internal, not given to models)

Research notes: `notes/research/{villa-savoye,fallingwater,villa-patio}.md`.
- **Doc**: documented in the sources.
- **Adapted**: a documented fact moved to today (money, staff roles) or simplified.
- **Est.**: an engineering estimate, or a value made up so the task is complete.
- **Bold**: needs checking before the final version.

## meadow-villa (Villa Savoye)

| Item | Status |
|---|---|
| Weekend house 30 km from the city; arrive by car and driver; staff of two maids, driver and gardener; Madame's bedroom upstairs; extend later; doubts about flat roofs; light, sun, air, hygiene; kitchen as a lived-in room; guest room "with everything a guest needs"; parquet and built-in storage | Doc |
| North valley view against south sun; untouched meadow and orchard; W–SW wind | Doc |
| Son aged 22, his fiancée | Doc (Roger, engagement in 1939); age Adapted |
| Dinners for 14, parties for 40 | Est. |
| €2.4 M budget | Adapted (1928: 487,000 F approved) |
| Room sizes | Not in the brief: the clients give uses and capacities only (people, cars, a table for 14). The built house had a living room of about 84 m² and a hall of 60 m² |
| Climate, wind region, snow zone, seismic zone | Doc (Météo-France, Eurocode annexes, Géorisques) |
| Topography | Doc (IGN grid), simplified |
| Boreholes, layer depths, 200 / 600 kPa | Est. (geology Doc: old river terrace over Lutetian limestone) |
| 24 orchard trees, gate at (80, 0), treatment plant 30 m | Est. |

## stream-retreat (Fallingwater)

| Item | Status |
|---|---|
| Department store owner; riding, fishing, dachshunds; separate bedrooms; dressing room; son with a study; guest room; staff and driver; carport; plunge pool; far from the road; love of the falls and the boulder; hemlocks; damp; floods | Doc |
| Bedheads away from the morning sun | Doc (Southwick) |
| Seven sleeping, 16 at the table | Adapted (table for about 18; staff wing simplified to 2 rooms) |
| $3.5 M budget | Adapted (1936: about $155 k) |
| Climate, frost depth, snow 1.5 kN/m² | Est. from regional data (snow mid-range of 1.2–1.7) |
| Wind 50 m/s, SDC A | Est. (ASCE 7-16 regional) |
| Sandstone over shale; boulder on the ledge | Doc |
| 1,000 / 75 / 600 kPa | Est. |
| **Flood levels (−1.2, −0.6), flood path** | Est. The 1956 flood entered the living room; exact heights not found |
| Cliff at y = 58–60, 8 hemlocks, boulder position and size | Est., fitted to the v1 site |

## city-lot-house (Villa Patio)

| Item | Status |
|---|---|
| Simple, clean, versatile family house; concrete, brick and render; USD 245 k; privacy; poor views; neighbours built to both sides | Doc |
| Household: parents, two children, a fourth bedroom, live-in staff | Inferred from the furnished plans |
| Grandmother, wife's work corner, driver by day | Est. (render caption shows a "studio") |
| Lot 12.2 × 25.0 m | Doc width; depth Adapted (300 m² stated) |
| Street right-of-way 6 m | Est. |
| Climate, rainfall intensity, seismic PGA, fault, lake clay, subsidence | Doc |
| S_DS 0.90 g, S_D1 0.55 g, site class SD | Est., consistent with PGA 0.5–0.6 g |
| CPT layer depths and 100 / 50 / 2,500 kPa | Est. |
| Street flood to +0.20 | Est. (street flooding Doc) |
| **Infiltration well 1 m³ per 25 m² of roof** | Est. Check SNI 03-2453 / Bandung rule |
| Neighbours' heights and window positions | Est. |

## regulations.md: sources by location (research of 2026-12-11)

Status: **P** = read in the primary text or an official tool; **S** = secondary source; **E** = estimate or not verified.

### meadow-villa: Poissy, Yvelines (82 rue de Villiers)
- PLUi GPS&O, GPU version 200059889_PLUi_20260903: the parcel is zone **UX** (P). UX bans new private houses, so "the commune supports a modification for this one house" is **Adapted** (fiction). UX dimensional rules (P): Ht ≤ 15 m, setbacks free, CES 70%, pleine terre ≥ 15%, sewer connection (art. 6.2). Parking 1.5 per dwelling outside station perimeters (P), site position E.
- Heritage: AC1 500 m abords (P; the site is in the abords of the Maison de fer), ABF approval (L.621-30/32, E). Site classé 145 m north (P).
- Géorisques (P): seismic zone 1, clay exposure moyenne, outside PPRI and quarry zones, radon 1.
- Clay measures (0.80 m footings, etc.): arrêté of 22 July 2020, **E** (not re-read).
- Eurocode NA: snow A1 0.45 + 0.2 on flat roofs (S); wind region 2, 24 m/s (S); frost H0 0.60 m (S, map read). Imposed loads unchanged from the earlier draft (E for 0.4 kN/m² on roofs not walked on).
- CCH: R.134-59 guards (P), R.156-1 14 m²/33 m³ per occupant (P), no ceiling-height rule (P), R.142-2 smoke alarm (P), L.161-1 / R.162-5 accessibility exemption (P). RE2020 art. 23 glazing 1/6 with the heritage exemption (P).
- Part B (ceilings, stairs, ramps, doors, bedrooms, daylight, sun, envelope, roofs, garage REI 30, cars): **E**, project standards.

### stream-retreat: Stewart Township, Fayette County, PA (1491 Mill Run Road)
- UCC: 2021 IRC since 1 Jan 2026, 34 Pa. Code §403.21 (P). PA stair amendment 8¼ in / 9 in (P). R313 sprinklers excluded (P).
- Zoning: Stewart Township zones itself (P), but its text is not online. Height 35 ft, coverage 20%, setbacks 30/25/30 ft are the **Fayette County A-1** values used as a stand-in (**E**).
- Flood: FIRM 42051C0415E, Zone X, no BFE, no floodway (P). Chapter 105 presumed 50 ft floodway (P). Chapter 93 EV (P). Chapter 102 E&S plan always; NPDES and 150 ft buffer at ≥ 1 acre (P).
- Hazard Tool (P): ASCE 7-22 p_g 54.6 psf ASD (78 psf strength); wind 110 mph; S_s 0.09, S_1 0.045; SDC A on rock. IECC 5A (P). Frost 36 in (**E**, regional practice).
- Part B: freeboard 1½ ft from the PA model ordinance (P as model, E as adopted); piers ≤ 10 m², 2 m strip, disturbance counting rule, cantilevers, damp, trees, cars: **E**.
- The 100-year flood levels in the site report remain **Est.** (project hydrology, not FEMA).

### city-lot-house: Bandung, West Java (R-3 zone, street unknown)
- RDTR Perwal 29/2024, R-3: KDB 60%, KLB 1.80, KDH 15%, GSB ½ right-of-way, no side or rear clearance (P). Storeys ≤ 3 from RTRW art. 102 (P, inferred). KBU limit at the 750 m contour (P); the lot's position below it is **Adapted**.
- Perda 6/2023 Bangunan Gedung is in force but **unread**. The boundary-wall (no openings, ≤ 7 m), rear 1.5 m, 2 × 3 m light space per 15 m, and street-fence rules come from **Perda 5/2010 (revoked)**: P for that text, **E** that 6/2023 keeps them.
- Ground floor ≥ 0.25 m above the street crown, ≤ 1.20 m above the yard: Perda 14/2018 art. 54 (P; check in 6/2023). Rainwater duty: Perda 14/2018 art. 62, 75 (P). Well sizing 4.6 m³ per 100 m²: SNI 03-2453-2002 worked example (S).
- SNI 1726: S_s 1.12, S_1 0.49 (S, nearby site); site class SD and S_DS 0.78 / S_D1 0.59 are **E** (computed). SNI 1727 loads (S). SNI 8460 factor of safety 3 (S).
- Kepmen 403 is a guideline, not binding (P), so its 9 m², 2.80 m, 10% / 5% figures moved to Part B. Stairs, guards, flood levels +0.35 / +0.25, cross-ventilation, rain, privacy, cars, tank, the 70% stiffness rule: **E**.
