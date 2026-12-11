# Brief contents and checkable criteria (research agent, 2026-12-11)

Markers:
- (est.) is an engineering estimate.
- (verify) is a secondary or unchecked source.

Class key:
- **1**: geometry alone
- **2**: needs a number from the brief or site file
- **3V**: voxel walkability
- **3F**: finite-element analysis (FEM)
- **3R**: ray-cast
- **3S**: sun path
- **4**: LLM judge or skip
- **L**: needs room-use labels

## Key findings
- ISO 9699:1994, Annex B: context data "should not be expressed in terms of design requirements". It and ISO 6241 were replaced by ISO 19208:2016, which is itself now withdrawn. Cite them as checklists, not as current standards.
- Many house checks have no code limit. For example, the IRC sets no travel distance. Accessibility is mandatory only for French houses built for sale or rent, and in Indonesia only for public buildings. For these the brief must state the client's own number.
- About a third of the checks need things the schema does not have:
  - spaces with a use;
  - guards and handrails;
  - fixtures and drains;
  - a lot line and a datum.

## A. Brief categories
Sources: ISO 9699 Annexes A–C, ISO 6241/19208, RIBA 2020 Stages 0–1, Peña's Function, Form, Economy and Time.

| Category | Data to supply |
|---|---|
| Identity and purpose | Address; type; why now; ranked objectives; who decides |
| Users and occupancy | Ages, mobility, health; guests (number, frequency, length of stay); staff; pets; target bedspaces; ageing in place |
| Activities | Routines; peak entertaining (seated or standing); work from home; hobbies; weekend or seasonal use; time of day each space is used |
| Space schedule | Count, net area range, capacity, furniture and equipment, daylight, privacy and ceiling-height wishes per space |
| Relationships | Adjacency matrix (must, should, must not); family, guest and staff flows; service route; car-to-door route |
| Site and survey | Coordinates; area; topography with datum and north; trees with heights; existing structures; easements; access; utilities |
| Geotechnical | SPT or CPT logs; soil class; allowable bearing (or ultimate with factor of safety); groundwater; depth to rock; shrink-swell; contamination; frost depth |
| Flood and hydrology | Flood zone; flood level on the site datum; stream setbacks; overland flow; design rainfall intensity and return period |
| Climate and hazards | Design temperatures; humidity; wind rose; rainfall; latitude; snow; wind speed and exposure; seismic parameters and site class; termites; landslide; wildfire |
| Context | Neighbours and their windows; street; noise; views to keep or hide; heritage |
| Regulations | Code editions; zoning (setbacks, coverage, height and its datum, FAR/KLB, green ratio, parking); servitudes; whether accessibility applies |
| Performance above code | Heavy loads (books, piano, water tank); acoustic separation between named rooms; indoor temperature range; security |
| Economy and time | Budget; contingency; unit-rate basis; running and maintenance budget; dates; design life |
| Sustainability | Energy, carbon and water targets with metrics |
| Quality and style | Atmosphere sought; references liked and disliked, and why (input to the LLM judge) |
| Future change | Family changes; extensions; resale |
| Equipment and vehicles | Car count, size and turning circle; collections; storage volumes |

**Phrasing rule:** never "lift on columns", "cantilever over the falls" or "courtyard plan". Write the need and the data instead.

## A3. Codes per site
- **Savoye (Poissy).**
  - Codes: Eurocodes with the French national annex; CCH; RE2020 (zone H1a); the Poissy PLU; Code civil.
  - Snow: A1, s_k = 0.45 kN/m², +0.2 kN/m² on roofs flatter than 3%.
  - Wind: region 2, v_b,0 = 24 m/s (verify).
  - Seismic: zone 1, no rules for houses (verify).
  - Geotechnical: G1/G2 study; clay shrink-swell check (Loi ELAN).
  - Flood: Seine-Oise PPRI; the plateau is probably clear.
- **Fallingwater (Fayette County, PA).**
  - Codes: PA UCC (IRC/IECC 2021); ASCE 7; IECC climate zone 5A (verify).
  - Loads: from the ASCE Hazard Tool; SDC A–B (est.).
  - Ground: sandstone; presumptive bearing 4,000 psf (192 kPa).
  - Flood: FEMA FIRM plus a stream study (the key risk).
- **Villa Patio (Bandung).**
  - Codes: PP 16/2021; SNI 1726/1727/2847/8460; Bandung RDTR and KRK.
  - Seismic: SDC D likely (est.).
  - Geotechnical: factor of safety ≥ 3 (SNI 8460).

## B. Checks

### B1. Occupancy and loads
- **Occupancy** (2, L).
  - US: no dwelling minimum; IBC 200 ft² gross per person.
  - France: former R111-2, 14 m² and 33 m³ per person for the first 4 (verify against R156-1); UK NDSS 4b6p 2-storey ≥ 106 m².
  - Indonesia: 9 m² per person, 7.2 m² minimum (Kepmen 403/2002).
- **Live loads** (2, L, 3F).
  - IRC: bedrooms 30 psf (1.44 kPa); other rooms 40 psf (1.92); stairs 40 psf + 300 lb; attics 10/20; roof 20 (0.96); decks 40, or 1.5 × the served area (IBC).
  - EN 1991 French national annex: category A floors 1.5 kN/m²; stairs 2.5; balconies 3.5; partitions +0.5–1.2; roof category H 0.4.
  - SNI 1727:2020: ASCE 7-16 values.
- **Dead load** (1+2): Σ volume × density. RC 25 kN/m³, steel 78.5, glass 25.
- **Snow** (2).
  - ASCE 7-22: p_f = 0.7·Ce·Ct·p_g.
  - Eurocode: s = μ1·Ce·Ct·s_k, with μ1 = 0.8 for slopes of 0–30°.
- **Wind and seismic** (2+3F): static lateral load V = Cs·W. ASCE 7-22 Ch. 12 and 26–30; EN 1991-1-4; SNI 1726:2019 and 1727.

### B2. Structure
- **Load path** (1): contact graph; every slab and beam reaches a column or wall, then a foundation.
- **Deflection** (3F+2).
  - IBC T.1604.3: floors L/360 live and L/240 total; roofs L/360 under plaster, L/180 with no ceiling; cantilevers use L = 2 × length.
  - EC2 §7.4.1: span/250, or span/500 after partitions.
  - EC5: l/250–l/350.
  - ACI T.24.2.2: L/180–L/480.
- **Span/depth** (1).
  - ACI 318-19 slabs: l/20, l/24, l/28; cantilever l/10.
  - ACI beams: l/16, l/18.5, l/21; cantilever l/8.
  - EC2 T.7.4N l/d: simply supported 14–20; end span 18–26; interior 20–30; flat slab 17–24; cantilever 6–8.
- **Cantilever** (1+3F): back-span ≥ 1.5–2 × cantilever (est.); EN 1990 EQU factors 0.9/1.1.
- **Column slenderness** (1).
  - ACI braced: ≤ 34 + 12(M1/M2), max 40; sway ≤ 22.
  - AISC ≤ 200; NDS le/d ≤ 50; EC2 λlim = 20·A·B·C/√n.
- **Lateral system** (1+3F): walls or braces in both directions on each storey (IRC R602.10; SNI 1726).

### B3. Ground, flood, water
- **Bearing** (3F+2): service load ÷ footing area ≤ q_allow.
  - IRC R401.4.1 / IBC 1806.2 presumptive values: crystalline rock 12,000 psf (575 kPa); sedimentary rock 4,000 (192); gravel 3,000 (144); sand 2,000 (96); clay or silt 1,500 (72).
  - France: EN 1997 and NF P94-261, using the G2 report.
  - Indonesia: ultimate ÷ 3.
- **Footing depth** (1+2): ≥ 12 in and below frost (IRC R403.1.4); France below frost (0.5–0.9 m est.); Indonesia down to the bearing layer.
- **Flood** (1+2): lowest floor ≥ BFE + 1 ft or DFE (IRC R322.2.1, ASCE 24); France per PPRI.
- **Roof slope** (1).
  - IRC R905: shingles ≥ 2:12; tile ≥ 2.5:12; membrane ≥ ¼:12.
  - France: DTU 43.1/40.x, plus snow +0.2 kN/m² below 3%.
  - Tropics: clay tile ≥ 30° (est.).
- **Roof drainage** (4, no drain element): IPC Ch. 11; EN 12056-3; SNI 8153.
- **Rain overhang** (2+3R): ≥ 1.0 m in the tropics (est.).

### B4. Egress, stairs, guards
- **Exits and halls** (3V): IRC R311.2 egress door 32 in (813 mm) clear × 78 in (1,981 mm); R311.6 hall ≥ 36 in. No rule in France or Indonesia for houses.
- **Travel distance**: no IRC rule (3V+2, brief number only).
- **Escape window per bedroom** (IRC R310): ≥ 5.7 ft² (0.53 m²), or 5.0 at grade; ≥ 24 in high; ≥ 20 in wide; sill ≤ 44 in.
- **Stairs** (1).
  - IRC R311.7: riser ≤ 7¾ in (196 mm); tread ≥ 10 in (254 mm); width ≥ 36 in (914 mm); headroom ≥ 6 ft 8 in (2,032 mm); flight rise ≤ 151 in.
  - France, houses for sale or rent (arrêté 24/12/2015 art. 12): width ≥ 0.80 m; riser ≤ 18 cm; going ≥ 24 cm. Comfort rule 2R + G = 60–64 cm (est.).
  - Indonesia, public buildings (PUPR 14/2017): riser 15–18 cm; tread ≥ 30 cm; ≤ 35°; ≤ 12 risers per flight.
- **Handrail** (4, no element): IRC 34–38 in, one side where there are ≥ 4 risers; France required between walls; Indonesia 65 and 80 cm (public).
- **Guards** (3V+1).
  - IRC R312: drop > 30 in → guard ≥ 36 in (34 in on stairs); 4 in sphere; low-sill rule above 72 in drops.
  - France NF P01-012 (2024): drop > 1 m (verify) → ≥ 1.00 m, or 0.80 m if the parapet is > 0.50 m thick; gaps ≤ 11 cm below 0.80 m, ≤ 18 cm above.
  - Indonesia: 1.0–1.1 m (est.).

### B5. Spaces
- **Ceiling height** (3V, L).
  - IRC R305: ≥ 7 ft (2,134 mm), bathrooms 6 ft 8 in; on sloped ceilings ≥ 50% of the area at 7 ft, and areas under 5 ft are not counted.
  - France: no general minimum; areas under 1.80 m excluded from habitable area; rentals need a main room of 9 m² at 2.20 m. UK NDSS: 2.3 m over 75%.
  - Indonesia: 2.80 m average (Kepmen 403).
- **Room size** (1, L).
  - IRC R304: ≥ 70 ft² (6.5 m²) and ≥ 7 ft wide.
  - NDSS: single bedroom 7.5 m² and 2.15 m wide; double 11.5 m² and 2.75 m wide.
  - Indonesia: 9 m² per person.
- **Schedule and adjacency** (2, L): areas against the brief; door graph against the matrix.
- **Fixtures** (4, no element): IRC R306, IPC 403.1.

### B6. Light, air, energy, sun
- **Glazed and openable area ÷ floor area** (1+2, L).
  - IRC R303.1: glazed ≥ 8%, openable ≥ 4%.
  - France RE2020: glazed bays ≥ 1/6 of habitable area.
  - Indonesia Kepmen 403: light openings ≥ 10%, ventilation ≥ 5%.
- **Daylight** (3R): EN 17037, 300 lx over 50% of the room and 100 lx over 95%, for half the daylight hours (verify).
- **Sunlight hours** (3S): EN 17037 ≥ 1.5 h, 1 Feb–21 Mar (verify); Indonesia ≥ 1 h a day.
- **Cross-ventilation** (1, L): openings on two facades (Indonesia, recommended).
- **Envelope** (2+3S).
  - US IECC 2021 zone 5: window U ≤ 0.30; ceiling R-60 (verify).
  - France RE2020: Bbio, Cep, Ic; DH ≤ 1,250 °C·h.
  - Indonesia SNI 6389 OTTV ≤ 35 W/m² (air-conditioned buildings only).

### B7. Accessibility (only where the law or the brief requires it)
- **Door clear width** (1): US A117.1 32 in (815 mm); France entrance 0.83 m, others 0.77 m; Indonesia ≥ 90 cm main, ≥ 80 cm others.
- **Ramp** (1): US ≤ 1:12 with 36 in landings; France ≤ 5% (8% up to 2 m, 10% up to 0.5 m); Indonesia ≤ 1:10 inside, ≤ 1:12 outside, a landing every 9 m.
- **Turning circle** (3V, L): 1.50–1.525 m.

### B8. Fire
- **Lot line** (1+2): IRC R302.1, a wall < 5 ft from the line is 1-hour rated and has no openings < 3 ft.
- **Garage separation** (2, L): IRC R302.6.
- **Smoke alarms** (4): IRC R314; France, 1 per dwelling (DAAF).

### B9. Site, privacy, parking, cost
- **Setbacks and height** (1+2): France, where there is no PLU, RNU R111-17 L ≥ H/2 and ≥ 3 m; Indonesia GSB, JBB, RDTR.
- **Coverage** (1+2): France emprise au sol includes overhangs (CU R420-1); Indonesia KDB, KLB, KDH (PP 16/2021).
- **Privacy**: France Code civil art. 678, 1.90 m for direct views and 0.60 m for oblique (1). Elsewhere, ray-cast from the neighbours' windows (3R+2).
- **Parking and turning** (3V+2): 9 × 18 ft or 2.5 × 5.0 m (est.).
- **Cost and carbon** (2): quantities × rates; RE2020 Ic.
- **Style, delight, acoustics, buildability** (4).

## Recommended schema additions
1. A `space` type (polygon + use), or required labelled room polygons in the plans.
2. `guard`, `handrail`, `fixture` and `drain` types.
3. Windows with an openable fraction and a sill height; a material on every element, with density and U-value.
4. The site file holds the lot polygon, north, datum, terrain, flood level and the neighbours' windows.
5. Every brief number also stored as data (for example `soil.q_allow_kPa`).

## Sources
Full URL list is in the agent report. Key ones:
- IRC 2021: https://codes.iccsafe.org/content/IRC2021P2
- IBC 2024 Ch. 16/10/18: https://up.codes/viewer/general-services-administration/ibc-2024/
- UK NDSS: https://www.gov.uk/government/publications/technical-housing-standards-nationally-described-space-standard
- ISO 9699 preview: https://cdn.standards.iteh.ai/samples/17555/dd578de12968408e84eb684cee0c47be/ISO-9699-1994.pdf
- NF P01-012 (2024): https://www.construires.fr/norme-garde-corps-2026-nf-p01-012/
- Arrêté 24/12/2015: https://www.finistere.gouv.fr/index.php/contenu/telechargement/4787/30370/file/FICHE_5.pdf
- RE2020: https://rt-re-batiment.developpement-durable.gouv.fr/IMG/pdf/guide_re_2020_16mai2025.pdf
- Code civil art. 678–679: https://www.construires.fr/vues-droites-et-obliques-art-678-679/
- Kepmen 403/KPTS/M/2002: https://disperkimtan.kutaibaratkab.go.id/admin/dashboard/production/pusat/regulasi-kepmen/file/Keputusan%20Menteri%20PUPR%20No.%20403%20Tahun%202002%20-%20Pedoman%20Teknis%20Pembangunan%20Rumah%20Sehat.pdf
- Permen PUPR 14/PRT/M/2017: https://spi.unej.ac.id/wp-content/uploads/2021/10/Lamp2-PermenPUPR14-2017.pdf
- PP 16/2021: https://peraturan.bpk.go.id/Home/Details/161846/pp-no-16
- SNI 1726 tool: https://rsa.ciptakarya.pu.go.id/2021/
- EN 17037 summary: https://orf.od.nih.gov/TechnicalResources/Documents/Technical%20Bulletins/19TB/Daylighting%20%e2%80%93%20European%20Standard%20EN%2017037%20October%202019-Technical%20Bulletin_508.pdf
