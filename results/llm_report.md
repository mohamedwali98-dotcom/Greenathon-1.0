# Beach litter cleanup report: flight F2

Generated locally. All figures are computed by `llm/priority.py`, compared with flight F1; the language model only writes the prose and is checked by a number guard.

## Summary

Flight F2 collected 6 items across 3 zones with 0.880 m² covered area. Zone Z1 has the highest priority score of 0.569 (100% of top zone) and is closest to water at 5 m, making it the first zone to clean. This targeted approach aligns with SDG 15 by protecting coastal dune habitats from litter harm, while reducing marine ecosystem damage under SDG 14 through early intervention.

## Per-zone statistics

| Zone | Items | By class | Density (items/100 m²) | Covered area (m²) | Distance to water (m) | Change vs F1 |
|---|---|---|---|---|---|---|
| Z1 | 4 | Fabrics 1, Metal 1, Plastic 2 | 2.00 | 0.650 | 5 | +2 |
| Z2 | 2 | Cardboard 1, Glass 1 | 1.33 | 0.230 | 25 | +1 |
| Z3 | 0 | none | 0.00 | 0.000 | 40 | -1 |

## Cleaning priorities

| Rank | Zone | Score | Score (% of top) | Water proximity factor | Main class (by density × area) |
|---|---|---|---|---|---|
| 1 | Z1 | 0.569 | 100.0 | 1.78 | Plastic |
| 2 | Z2 | 0.077 | 13.6 | 1.29 | Cardboard |
| 3 | Z3 | 0.000 | 0.0 | 1.14 | none |

### 1. Zone Z1

Zone Z1 has priority rank 1 due to its 5 m distance to water, covered area of 0.650 m2, increase of 2 items since flight F1, and priority score of 0.569 representing 100.0 % of the top zone. The presence of hazardous metal items and rising litter count indicate immediate action is required. Recommended action: send a manual crew in the next low-wind window with rigid sharps containers.

### 2. Zone Z2

Zone Z2 has priority rank 2 because it contains hazardous glass items requiring special handling, has a small covered area of 0.230 m2, and is close to water at 25 meters. Its litter count increased by 1 item since flight F1, and its priority score of 0.077 indicates moderate urgency relative to other zones. The zone's low hazard density and covered area align with standard protocols for areas needing routine attention.  

Recommended action: Look for a nearby source of litter and report it to the municipality.

### 3. Zone Z3

No litter detected in this flight (-1 items vs flight F1). Keep in the routine survey; no cleanup needed.

## Method and sources

Priority score per zone = water proximity factor × Σ over classes (hazard weight × items per 100 m² × covered area m²); proximity factor = 1 + exp(−distance to water / scale). Weights and zone sizes: `llm/config.yaml`. Context retrieved from `llm/kb/` (UNEP, GESAMP, OSPAR, JRC MSFD guidance, NOAA, UN SDG 14/15, Boudouresque et al.).

Input notes:
- 11 valid detections read from `detections.csv`, 1 rows skipped.
- skipped row 13: unknown class 'Spaceship'
