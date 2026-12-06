# Beach litter cleanup report: flight alt5m_x1

Generated locally. All figures are computed by `llm/priority.py`; the language model only writes the prose and is checked by a number guard.

## Summary

The cleanup crew found 302 items across 8 zones with plastic dominating the litter, particularly dense in Zone S4 at 20 plastic items per 100 m². Zone S4 has the highest priority score (1306.450) and is closest to water (6.4 m), making it the first zone to clean due to its critical proximity and high litter density. Targeted cleanup of Zone S4 directly supports SDG 15 by protecting coastal dune habitats from litter harm, while preventing marine ecosystem damage aligns with SDG 14 through early intervention before items reach the sea.

## Per-zone statistics

| Zone | Items | By class | Density (items/100 m²) | Covered area (m²) | Distance to water (m) | Change vs previous |
|---|---|---|---|---|---|---|
| D1 | 24 | Cardboard 1, Fabrics 3, Glass 1, Other 5, Plastic 11, Wood 3 | 14.65 | 48.584 | 19.2 | n/a |
| D2 | 28 | Cardboard 1, Fabrics 7, Glass 1, Other 8, Plastic 10, Wood 1 | 17.09 | 80.446 | 19.2 | n/a |
| D3 | 38 | Cardboard 1, Fabrics 5, Other 10, Plastic 20, Wood 2 | 23.19 | 41.041 | 19.2 | n/a |
| D4 | 46 | Cardboard 1, Fabrics 7, Other 16, Plastic 20, Wood 2 | 28.08 | 60.664 | 19.2 | n/a |
| S1 | 38 | Cardboard 2, Fabrics 4, Other 8, Plastic 23, Wood 1 | 23.19 | 38.604 | 6.4 | n/a |
| S2 | 36 | Cardboard 3, Fabrics 7, Other 6, Plastic 20 | 21.97 | 63.472 | 6.4 | n/a |
| S3 | 52 | Cardboard 3, Fabrics 12, Metal 3, Other 12, Plastic 18, Wood 4 | 31.74 | 112.970 | 6.4 | n/a |
| S4 | 40 | Cardboard 2, Fabrics 8, Glass 1, Metal 1, Other 7, Plastic 20, Wood 1 | 24.41 | 93.406 | 6.4 | n/a |

## Cleaning priorities

| Rank | Zone | Score | Score (% of top) | Water proximity factor | Main class (by density × area) |
|---|---|---|---|---|---|
| 1 | S4 | 1306.450 | 100.0 | 1.73 | Plastic |
| 2 | S3 | 1154.761 | 88.4 | 1.73 | Plastic |
| 3 | S2 | 674.982 | 51.7 | 1.73 | Plastic |
| 4 | S1 | 603.927 | 46.2 | 1.73 | Plastic |
| 5 | D4 | 541.809 | 41.5 | 1.38 | Plastic |
| 6 | D3 | 399.448 | 30.6 | 1.38 | Plastic |
| 7 | D2 | 334.697 | 25.6 | 1.38 | Fabrics |
| 8 | D1 | 214.574 | 16.4 | 1.38 | Plastic |

### 1. Zone S4

Zone S4 has priority rank 1 due to its high hazard potential from hazardous items (glass, metal), high density of plastic (12.21 items per 100 m²), large covered area (93.406 m²), and close proximity to water (6.4 m), with no previous flight recorded. Recommended action: send a manual crew in the next low-wind window with rigid sharps containers.

### 2. Zone S3

Zone S3 has priority rank 2 due to its high plastic density (10.99 items per 100 m²) and significant covered area (112.970 m²), combined with proximity to water (6.4 m distance). Its priority score (1154.761) represents 88.4% of the top zone, indicating substantial hazard relative to other areas. Since no previous flight occurred, the change factor does not apply here. Recommended action: send a manual crew in the next low-wind window with rigid sharps containers.

### 3. Zone S2

Zone S2 has priority rank 3 because its plastic density (12.21 per 100 m²) is high but the zone is 6.4 m from water, covered area is 63.472 m², and it has no previous flight data to assess change since the last survey. The priority score of 674.982 represents 51.7 % of the top zone, indicating medium hazard relative to other zones. Recommended action: include in the next routine cleanup round.

### 4. Zone S1

Zone S1 has priority rank 4 because it has no previous flight, a water proximity factor of 1.73 indicating closeness to water, and plastic dominates with 23 items covering 25.913 m² while the zone area is 163.84 m². The priority score of 603.927 represents 46.2 % of the top zone, reflecting its hazard density and covered area relative to other zones. Recommended action: send a manual crew in the next low-wind window with rigid sharps containers due to high water proximity and plastic dominance.

### 5. Zone D4

Zone D4 has priority rank 5 because plastic (12.21 items per 100 m²), other (9.77), and fabrics (4.27) show high hazard density, with a covered area of 60.664 m² and water proximity of 19.2 m. Since there was no previous flight, it has no change in litter count. Recommended action: include in the next routine cleanup round; no urgent dispatch.

### 6. Zone D3

Zone D3 has priority rank 6 due to high plastic density (12.21 per 100 m2) and covered area (22.132 m2), moderate water proximity (19.2 m), and no previous flight data. Its priority score (399.448) represents 30.6% of the top zone, indicating it is not the highest hazard but requires attention. The zone contains no hazardous items requiring immediate removal per the hazard ranking. Recommended action: include in the next routine cleanup round as it has no previous flight and low urgency.

### 7. Zone D2

Zone D2 has priority rank 7 due to its low priority score of 334.697 representing only 25.6% of the top zone, significant distance to water at 19.2 meters, and no previous flight data to assess change. Its covered area of 80.446 m² is relatively low compared to the zone area of 163.84 m², and it contains no hazardous items requiring immediate removal. The zone lacks recent litter count changes to indicate rising hazards, so it poses minimal immediate risk to the sea. Recommended action: include in the next routine cleanup round; no urgent dispatch.

### 8. Zone D1

Zone D1 has priority rank 8 due to high plastic density (6.71 items per 100 m²) and large covered area (20.974 m²), combined with moderate water proximity (19.2 m distance) and water proximity factor 1.38. The zone contains hazardous items like glass and plastic with significant covered area, but it has no previous flight data meaning no change to monitor. Recommended action: include in the next routine cleanup round; no urgent dispatch.

## Method and sources

Priority score per zone = water proximity factor × Σ over classes (hazard weight × items per 100 m² × covered area m²); proximity factor = 1 + exp(−distance to water / scale). Weights and zone sizes: `llm/config.yaml`. Context retrieved from `llm/kb/` (UNEP, GESAMP, OSPAR, JRC MSFD guidance, NOAA, UN SDG 14/15, Boudouresque et al.).

Input notes:
- 302 valid detections read from `detections.csv`, 0 rows skipped.
