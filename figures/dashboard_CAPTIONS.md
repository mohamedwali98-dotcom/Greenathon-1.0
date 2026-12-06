# Jury dashboard screenshots (1920x1080, headless Edge via Playwright, `python dashboard/server.py`)

- `dashboard_map.png` - Mission map after a 10x replay to the end (run alt5m_x1, R4_final detections, seed 0): flight trail, 302 mapped litter items over the beach mosaic, live class counts; data from dashboard/web/data/mission.json.
- `dashboard_infer.png` - Live inference page with R4_final run on the first test image: predicted Glass mask (left) next to ground truth (right), inference ms and detection count from /api/infer (MEASURED).
- `dashboard_telemetry.png` - Telemetry page: replay altitude and ground speed, survey budget (ESTIMATED energy), Gazebo flight-sim table and phone benchmark; data from results.json and mission.json.
- `dashboard_models.png` - Models page: pipeline, training variants table, architecture comparison and quantisation loss (MEASURED); data from results.json.
- `dashboard_report.png` - Mission report page after the replay finished ("Mission complete" banner), litter map with class filters and the first batch tables; replay is seed 0, batch tables are run alt5m_x1 (seed 1); data from mission.json and results.json. Only the first screen is captured (static state, page scrolls).
