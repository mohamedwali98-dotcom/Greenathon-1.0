# Jury dashboard

Offline demo dashboard for the coastal litter survey. Five pages:
Mission map (replay of the simulated survey), Live inference (run the models on a test image or your own upload), Telemetry, Models, Mission report (litter map, exports, batch tables).

## Run

    python dashboard/server.py

Open http://127.0.0.1:8642. Set `DASH_PORT` to change the port (8080, 8090 and 8765 are used by other apps on this laptop). Needs no internet.

## Rebuild the data

    python dashboard/build_data.py          # reads the project results into dashboard/web/data/
    python dashboard/build_data.py --mock   # fallback: ground-truth mock detector instead of the model (tagged ESTIMATED)

## Tests

    pytest dashboard/tests -v

## Conventions

- Every number is tagged MEASURED (from a run or benchmark) or ESTIMATED (placeholder inputs such as board power); mock data is tagged ESTIMATED.
- The map replay is simulator seed 0 (THIS REPLAY). The report's batch tables come from run alt5m_x1, seed 1 (BATCH RUN), so counts differ slightly between them.
