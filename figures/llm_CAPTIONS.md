# llm figures (M3.12)

Report command (run first): `llm/.venv/Scripts/python -m llm.report --detections llm/tests/data/detections.csv --out results/llm_report.md`

- `llm_pipeline.png`: M3.12 pipeline: drone detections -> stats/priority -> Chroma RAG -> qwen3:4b -> number guard -> report (diagram drawn by the script, not data). Command: `llm/.venv/Scripts/python -m llm.make_figures --detections llm/tests/data/detections.csv --report results/llm_report.md`
- `llm_priority_by_zone.png`: Cleaning-priority score per zone for flight F2, ranked, from `detections.csv`. Uses the test-fixture detections, not a real flight. Command: `llm/.venv/Scripts/python -m llm.make_figures --detections llm/tests/data/detections.csv --report results/llm_report.md`
- `llm_class_counts_density.png`: Detections and density (items per 100 m²) per class and zone, flight F2, from `detections.csv`. Uses the test-fixture detections, not a real flight. Command: `llm/.venv/Scripts/python -m llm.make_figures --detections llm/tests/data/detections.csv --report results/llm_report.md`
- `llm_report_page.png`: First page of `results/llm_report.md` as written by `python -m llm.report` (real qwen3:4b run via Ollama). Uses the test-fixture detections, not a real flight. Command: `llm/.venv/Scripts/python -m llm.make_figures --detections llm/tests/data/detections.csv --report results/llm_report.md`
- `llm_guard_rejection.png`: Number guard example: a real qwen3:4b sentence from the report is accepted; an appended sentence with invented numbers (37, 2.5) is rejected. The appended sentence is written by hand to show the check; the guard verdicts come from `llm/guard.py`. Command: `llm/.venv/Scripts/python -m llm.make_figures --detections llm/tests/data/detections.csv --report results/llm_report.md`
