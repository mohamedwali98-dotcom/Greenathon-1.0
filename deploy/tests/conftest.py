import sys
from pathlib import Path

# Make `import export_phone` etc. work when running `pytest deploy/tests` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
