import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inpatient"))
sys.path.insert(0, str(ROOT / "outpatient"))
