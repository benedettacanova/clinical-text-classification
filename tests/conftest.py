import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hospital_based"))
sys.path.insert(0, str(ROOT / "primary_care"))
