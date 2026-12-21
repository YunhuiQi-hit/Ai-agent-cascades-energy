"""Build the real-data model inputs once (EXIOBASE 3.11.2 2024 table, GDP paths, task exposure) and cache them under
model/paper_v43/_cache/raw_{main,EAI88,EAI89,EAI115}.pkl. Needs the third-party files in DATA (see README and paths.py).
All analysis scripts in macro/v5 ... macro/v11 read these caches through their core.py."""
import sys, pathlib
ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "CITATION.cff").exists())
sys.path.insert(0, str(ROOT / "model" / "paper_v43")); sys.path.insert(0, str(ROOT / "model"))
import common as CM
for e in (None, 88, 89, 115):
    raw = CM.raw_base(e); print("cached", "main" if e is None else f"EAI{e}", "E_AI_2024 =", raw.get("E_AI_2024", "?"))
