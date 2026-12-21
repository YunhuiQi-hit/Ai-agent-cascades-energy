"""Repository paths used by all analysis and figure scripts.

ROOT   repository root (folder holding CITATION.cff)
DATA   third-party data, not distributed (env AICE_DATA, default ROOT/datasets): AIDev, WildChat, EXIOBASE, ...
LOCAL  local AIDev-derived working files, not distributed (env AICE_LOCAL, default DATA/local),
       e.g. pilot_out/stratified/prs.csv (one row per agent PR in the 576 analysed repositories)
FIGOUT figure output folder (ROOT/figures/out)
"""
import os
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "CITATION.cff").exists()) if not (Path(__file__).resolve().parent / "CITATION.cff").exists() else Path(__file__).resolve().parent
DATA = Path(os.environ.get("AICE_DATA", ROOT / "datasets"))
LOCAL = Path(os.environ.get("AICE_LOCAL", DATA / "local"))
FIGOUT = ROOT / "figures" / "out"
def d(*parts):
    """Folder path as a string with a trailing slash (scripts concatenate file names onto it)."""
    return str(ROOT.joinpath(*parts)) + os.sep
