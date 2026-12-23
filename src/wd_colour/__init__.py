from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CATALOGUE_PATH = ROOT_DIR / "data" / "raw" / "DESI_DR1_catalogue_0.2.csv"
DEFAULT_CACHE_DIR = ROOT_DIR / "data" / "cache"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "outputs" / "dz_dq_9000K"

EXCLUDED_CALIBRATION_ARTEFACTS: frozenset[str] = frozenset({"WDJ230118.48+190745.08"})
