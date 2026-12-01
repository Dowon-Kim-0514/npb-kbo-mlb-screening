from pathlib import Path
from functools import lru_cache
import json, os, sys
PACKAGE=Path(__file__).resolve().parent
CONFIG=json.loads((PACKAGE/'config.json').read_text())
ROOT=(PACKAGE/CONFIG['workspace']).resolve()
INPUTS=Path(os.environ.get("SCREENING_PROCESSED_INPUTS") or (PACKAGE/CONFIG["processed_inputs"])).expanduser().resolve()
PYTHON=sys.executable


@lru_cache(maxsize=None)
def read_reference(filename):
    """Load a local input for an upstream research script."""
    directory = Path(os.environ.get("SCREENING_REFERENCE_INPUTS") or
                     (PACKAGE / "reference_inputs")).expanduser()
    source = directory / filename
    if not source.is_file():
        raise FileNotFoundError(f"Supply an authorized reference file named {filename}.")
    return json.loads(source.read_text(encoding="utf-8"))
