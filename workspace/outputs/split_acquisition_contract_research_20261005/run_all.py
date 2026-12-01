
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Reproduce all isolated research tables, reports and saved-output checks."""
from pathlib import Path
import subprocess, sys

folder=Path(__file__).resolve().parent
for name in ['research.py','full_screen_audit.py','finalize.py']:
    subprocess.run([sys.executable,str(folder/name)],check=True)
