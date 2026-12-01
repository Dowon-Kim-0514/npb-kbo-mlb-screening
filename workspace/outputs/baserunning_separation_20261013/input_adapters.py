
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Explicit contract boundary: no acquisition-screen configuration is accepted."""
from pathlib import Path

CONTRACT_FILES=('contract_input_snapshot.csv','contract_candidate_input_snapshot.csv','contract_category_snapshot.csv')

def load_contract_inputs(directory):
    """Return immutable bytes consumed by the frozen contract path."""
    root=Path(directory)
    return {name:(root/name).read_bytes() for name in CONTRACT_FILES}

def contract_input_bytes(directory):
    """Length framing preserves unambiguous byte comparisons of every snapshot."""
    files=load_contract_inputs(directory)
    return b''.join(name.encode()+b'\0'+str(len(data)).encode()+b'\0'+data for name,data in files.items())
