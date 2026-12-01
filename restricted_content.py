"""Load local scan inputs without storing the terms in source."""
import os
from pathlib import Path
import re


def load_patterns(root):
    path = Path(os.environ.get("SCREENING_RESTRICTED_TERMS_PATH") or
                (root / ".restricted-terms.txt"))
    terms = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if not terms:
        raise ValueError("The local term file is empty.")
    return tuple(re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, term.split())) +
                            r"(?:ity)?(?!\w)", re.IGNORECASE) for term in terms)


def contains_match(text, patterns):
    return any(pattern.search(text) for pattern in patterns)
