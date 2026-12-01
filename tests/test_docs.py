"""Checks on the written documents."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# release_assets holds byte-for-byte copies of the v14 site and is excluded.
DOCS = [p for p in ROOT.rglob("*.md") if ".git" not in p.parts and "release_assets" not in p.parts]


def test_no_em_or_en_dashes():
    offenders = [str(p.relative_to(ROOT)) for p in DOCS if re.search("[–—]", p.read_text())]
    assert not offenders, offenders


def test_relative_links_resolve():
    missing = []
    for doc in DOCS:
        text = doc.read_text()
        for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text) + re.findall(r'src="([^"]+)"', text):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if not (doc.parent / target).exists():
                missing.append(f"{doc.relative_to(ROOT)} -> {target}")
    assert not missing, missing


def test_required_files_present():
    for name in ["README.md", "DATA.md", "REPRODUCIBILITY.md", "CITATION.cff", "v14_sha256.txt",
                 "docs/final_paper.pdf", "facts/final_facts_v3e.json"]:
        assert (ROOT / name).exists(), name
