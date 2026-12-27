"""Citations in the source code and documentation must exist in the bibliography."""

import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = runpy.run_path(str(ROOT / "scripts" / "verify_references.py"))
ENTRIES = SCRIPT["read_bibliography"]()
YEAR = re.compile(r"\(?\b(19[3-9]\d|20[0-2]\d)[a-z]?[);]")


def _cited(text):
    """Yield the text before every year in parentheses that follows a capitalised name."""
    for match in YEAR.finditer(text):
        before = re.sub(r"\s+", " ", text[max(0, match.start() - 90) : match.start()])
        if re.search(r"[A-Z][a-z]+[^.()]*$", before):
            yield before, match.group(1)


def _known(before, year):
    for fields in ENTRIES.values():
        surname = fields["author"].split(",")[0].split()[-1]
        if fields["year"] == year and surname.lower() in before.lower():
            return True
    return False


@pytest.mark.parametrize("folder", ["src", "examples", "docs"])
def test_every_citation_is_in_the_bibliography(folder):
    unknown = [
        f"{path.relative_to(ROOT)}: ...{before[-60:]} ({year})"
        for path in sorted((ROOT / folder).rglob("*.*"))
        if path.suffix in {".py", ".md"}
        for before, year in _cited(path.read_text(encoding="utf-8"))
        if not _known(before, year)
    ]
    assert not unknown, "\n".join(unknown)


def test_bibliography_keys_in_the_guides_exist_and_unverified_ones_are_flagged():
    for path in (ROOT / "docs").rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"`([a-z]+(?:19|20)\d\d)`(.{0,14})", text, re.S):
            key, after = match.groups()
            assert key in ENTRIES, f"{path.name}: {key}"
            assert "doi" in ENTRIES[key] or "需核实" in after, f"{path.name}: {key} needs a flag"


def test_entries_are_complete_and_unverified_ones_are_marked():
    assert len(ENTRIES) > 100
    for key, fields in ENTRIES.items():
        assert {"author", "title", "year", "keywords"} <= set(fields), key
        assert fields["keywords"] in {"foundational", "recent", "applied"}, key
        assert "doi" in fields or "Requires verification" in fields["note"], key
        assert key.endswith(fields["year"]), key


def test_comparison_detects_wrong_metadata():
    fields = ENTRIES["fama1993"]
    record = {
        "title": [fields["title"]],
        "author": [{"family": "Fama"}, {"family": "French"}],
        "issued": {"date-parts": [[1993]]},
    }
    assert SCRIPT["compare"](fields, record) == []
    assert SCRIPT["compare"](fields, record | {"issued": {"date-parts": [[1999]]}})
    assert SCRIPT["compare"](fields, record | {"author": [{"family": "Smith"}]})
    assert SCRIPT["compare"](fields, None)
