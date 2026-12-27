"""Compare references/references.bib with the metadata registered at Crossref.

Only DOIs are sent. Entries without a DOI are listed because they cannot be verified.

Usage: uv run python scripts/verify_references.py
"""

from __future__ import annotations

import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

BIBLIOGRAPHY = Path(__file__).resolve().parents[1] / "references" / "references.bib"


def read_bibliography(path: Path = BIBLIOGRAPHY) -> dict[str, dict[str, str]]:
    """Parse the simple one-field-per-line format used in this repository."""
    entries: dict[str, dict[str, str]] = {}
    for block in re.findall(r"^@\w+\{(.*?)^\}", path.read_text(encoding="utf-8"), re.M | re.S):
        key, body = block.split(",", 1)
        fields = re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", body, re.M)
        if key in entries:
            raise ValueError(f"duplicate key {key}")
        entries[key] = {name: value.strip("{}") for name, value in fields}
    return entries


def fetch(doi: str) -> dict[str, Any] | None:
    """Crossref record of a DOI, or None if it is not registered."""
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
    request = urllib.request.Request(url, headers={"User-Agent": "reference-check/1.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)["message"]
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2 * (attempt + 1))
    raise ConnectionError(f"Crossref did not answer for {doi}")


def _plain(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", html.unescape(text)).replace("\\&", "&")
    return re.sub(r"\W+", " ", text).strip().lower()


def compare(fields: dict[str, str], record: dict[str, Any] | None) -> list[str]:
    """Differences between a BibTeX entry and its Crossref record."""
    if record is None:
        return ["the DOI is not registered"]
    problems = []
    if _plain(record["title"][0]) not in _plain(fields["title"]):
        problems.append(f"title: {record['title'][0]!r}")
    families = [author["family"] for author in record.get("author", []) if "family" in author]
    problems += [f"author: {f!r}" for f in families if _plain(f) not in _plain(fields["author"])]
    if not families:
        print(f"  note: Crossref has no author for {fields['doi']}")
    dates = [record[k]["date-parts"][0][0] for k in ("issued", "published-print") if k in record]
    # Papers often appear online the year before the issue they are cited by.
    if not any(0 <= int(fields["year"]) - year <= 1 for year in dates):
        problems.append(f"year: {dates}")
    return problems


def main() -> int:
    entries = read_bibliography()
    with_doi = {key: fields for key, fields in entries.items() if "doi" in fields}
    with ThreadPoolExecutor(3) as pool:
        records = dict(
            zip(with_doi, pool.map(fetch, (f["doi"] for f in with_doi.values())), strict=True)
        )
    failures = 0
    for key, fields in with_doi.items():
        for problem in compare(fields, records[key]):
            failures += 1
            print(f"MISMATCH {key}: {problem}")
    print(f"{len(with_doi)} entries compared with Crossref, {failures} mismatches")
    for key in entries.keys() - with_doi.keys():
        print(
            f"NOT VERIFIABLE {key}: {entries[key]['title']} ({entries[key].get('note', 'no note')})"
        )
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
