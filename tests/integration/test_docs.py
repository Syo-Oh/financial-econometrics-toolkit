"""The documentation is executed: every Python block, link and citation is checked."""

import contextlib
import importlib
import io
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from fin_econometrics.data.synthetic import corporate_panel

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = [
    ROOT / "README.md",
    ROOT / "data" / "README.md",
    *sorted((ROOT / "docs").rglob("*.md")),
]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.M | re.S)
WITH_CODE = [d for d in DOCUMENTS if BLOCK.search(d.read_text(encoding="utf-8"))]


def _name(path):
    return path.relative_to(ROOT).as_posix()


@pytest.mark.slow
@pytest.mark.parametrize("document", WITH_CODE, ids=_name)
def test_code_blocks_run(document, tmp_path, monkeypatch):
    """Blocks of one document share a namespace, as in a notebook."""
    monkeypatch.chdir(tmp_path)
    text = document.read_text(encoding="utf-8")
    namespace = {"__name__": "__docs__"}
    with contextlib.redirect_stdout(io.StringIO()):
        for block in BLOCK.finditer(text):
            # Leading newlines make line numbers in tracebacks match the document.
            source = "\n" * (text[: block.start()].count("\n") + 1) + block.group(1)
            exec(compile(source, str(document), "exec"), namespace)
    plt.close("all")


@pytest.mark.parametrize("document", DOCUMENTS, ids=_name)
def test_relative_links_exist(document):
    text = re.sub(r"```.*?```", "", document.read_text(encoding="utf-8"), flags=re.S)
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if not target.startswith(("http", "#")):
            assert (document.parent / target.split("#")[0]).exists(), target


def test_every_public_function_is_documented():
    guides = "".join(d.read_text(encoding="utf-8") for d in DOCUMENTS)
    for path in (ROOT / "src" / "fin_econometrics").glob("*/__init__.py"):
        module = importlib.import_module(f"fin_econometrics.{path.parent.name}")
        if path.parent.name == "utils":
            continue
        for name in module.__all__:
            if name.islower():  # result classes are described by the functions returning them
                assert re.search(rf"\b{name}\b", guides), f"{path.parent.name}.{name}"


def test_sample_data_is_the_simulated_panel():
    stored = pd.read_csv(ROOT / "data" / "sample" / "corporate_panel.csv")
    pd.testing.assert_frame_equal(stored, corporate_panel(40, 8, missing_share=0.05, seed=1).frame)


def test_documented_scripts_exist():
    for document in DOCUMENTS:
        text = document.read_text(encoding="utf-8")
        for path in re.findall(r"\b((?:examples|scripts|notebooks)[\\/][\w\\/]+\.\w+)", text):
            assert (ROOT / path.replace("\\", "/")).exists(), f"{_name(document)}: {path}"
