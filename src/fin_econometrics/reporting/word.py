"""Word documents with the three-line tables that journals expect.

Needs the optional package python-docx, installed with ``uv sync --extra app``.
"""

from __future__ import annotations

import io
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

from fin_econometrics.reporting.table import ResearchTable
from fin_econometrics.utils.exceptions import MissingDependencyError

_LATIN_FONT = "Times New Roman"
_CHINESE_FONT = "SimSun"
# Border widths in eighths of a point.
_THICK, _THIN = 12, 6
# A4 with margins of 2.5 cm leaves 16 cm for text.
_PAGE, _MARGIN, _TEXT_WIDTH = (21.0, 29.7), 2.5, 16.0
_NUMBER = re.compile(r"[(\[]?[-\u2212]?[\d.]")


class WordDocument:
    """A document that is filled from top to bottom and then saved."""

    def __init__(self, title: str = "") -> None:
        try:
            import docx
        except ImportError as error:
            raise MissingDependencyError(
                "Word output needs the optional package python-docx; run: uv sync --extra app"
            ) from error
        from docx.shared import Cm, Pt, RGBColor

        self._document = docx.Document()
        for section in self._document.sections:
            section.page_width, section.page_height = (Cm(size) for size in _PAGE)
            section.left_margin = section.right_margin = Cm(_MARGIN)
            section.top_margin = section.bottom_margin = Cm(_MARGIN)
        for name, size in (("Normal", 10.5), ("Title", 16), ("Heading 1", 13)):
            style = self._document.styles[name]
            style.font.name, style.font.size = _LATIN_FONT, Pt(size)
            style.font.color.rgb = RGBColor(0, 0, 0)
            fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
            # The built-in styles name theme fonts, which take precedence over plain names.
            for key in list(fonts.attrib):
                if key.endswith("Theme"):
                    del fonts.attrib[key]
            for script in ("ascii", "hAnsi", "cs"):
                fonts.set(_qualified(script), _LATIN_FONT)
            fonts.set(_qualified("eastAsia"), _CHINESE_FONT)
        self._document.styles["Normal"].paragraph_format.space_after = Pt(5)
        underline = self._document.styles["Title"].element.pPr.find(_qualified("pBdr"))
        if underline is not None:
            underline.getparent().remove(underline)
        if title:
            self._document.core_properties.title = title
            self._document.add_heading(title, level=0)

    def heading(self, text: str) -> None:
        """Add a section heading."""
        self._document.add_heading(text, level=1)

    def text(self, text: str) -> None:
        """Add a paragraph."""
        self._document.add_paragraph(text)

    def figure(self, figure: Figure, caption: str = "") -> None:
        """Add a figure as a picture that fills the text width."""
        from docx.shared import Cm

        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=300, bbox_inches="tight")
        buffer.seek(0)
        self._document.add_picture(buffer, width=Cm(15.5))
        self._document.paragraphs[-1].paragraph_format.keep_with_next = bool(caption)
        if caption:
            self._small(caption)

    def table(self, table: ResearchTable) -> None:
        """Add a table with rules above, below and between its sections only.

        Columns of numbers are aligned on the right, columns of text on the left.
        """
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.shared import Cm, Pt

        if table.title:
            paragraph = self._document.add_paragraph()
            paragraph.add_run(table.title).bold = True
            paragraph.paragraph_format.keep_with_next = True
            paragraph.paragraph_format.space_after = Pt(3)
        sections = [
            [[table.format_cell(cell) for cell in row] for row in section]
            for section in table.sections
        ]
        body = [row for section in sections for row in section]
        columns = list(zip(*body, strict=True)) if body else [()] * len(table.columns)
        right = [position > 0 and _is_numeric(cells) for position, cells in enumerate(columns)]
        header = [table.columns, *([table.subheader] if table.subheader is not None else [])]
        widths = _widths(header, body)

        grid = self._document.add_table(rows=0, cols=len(table.columns))
        grid.alignment, grid.autofit = WD_TABLE_ALIGNMENT.CENTER, False
        self._row(grid, table.columns, right, top=_THICK, bold=True, header=True)
        if table.subheader is not None:
            self._row(grid, table.subheader, right, header=True)
        for rows in sections:
            for position, cells in enumerate(rows):
                self._row(grid, cells, right, top=_THIN if position == 0 else None)
        for column, width in zip(grid.columns, widths, strict=True):
            column.width = Cm(width)
            for cell in column.cells:
                cell.width = Cm(width)
        for cell in grid.rows[-1].cells:
            _border(cell, "bottom", _THICK)
        for note in table.notes:
            self._small(note)

    def save(self, path: str | Path) -> Path:
        """Write the document."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._document.save(str(target))
        return target

    def _small(self, text: str) -> None:
        from docx.shared import Pt

        paragraph = self._document.add_paragraph()
        paragraph.add_run(text).font.size = Pt(9)
        paragraph.paragraph_format.space_after = Pt(2)

    def _row(
        self,
        grid: Any,
        cells: Sequence[str],
        right: Sequence[bool],
        *,
        top: int | None = None,
        bold: bool = False,
        header: bool = False,
    ) -> None:
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement
        from docx.shared import Pt

        row = grid.add_row()
        properties = row._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))
        if header:  # repeated on every page the table runs over
            properties.append(OxmlElement("w:tblHeader"))
        for position, (cell, text) in enumerate(zip(row.cells, cells, strict=True)):
            paragraph = cell.paragraphs[0]
            run = paragraph.add_run(text)
            run.bold, run.font.size = bold, Pt(9.5)
            paragraph.paragraph_format.space_after = Pt(0)
            sides = WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT
            paragraph.alignment = sides[right[position]]
            if top is not None:
                _border(cell, "top", top)


def _is_numeric(cells: Sequence[str]) -> bool:
    """Whether most cells start like a number, which includes standard errors in brackets."""
    filled = [cell for cell in cells if cell]
    return 2 * sum(bool(_NUMBER.match(cell)) for cell in filled) >= max(len(filled), 1)


def _widths(header: Sequence[Sequence[str]], body: Sequence[Sequence[str]]) -> list[float]:
    """Column widths in centimetres that fit the content, or share the page if it is too wide.

    Titles may break between words, so only their longest word counts.
    """

    def length(text: str) -> int:
        return sum(2 if unicodedata.east_asian_width(letter) in "WF" else 1 for letter in text)

    natural = []
    for position in range(len(header[0])):
        words = [word for row in header for word in row[position].split()]
        cells = [row[position] for row in body]
        natural.append(0.17 * max(map(length, [*words, *cells]), default=1) + 0.5)
    if sum(natural) <= _TEXT_WIDTH:
        return natural
    # Narrow columns keep their width; the wide ones share what is left.
    fair = _TEXT_WIDTH / len(natural)
    spare = _TEXT_WIDTH - sum(min(width, fair) for width in natural)
    excess = sum(max(width - fair, 0) for width in natural)
    return [min(width, fair) + spare * max(width - fair, 0) / excess for width in natural]


def _qualified(name: str) -> str:
    from docx.oxml.ns import qn

    return str(qn(f"w:{name}"))


def _border(cell: Any, edge: str, size: int) -> None:
    from docx.oxml import OxmlElement

    properties = cell._tc.get_or_add_tcPr()
    borders = properties.find(_qualified("tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        properties.append(borders)
    line = OxmlElement(f"w:{edge}")
    for key, value in (("val", "single"), ("sz", str(size)), ("space", "0"), ("color", "000000")):
        line.set(_qualified(key), value)
    borders.append(line)
