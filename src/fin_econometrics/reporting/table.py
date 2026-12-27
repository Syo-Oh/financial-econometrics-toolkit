"""A research table that renders to Markdown, HTML, LaTeX, CSV and Excel.

All formats are produced from one object, so the numbers in the paper, the appendix and
the spreadsheet cannot drift apart.
"""

from __future__ import annotations

import csv
import html
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fin_econometrics.utils.exceptions import DataError

Cell = str | int | float | None

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
}
_STARRED_NUMBER = re.compile(r"^(?P<body>[(\[]?-?[\d.,]+[)\]]?)(?P<stars>\*{1,3})$")


def escape_latex(text: str) -> str:
    """Escape characters with a special meaning in LaTeX."""
    return "".join(_LATEX_ESCAPES.get(character, character) for character in text)


@dataclass(frozen=True, repr=False)
class ResearchTable:
    """Header, body and notes of a table.

    Attributes
    ----------
    columns
        Column titles, starting with the title of the row-label column.
    sections
        Groups of rows separated by a rule. Each row starts with its label.
    title
        Caption.
    notes
        Lines printed below the table: sample, standard errors, significance levels.
    subheader
        Optional second header row, such as the dependent variables.
    decimals
        Digits after the decimal point for floating-point cells.
    label
        LaTeX label for cross-references.
    group_integers
        Write integers with thousands separators. Right for counts, wrong for years and
        security codes.
    """

    columns: tuple[str, ...]
    sections: tuple[tuple[tuple[Cell, ...], ...], ...]
    title: str = ""
    notes: tuple[str, ...] = ()
    subheader: tuple[str, ...] | None = None
    decimals: int = 3
    label: str = ""
    group_integers: bool = True

    def __post_init__(self) -> None:
        width = len(self.columns)
        rows = [row for section in self.sections for row in section]
        if self.subheader is not None:
            rows.append(self.subheader)
        if any(len(row) != width for row in rows):
            raise DataError(f"every table row needs {width} cells")

    def format_cell(self, cell: Cell) -> str:
        """Text shown for a cell. Missing numbers are left blank."""
        if cell is None:
            return ""
        if isinstance(cell, str):
            return cell
        if isinstance(cell, bool | np.bool_):
            return "Yes" if cell else "No"
        if isinstance(cell, int | np.integer):
            return f"{cell:,}" if self.group_integers else str(cell)
        if not np.isfinite(cell):
            return "" if np.isnan(cell) else str(cell)
        return f"{cell:,.{self.decimals}f}"

    def to_frame(self) -> pd.DataFrame:
        """Formatted cells as a DataFrame indexed by row label."""
        rows = [[self.format_cell(cell) for cell in row] for s in self.sections for row in s]
        if self.subheader is not None:
            rows.insert(0, list(self.subheader))
        return pd.DataFrame(rows, columns=list(self.columns)).set_index(self.columns[0])

    def to_markdown(self) -> str:
        """GitHub-flavoured Markdown."""

        def line(cells: Sequence[str]) -> str:
            escaped = (cell.replace("|", r"\|").replace("*", r"\*") for cell in cells)
            return "| " + " | ".join(escaped) + " |"

        lines = [f"**{self.title}**", ""] if self.title else []
        lines.append(line(self.columns))
        lines.append("|" + "|".join([":---"] + ["---:"] * (len(self.columns) - 1)) + "|")
        if self.subheader is not None:
            lines.append(line(self.subheader))
        for section in self.sections:
            lines += [line([self.format_cell(cell) for cell in row]) for row in section]
        if self.notes:
            lines += ["", *(f"*Note:* {note}  " for note in self.notes)]
        return "\n".join(lines) + "\n"

    def to_html(self) -> str:
        """HTML fragment with inline styles, so it survives pasting into Word or email."""
        base = "padding:3px 10px;text-align:right;"
        first = "padding:3px 10px;text-align:left;"

        def row(cells: Sequence[str], tag: str, border: str) -> str:
            content = "".join(
                f'<{tag} style="{first if i == 0 else base}{border}">{html.escape(cell)}</{tag}>'
                for i, cell in enumerate(cells)
            )
            return f"<tr>{content}</tr>"

        top, thin = "border-top:2px solid #191919;", "border-top:1px solid #191919;"
        lines = ['<table style="border-collapse:collapse;border-bottom:2px solid #191919;">']
        if self.title:
            caption = 'style="caption-side:top;text-align:left;font-weight:600;padding:6px 0;"'
            lines.append(f"<caption {caption}>{html.escape(self.title)}</caption>")
        lines += ["<thead>", row(self.columns, "th", top)]
        if self.subheader is not None:
            lines.append(row(self.subheader, "th", "font-weight:400;"))
        lines += ["</thead>", "<tbody>"]
        for section in self.sections:
            for position, cells in enumerate(section):
                formatted = [self.format_cell(cell) for cell in cells]
                lines.append(row(formatted, "td", thin if position == 0 else ""))
        lines += ["</tbody>", "</table>"]
        lines += [
            f'<p style="font-size:0.85em;margin:4px 0;">{html.escape(n)}</p>' for n in self.notes
        ]
        return "\n".join(lines) + "\n"

    def to_latex(self) -> str:
        r"""LaTeX ``table`` environment using booktabs.

        The preamble needs ``\usepackage{booktabs}``. Chinese labels also need ``ctex``
        and XeLaTeX.
        """

        def text(cell: Cell) -> str:
            content = self.format_cell(cell)
            match = _STARRED_NUMBER.match(content)
            stars = ""
            if match:
                content, stars = match["body"], f"$^{{{match['stars']}}}$"
            escaped = escape_latex(content)
            if re.match(r"^[(\[]?-[\d.]", content):
                escaped = escaped.replace("-", "$-$", 1)
            return escaped + stars

        def line(cells: Sequence[Cell]) -> str:
            row = " & ".join(text(cell) for cell in cells) + r" \\"
            # After a line break or rule LaTeX would read these as the start of an option.
            return f"{{{row[0]}}}{row[1:]}" if row[0] in "[*" else row

        lines = [r"\begin{table}[htbp]", r"\centering"]
        if self.title:
            lines.append(rf"\caption{{{escape_latex(self.title)}}}")
        if self.label:
            lines.append(rf"\label{{{self.label}}}")
        lines += [rf"\begin{{tabular}}{{l{'r' * (len(self.columns) - 1)}}}", r"\toprule"]
        lines.append(line(self.columns))
        if self.subheader is not None:
            lines.append(line(self.subheader))
        for section in self.sections:
            lines.append(r"\midrule")
            lines += [line(row) for row in section]
        lines += [r"\bottomrule", r"\end{tabular}"]
        if self.notes:
            joined = " ".join(escape_latex(note.rstrip(".")) + "." for note in self.notes)
            lines += [
                "",
                r"\vspace{0.5ex}",
                rf"\parbox{{0.95\linewidth}}{{\footnotesize \textit{{Notes:}} {joined}}}",
            ]
        lines.append(r"\end{table}")
        return "\n".join(lines) + "\n"

    def to_csv(self, path: str | Path) -> Path:
        """Write CSV with a byte-order mark, so Excel on Windows shows Chinese correctly."""
        target = _prepare(path)
        with target.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            if self.title:
                writer.writerow([self.title])
            writer.writerow(self.columns)
            if self.subheader is not None:
                writer.writerow(self.subheader)
            for section in self.sections:
                writer.writerows([self.format_cell(cell) for cell in row] for row in section)
            writer.writerows([note] for note in self.notes)
        return target

    def to_excel(self, path: str | Path) -> Path:
        """Write a workbook with one formatted sheet.

        Numbers stay numeric. Coefficients with stars and standard errors in parentheses
        are text, because the marks are part of the cell.
        """
        from openpyxl import Workbook

        target = _prepare(path)
        workbook = Workbook()
        self.write_sheet(workbook.active)
        workbook.save(target)
        return target

    def write_sheet(self, sheet: object) -> None:
        """Write the table into an openpyxl worksheet."""
        from openpyxl.styles import Alignment, Border, Font, Side
        from openpyxl.utils import get_column_letter
        from openpyxl.worksheet.worksheet import Worksheet

        if not isinstance(sheet, Worksheet):
            raise DataError("expected an openpyxl worksheet")
        thin, thick = Side(style="thin"), Side(style="medium")
        row_number = 1
        if self.title:
            sheet.cell(1, 1, self.title).font = Font(bold=True)
            row_number = 2

        def write(cells: Sequence[Cell], *, bold: bool = False, top: Side | None = None) -> None:
            nonlocal row_number
            for column, cell in enumerate(cells, start=1):
                target: Any
                numeric = isinstance(cell, int | float | np.number) and not isinstance(cell, bool)
                if numeric and np.isfinite(float(cell)):  # type: ignore[arg-type]
                    integer = isinstance(cell, int | np.integer)
                    target = sheet.cell(row_number, column, int(cell) if integer else float(cell))  # type: ignore[arg-type]
                    decimals = 0 if integer else self.decimals
                    grouped = "#,##0" if self.group_integers or not integer else "0"
                    target.number_format = grouped + (f".{'0' * decimals}" if decimals else "")
                else:
                    target = sheet.cell(row_number, column)
                    text = self.format_cell(cell)
                    # Assigning through the type keeps labels such as "=x" out of formulas.
                    target.value, target.data_type = text, "s"
                target.alignment = Alignment(horizontal="left" if column == 1 else "right")
                if bold:
                    target.font = Font(bold=True)
                if top is not None:
                    target.border = Border(top=top)
            row_number += 1

        write(self.columns, bold=True, top=thick)
        if self.subheader is not None:
            write(self.subheader)
        for section in self.sections:
            for position, row in enumerate(section):
                write(row, top=thin if position == 0 else None)
        for column in range(1, len(self.columns) + 1):
            sheet.cell(row_number, column).border = Border(top=thick)
        for note in self.notes:
            sheet.cell(row_number, 1, note).font = Font(italic=True, size=9)
            row_number += 1
        for column in range(len(self.columns)):
            texts = [self.columns[column]]
            texts += [self.format_cell(row[column]) for s in self.sections for row in s]
            width = max(len(text) for text in texts) + 3
            sheet.column_dimensions[get_column_letter(column + 1)].width = min(width, 45)

    def save(self, path: str | Path) -> Path:
        """Write to ``path``; the suffix sets the format.

        Supported are .md, .html, .tex, .csv, .xlsx and, with python-docx, .docx.
        """
        suffix = Path(path).suffix.lower()
        if suffix == ".csv":
            return self.to_csv(path)
        if suffix == ".xlsx":
            return self.to_excel(path)
        if suffix == ".docx":
            from fin_econometrics.reporting.word import WordDocument

            document = WordDocument()
            document.table(self)
            return document.save(path)
        renderers = {".md": self.to_markdown, ".html": self.to_html, ".tex": self.to_latex}
        if suffix not in renderers:
            raise DataError(f"unsupported table format {suffix!r}")
        target = _prepare(path)
        target.write_text(renderers[suffix](), encoding="utf-8")
        return target

    def _repr_html_(self) -> str:
        return self.to_html()

    def to_text(self) -> str:
        """Aligned plain text for the console."""
        rows = [list(self.columns)]
        if self.subheader is not None:
            rows.append(list(self.subheader))
        header = len(rows)
        breaks = []
        for section in self.sections:
            breaks.append(len(rows))
            rows += [[self.format_cell(cell) for cell in row] for row in section]
        widths = [max(len(row[j]) for row in rows) for j in range(len(self.columns))]
        rule = "-" * (sum(widths) + 2 * (len(widths) - 1))
        lines = [self.title] if self.title else []
        for position, row in enumerate(rows):
            if position == 0 or position in breaks[1:] or position == header:
                lines.append(rule)
            cells = [row[0].ljust(widths[0])]
            cells += [text.rjust(width) for text, width in zip(row[1:], widths[1:], strict=True)]
            lines.append("  ".join(cells).rstrip())
        lines.append(rule)
        lines += [f"Note: {note}" for note in self.notes]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.to_text()

    def __str__(self) -> str:
        return self.to_text()


def _prepare(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def table_from_frame(
    frame: pd.DataFrame,
    *,
    title: str = "",
    notes: Sequence[str] = (),
    decimals: int = 3,
    index_name: str = "",
    label: str = "",
    group_integers: bool = False,
) -> ResearchTable:
    """Convert any DataFrame, for example from ``descriptive``, to a research table.

    Integers are written without separators, since they may be years or security codes;
    ``group_integers=True`` turns 12345 into 12,345.
    """

    def name(value: object) -> str:
        parts = value if isinstance(value, tuple) else (value,)
        return " / ".join(
            str(part.date()) if isinstance(part, pd.Timestamp) else str(part) for part in parts
        )

    def cell(value: object) -> Cell:
        if value is None or value is pd.NA or value is pd.NaT:
            return None
        if isinstance(value, pd.Timestamp):
            return str(value.date())
        if isinstance(value, str | int | float | np.integer | np.floating | np.bool_):
            return value  # type: ignore[return-value]
        return str(value)

    # Iterating by column keeps integer columns integer next to float columns.
    body = [[cell(value) for value in frame.iloc[:, j]] for j in range(frame.shape[1])]
    rows = tuple(
        (name(row_label), *(column[i] for column in body))
        for i, row_label in enumerate(frame.index)
    )
    return ResearchTable(
        columns=(index_name, *(name(column) for column in frame.columns)),
        sections=(rows,),
        title=title,
        notes=tuple(notes),
        decimals=decimals,
        label=label,
        group_integers=group_integers,
    )
