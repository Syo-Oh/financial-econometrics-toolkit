"""Combine text, tables and figures into one document."""

from __future__ import annotations

import base64
import html
import io
from dataclasses import dataclass, field
from pathlib import Path

from matplotlib.figure import Figure

from fin_econometrics.reporting.table import ResearchTable, escape_latex
from fin_econometrics.utils.exceptions import DataError


@dataclass(frozen=True)
class _Heading:
    text: str


@dataclass(frozen=True)
class _Text:
    text: str


@dataclass(frozen=True)
class _FigureBlock:
    figure: Figure
    caption: str


_Block = _Heading | _Text | _FigureBlock | ResearchTable


@dataclass
class Report:
    """An ordered collection of content that can be exported in several formats.

    Excel output has one sheet per table and one for the text, but no figures.
    """

    title: str
    blocks: list[_Block] = field(default_factory=list)

    def heading(self, text: str) -> Report:
        """Add a section heading."""
        self.blocks.append(_Heading(text))
        return self

    def text(self, text: str) -> Report:
        """Add a paragraph of plain text."""
        self.blocks.append(_Text(text))
        return self

    def table(self, table: ResearchTable) -> Report:
        """Add a table."""
        if not isinstance(table, ResearchTable):
            raise DataError("use table_from_frame to convert a DataFrame first")
        self.blocks.append(table)
        return self

    def figure(self, figure: Figure, caption: str = "") -> Report:
        """Add a matplotlib figure."""
        self.blocks.append(_FigureBlock(figure, caption))
        return self

    def save(self, path: str | Path) -> Path:
        """Write the report; the suffix (.html, .md, .tex, .docx, .xlsx) sets the format."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        suffix = target.suffix.lower()
        if suffix == ".html":
            target.write_text(self._html(), encoding="utf-8")
        elif suffix == ".md":
            target.write_text(self._markdown(target), encoding="utf-8")
        elif suffix == ".tex":
            target.write_text(self._latex(target), encoding="utf-8")
        elif suffix == ".docx":
            self._word(target)
        elif suffix == ".xlsx":
            self._excel(target)
        else:
            raise DataError(f"unsupported report format {suffix!r}")
        return target

    def _html(self) -> str:
        parts = []
        for block in self.blocks:
            if isinstance(block, _Heading):
                parts.append(f"<h2>{html.escape(block.text)}</h2>")
            elif isinstance(block, _Text):
                parts.append(f"<p>{html.escape(block.text)}</p>")
            elif isinstance(block, _FigureBlock):
                buffer = io.BytesIO()
                block.figure.savefig(buffer, format="png", dpi=200, bbox_inches="tight")
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                caption = html.escape(block.caption)
                parts.append(
                    f'<figure><img alt="{caption}" src="data:image/png;base64,{encoded}">'
                    f"<figcaption>{caption}</figcaption></figure>"
                )
            else:
                parts.append(f'<div class="table">{block.to_html()}</div>')
        style = (
            "body{font-family:'Segoe UI','Microsoft YaHei',sans-serif;max-width:60rem;"
            "margin:2rem auto;padding:0 1rem;color:#191919;line-height:1.6}"
            "img{max-width:100%}.table{overflow-x:auto;margin:1.5rem 0}figure{margin:1.5rem 0}"
        )
        title = html.escape(self.title)
        return (
            '<!DOCTYPE html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{title}</title>\n<style>{style}</style>\n</head>\n<body>\n"
            f"<h1>{title}</h1>\n" + "\n".join(parts) + "\n</body>\n</html>\n"
        )

    def _save_figures(self, target: Path, suffix: str) -> dict[int, str]:
        """Write figures next to the document and return their relative paths."""
        folder = target.parent / f"{target.stem}_figures"
        paths: dict[int, str] = {}
        for position, block in enumerate(self.blocks):
            if isinstance(block, _FigureBlock):
                folder.mkdir(exist_ok=True)
                name = f"figure_{len(paths) + 1}{suffix}"
                block.figure.savefig(folder / name, dpi=300, bbox_inches="tight")
                paths[position] = f"{folder.name}/{name}"
        return paths

    def _markdown(self, target: Path) -> str:
        figures = self._save_figures(target, ".png")
        parts = [f"# {self.title}"]
        for position, block in enumerate(self.blocks):
            if isinstance(block, _Heading):
                parts.append(f"## {block.text}")
            elif isinstance(block, _Text):
                parts.append(block.text)
            elif isinstance(block, _FigureBlock):
                parts.append(f"![{block.caption}](<{figures[position]}>)\n\n*{block.caption}*")
            else:
                parts.append(block.to_markdown().rstrip())
        return "\n\n".join(parts) + "\n"

    def _latex(self, target: Path) -> str:
        figures = self._save_figures(target, ".pdf")
        content = [self.title]
        body = []
        for position, block in enumerate(self.blocks):
            if isinstance(block, _Heading):
                content.append(block.text)
                body.append(rf"\section{{{escape_latex(block.text)}}}")
            elif isinstance(block, _Text):
                content.append(block.text)
                body.append(escape_latex(block.text))
            elif isinstance(block, _FigureBlock):
                content.append(block.caption)
                body.append(
                    "\\begin{figure}[htbp]\n\\centering\n"
                    f"\\includegraphics[width=0.9\\linewidth]{{{figures[position]}}}\n"
                    f"\\caption{{{escape_latex(block.caption)}}}\n\\end{{figure}}"
                )
            else:
                content.append(block.to_latex())
                body.append(block.to_latex())
        chinese = any("\u4e00" <= character <= "\u9fff" for text in content for character in text)
        packages = ["\\usepackage{booktabs,graphicx}", "\\usepackage[margin=2.5cm]{geometry}"]
        if chinese:
            packages.append("\\usepackage[UTF8]{ctex} % compile with xelatex")
        return "\n".join(
            [
                "\\documentclass[11pt]{article}",
                *packages,
                rf"\title{{{escape_latex(self.title)}}}",
                "\\date{}",
                "\\begin{document}",
                "\\maketitle",
                "\n\n".join(body),
                "\\end{document}",
                "",
            ]
        )

    def _word(self, target: Path) -> None:
        from fin_econometrics.reporting.word import WordDocument

        document = WordDocument(self.title)
        for block in self.blocks:
            if isinstance(block, _Heading):
                document.heading(block.text)
            elif isinstance(block, _Text):
                document.text(block.text)
            elif isinstance(block, _FigureBlock):
                document.figure(block.figure, block.caption)
            else:
                document.table(block)
        document.save(target)

    def _excel(self, target: Path) -> None:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font

        tables = [block for block in self.blocks if isinstance(block, ResearchTable)]
        if not tables:
            raise DataError("the report has no tables to write to Excel")
        workbook = Workbook()
        workbook.remove(workbook.worksheets[0])
        for position, table in enumerate(tables, start=1):
            table.write_sheet(workbook.create_sheet(f"Table {position}"))
        lines: list[_Heading | _Text] = []
        heading: _Heading | None = None
        for block in self.blocks:
            if isinstance(block, _Heading):
                heading = block
            elif isinstance(block, _Text):
                lines += [block] if heading is None else [heading, block]
                heading = None
        if lines:
            sheet = workbook.create_sheet("Text")
            sheet.column_dimensions["A"].width = 100
            for row, line in enumerate(lines, start=1):
                cell = sheet.cell(row, 1)
                # Assigning the type keeps text such as "=x" out of formulas.
                cell.value, cell.data_type = line.text, "s"
                cell.font = Font(bold=isinstance(line, _Heading))
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        workbook.save(target)
