"""One visual style for all figures, sized for papers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure

from fin_econometrics.utils.exceptions import DataError

# Categorical colors in fixed order. The order keeps neighbours distinguishable for
# readers with color vision deficiency; assign them in sequence and do not cycle.
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
DIVERGING = ("#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f6b3b3", "#ec4647", "#8f1d1e")

FIGURE_FORMATS = (".png", ".pdf", ".svg")


@dataclass(frozen=True)
class PlotStyle:
    """Size, fonts and resolution of a figure.

    The default width suits a full text column. The first installed font of each list is
    used: ``fonts`` for Latin text and ``chinese_fonts`` for glyphs it does not have, so
    Chinese titles work without further configuration.
    """

    width: float = 6.5
    height: float = 3.8
    font_size: float = 10.0
    fonts: Sequence[str] = ("Segoe UI", "Arial", "DejaVu Sans")
    chinese_fonts: Sequence[str] = ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC")
    dpi: int = 120

    def rc(self) -> dict[Any, Any]:
        """Matplotlib settings of this style."""
        installed = _installed_fonts()
        families = [
            next((name for name in candidates if name in installed), None)
            for candidates in (self.fonts, self.chinese_fonts)
        ]
        available = [name for name in families if name is not None]
        return {
            "font.family": available or ["sans-serif"],
            "font.size": self.font_size,
            "axes.titlesize": self.font_size * 1.1,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": MUTED,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": cycler(color=PALETTE),
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": MUTED,
            "ytick.labelcolor": MUTED,
            "text.color": INK,
            "lines.linewidth": 1.6,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "legend.labelcolor": MUTED,
            "figure.dpi": self.dpi,
            "figure.constrained_layout.use": True,
            "savefig.facecolor": "white",
            # Embed TrueType fonts: journals reject Type 3 fonts.
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }


@cache
def _installed_fonts() -> frozenset[str]:
    return frozenset(font_manager.get_font_names())


@contextmanager
def figure_axes(
    style: PlotStyle | None, ax: Axes | None = None, *, rows: int = 1, columns: int = 1, **kw: Any
) -> Iterator[tuple[Figure | SubFigure, Any]]:
    """Yield a figure and its axes with the style applied, or reuse ``ax``."""
    style = style or PlotStyle()
    with mpl.rc_context(style.rc()):
        if ax is not None:
            yield ax.figure, ax
        else:
            size = (
                style.width * (1 if columns == 1 else 1.1),
                style.height * (1 + 0.55 * (rows - 1)),
            )
            figure, axes = plt.subplots(rows, columns, figsize=size, **kw)
            yield figure, axes


def label_axes(ax: Axes, title: str | None, xlabel: str | None, ylabel: str | None) -> None:
    """Set title and labels where given."""
    if title is not None:
        ax.set_title(title)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)


def save_figure(
    figure: Figure | SubFigure,
    path: str | Path,
    *,
    formats: Sequence[str] | None = None,
    dpi: int = 300,
) -> list[Path]:
    """Save a figure as PNG, PDF or SVG.

    Parameters
    ----------
    figure
        Figure returned by a plotting function.
    path
        Target file. With ``formats`` the suffix is replaced by each format in turn.
    formats
        For example ``("png", "pdf", "svg")``. PDF and SVG are vector formats and the
        better choice for papers.
    dpi
        Resolution of PNG output.
    """
    target = Path(path)
    suffixes = [target.suffix] if formats is None else [f".{f.lstrip('.')}" for f in formats]
    unsupported = [suffix for suffix in suffixes if suffix.lower() not in FIGURE_FORMATS]
    if unsupported:
        raise DataError(f"unsupported figure formats {unsupported}; use {FIGURE_FORMATS}")
    if not isinstance(figure, Figure):
        raise DataError("save the parent figure instead of a subfigure")
    target.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in suffixes:
        file = target.with_suffix(suffix)
        figure.savefig(file, dpi=dpi, bbox_inches="tight")
        written.append(file)
    return written
