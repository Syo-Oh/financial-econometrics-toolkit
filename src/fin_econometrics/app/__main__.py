"""Start the workbench: ``python -m fin_econometrics.app``."""

from __future__ import annotations

import sys
from pathlib import Path

from fin_econometrics.utils.exceptions import MissingDependencyError


def main() -> None:
    """Run the Streamlit server; further arguments are passed on to ``streamlit run``."""
    try:
        from streamlit.web import cli
    except ImportError as error:
        raise MissingDependencyError(
            "the workbench needs the optional package streamlit; run: uv sync --extra app"
        ) from error
    script = Path(__file__).with_name("streamlit_app.py")
    sys.argv = ["streamlit", "run", str(script), *sys.argv[1:]]
    cli.main()


if __name__ == "__main__":
    main()
