"""Local web workbench on top of the toolkit; start it with ``python -m fin_econometrics.app``.

The pages in ``app_pages`` only collect choices and show results. Reading, checking,
estimating, exporting and logging live in modules that do not import Streamlit, so they can
be tested and used without a browser.
"""

__all__: list[str] = []
