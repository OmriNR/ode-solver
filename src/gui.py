"""Entry point of the multi-page Streamlit app.

Run from src/ with ``streamlit run gui.py`` (or ``python gui.py``, which relaunches through streamlit).
"""

import sys

import streamlit as st
from streamlit import runtime

# Allow `python gui.py` (or the IDE "Run" button) by relaunching through `streamlit run`.
if __name__ == "__main__" and not runtime.exists():
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", __file__, *sys.argv[1:]]
    sys.exit(stcli.main())

import matplotlib

matplotlib.use("Agg")   # assistant.plots imports pyplot; the GUI itself draws with Plotly

from ui.common import apply_rtl

st.set_page_config(page_title="מד״ר — עוזר למידה", page_icon="∂", layout="wide")
apply_rtl()

PAGES = [
    st.Page("views/home.py", title="בית", icon=":material/home:", default=True),
    st.Page("views/solve.py", title="פתרון וגרף", icon=":material/functions:"),
    st.Page("views/practice.py", title="תרגול", icon=":material/edit_note:"),
    st.Page("views/syntax.py", title="איך מקלידים", icon=":material/keyboard:"),
]

st.navigation(PAGES).run()
