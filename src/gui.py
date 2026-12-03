import random
from itertools import islice

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import sympy as sp
from streamlit.runtime import exists

from assistant.parser import parse_expression, parse_ode
from assistant.plots import slope_field, solution_family
from assistant.practice import (
    _ode_text, check_answer, check_ivp_answer, hints, laplace_hints,
    random_constant_coeff, random_ivp, random_rhs
)
from assistant.classifier import analyze
from assistant.solver import solve, sympy_reference

C = sp.symbols("C1:10")
NICE = {
    "first_order_linear": "Integrating factor",
    "separable": "Separation of variables",
    "homogeneous": "Homogeneous: u = y/x",
    "missing_y": "Missing y: z = y'",
    "char_poly": "Characteristic polynomial",
    "undetermined": "Undetermined coefficients",
    "variation": "Variation of parameters",
    "power_series": "Power series",
    "reduction": "Reduction of order",
    "laplace": "Laplace transform"
}

EXAMPLES = [
    "y'' + 9y = 6tan(3x)",
    "y' + x^3 y = x^3",
    "y' = 2x(1 + y^2)",
    "y'' + 3y' + 2y = cos(3x)",
    "y' = (x^2 + y^2)/(x y)",
    "y'' - 2x y' + 4y = 0",
    "y'' + y = 0",
    "y'' + 4y = sin(x)"
]
PREFIX = {"y": "y =", "y_h": "y_h =", "series": r"y \approx"}

st.set_page_config(page_title="ODE study assistant", page_icon="∂", layout="wide")

@st.cache_resource(show_spinner="Analysing…")
def cached_analyze(text):
    return analyze(parse_ode(text))

@st.cache_resource(show_spinner="Solving…")
def cached_solve(text, methods, series_terms):
    return solve(text, methods, series_terms)

@st.cache_resource(show_spinner="Asking SymPy…")
def cached_reference(text):
    return sympy_reference(parse_ode(text))
# ---------------------------------------------------------------- solve & plot

def show_methods(R):
    if not R.methods:
        st.info("Pick at least one method above.")
        return
    for r in R.methods:
        with st.expander(NICE.get(r.name, r.name), expanded=True):
            st.caption(r.reason)
            for label, expr in r.notes:
                if expr is None:
                    st.write(label)
                else:
                    st.markdown(f"`{label}`")
                    st.latex(sp.latex(expr))
            if r.error:
                st.error(f"Method failed: {r.error}")
            for s in r.solutions:
                st.latex(f"{PREFIX[s.kind]} {sp.latex(s.expr)}")
                if s.verified is True:
                    st.success("Verified: plugging it back into the ODE works.", icon="✅")
                elif s.verified is False:
                    st.warning("Could not verify this solution.", icon="⚠️")
                else:
                    st.caption("Truncated series, not checked.")

def show_plot(R):
    A = R.analysis
    c1, c2 = st.columns(2)
    xr = c1.slider("x range", -10.0, 10.0, (-3.0, 3.0))

    if A.order == 1 and A.G is not None:
        yr = c2.slider("y range", -10.0, 10.0, (-3.0, 3.0))
        n = st.slider("Number of solution curves", 1, 15, 7)
        x0 = (xr[0] + xr[1]) / 2
        fig = slope_field(A.G, xr, yr, starts=[(x0, y0) for y0 in np.linspace(*yr, n)], show=False)
    else:
        # Prefer a full solution y = y_h + y_p over y_h only
        candidates = [s.expr for r in R.methods for s in r.solutions if s.kind == "y"]
        if not candidates:
            candidates = [s.expr for r in R.methods for s in r.solutions if s.kind == "series"]
            if not candidates:
                st.info("No general solution to plot.")
                return
            st.caption("Plotting the truncated power series: only accurate near x = 0.")
        spread = c2.slider("C1 varies from -a to a", 0.5, 5.0, 2.0)
        values = tuple(np.round(np.linspace(-spread, spread, 7), 2))
        fig = solution_family(candidates[-1], values=values, x_range=xr, show=False)
        st.caption("Other constants are fixed at 1.")

    st.pyplot(fig)
    plt.close(fig)

def solve_page():
    st.session_state.setdefault("ode", EXAMPLES[0])
    st.sidebar.subheader("Examples")
    for ex in EXAMPLES:
        st.sidebar.button(ex, on_click=lambda e=ex: st.session_state.update(ode=e))

    st.title("solve and ODE")
    text = st.text_input("Your ODE", key="ode", placeholder="y'' + 9y = 6tan(3x)")
    if not text.strip():
        return
    try:
        ode = parse_ode(text)
    except Exception as e:
        st.error(f"Couldn't parse that: {e}")
        return
    st.latex(sp.latex(ode))

    A = cached_analyze(text)
    options = [name for name, _ in A.methods]
    if not options:
        st.warning("No method from the notes fits (yet!). Add one in methods/ and classifier.py")
        return
    chosen = st.multiselect(f"Methods that fit this ODE ({len(options)} found) - choose which to run",
                            options, default=options, format_func=lambda n: NICE.get(n, n))
    series_terms = 8
    if "power_series" in chosen:
        series_terms = st.slider("Power series: number of terms", 4, 20, 8)

    R = cached_solve(text, tuple(chosen), series_terms)
    st.markdown(f"**Type:** {R.description}")

    t_methods, t_plot, t_sympy = st.tabs(["Methods", "Plot", "Compare with SymPy"])
    with t_methods:
        show_methods(R)
    with t_plot:
        show_plot(R)
    with t_sympy:
        if st.button("Run sympy.dslove"):
            hint_list, sol, err = cached_reference(text)
            st.write("classify_ode:", hint_list)
            if err:
                st.error(f"dsolve failed: {err}")
            else:
                st.latex(sp.latex(sol))

# -------------------------------------------------------------------- practice

TOPICS = ["General solution", "Laplace IVP"]


def new_question():
    topic = st.session_state.get("topic", TOPICS[0])
    if topic == "Laplace IVP":
        coeffs, b, ics, kind = random_ivp()
    else:
        coeffs, kind = random_constant_coeff()
        b = random_rhs(coeffs) if random.random() < 0.5 else 0
        ics = None
    st.session_state.q = dict(topic=topic, coeffs=coeffs, kind=kind, b=b, ics=ics,
                              hints=0, hint_list=[], done=False)
    st.session_state.asked += 1


def _hint_iter(q):
    if q["topic"] == "Laplace IVP":
        return laplace_hints(q["coeffs"], q["b"], q["ics"])
    return hints(q["coeffs"], q["b"])


def _shown_hints(q):
    """Compute hints only once per question (the Laplace ones are slow) and keep them."""
    if len(q["hint_list"]) < q["hints"]:
        q["hint_list"] = list(islice(_hint_iter(q), q["hints"]))
        q["hints"] = len(q["hint_list"])    # no more hints than there are
    return q["hint_list"][:q["hints"]]


def practice_page():
    ss = st.session_state
    ss.setdefault("score", 0)
    ss.setdefault("asked", 0)
    st.title("Practice")
    st.radio("Topic", TOPICS, key="topic", horizontal=True, on_change=new_question)
    if "q" not in ss or ss.q.get("topic") != ss.topic:
        new_question()
    q = ss.q
    laplace = q["topic"] == "Laplace IVP"

    score_box = st.empty()
    st.latex(sp.latex(parse_ode(_ode_text(q["coeffs"], q["b"]))))
    if laplace:
        conds = r",\quad ".join(f"y{chr(39) * k}(0) = {v}" for k, v in enumerate(q["ics"]))
        st.latex(conds)
        st.caption("Solve with the Laplace transform. Write y with NO constants, e.g.  2e^(-x) - x e^(-x)")
    else:
        st.caption("Write y with constants C1, C2, e.g.  C1 e^(2x) + C2 x e^(2x)")

    with st.form("answer"):
        text = st.text_input("y =")
        submitted = st.form_submit_button("Check")
    if submitted and text.strip():
        try:
            ans = parse_expression(text, {f"C{k}": C[k - 1] for k in range(1, 10)})
        except Exception as e:
            st.error(f"Couldn't parse that: {e}")
        else:
            st.latex("y = " + sp.latex(ans))
            with st.spinner("Checking…"):
                if laplace:
                    ok, why = check_ivp_answer(q["coeffs"], q["b"], q["ics"], ans)
                else:
                    ok, why = check_answer(q["coeffs"], q["b"], ans)
            if ok:
                if not q["done"]:
                    ss.score += 1
                    q["done"] = True
                st.success(f"{why}  (root type: {q['kind']})")
            else:
                st.error(why)

    c1, c2, c3 = st.columns(3)
    if c1.button("Hint"):
        q["hints"] += 1
    if c2.button("Show answer"):
        q["hints"], q["done"] = 99, True
    c3.button("Next question", on_click=new_question)

    with st.spinner("Working out the hints…"):
        for h in _shown_hints(q):
            st.info(h)

    score_box.metric("Solved", f"{ss.score} / {ss.asked}")

# ----------------------------------------------------------------------- help

def help_page():
    st.title("Syntax")
    st.markdown("""
| You type | Meaning |
|---|---|
| `y`, `y'`, `y''` | y, y′, y″ |
| `x^2` | x² |
| `2x`, `3y'` | 2·x, 3·y′ (implicit multiplication) |
| `e^x` or `exp(x)` | eˣ |
| `sin(x)`, `tan(3x)`, `pi` | the usual functions/constants |
| `=` | separates the sides (missing ⇒ `= 0`) |
""")


# ------------------------------------------------------------------ entry point
# Must be at the top level (no indentation): Streamlit runs this file top to bottom.
if not exists():
    raise SystemExit("Run me with:  streamlit run gui.py")

page = st.sidebar.radio("Mode", ["Solve & plot", "Practice", "Syntax help"])
{"Solve & plot": solve_page, "Practice": practice_page, "Syntax help": help_page}[page]()