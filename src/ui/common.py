"""Streamlit helpers shared by all pages: RTL layout, Hebrew texts and cached computations."""

import re

import streamlit as st
import sympy as sp

from assistant.classifier import Y, analyze
from assistant.parser import parse_ode
from assistant.solver import solve, sympy_reference

x = sp.symbols("x")
C = sp.symbols("C1:10")

_RTL_CSS = """
<style>
[data-testid="stMain"], [data-testid="stSidebar"] { direction: rtl; }
[data-testid="stMarkdownContainer"] { text-align: right; }
.katex { direction: ltr; unicode-bidi: isolate; }
.katex-display { direction: ltr; text-align: center; }
[data-testid="stPlotlyChart"],
[data-testid="stCode"],
[data-baseweb="slider"] { direction: ltr; }
[data-testid="stTextInput"] input {
  direction: ltr; text-align: left;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
[data-testid="stSliderThumbValue"],
[data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"] { direction: ltr; unicode-bidi: isolate; }
[data-testid="stMarkdownContainer"] code { direction: ltr; unicode-bidi: isolate; }
/* Buttons/pills holding a formula (e.g. y'' + 9y = 0) read left to right */
button [data-testid="stMarkdownContainer"] p { unicode-bidi: plaintext; }
</style>
"""

SYNTAX_HELP = (
    "נגזרות: y, y', y''  ·  חזקה: x^2  ·  כפל: 2x או 3y' (בלי כוכבית)  ·  "
    "פונקציות: sin, cos, tan, e^x או exp(x), ln, sqrt  ·  קבועים: pi, e  ·  "
    "= מפריד בין האגפים (בלי = הכוונה ל-0 =)"
)

METHOD_NAMES = {
    "first_order_linear": "גורם אינטגרציה (לינארית מסדר ראשון)",
    "separable": "הפרדת משתנים",
    "homogeneous": "משוואה הומוגנית: הצבה u = y/x",
    "missing_y": "y חסר: הצבה z = y′",
    "char_poly": "פולינום אופייני",
    "undetermined": "מקדמים לא ידועים (שיטת הניחוש)",
    "variation": "וריאציית פרמטרים",
    "power_series": "טורי חזקות",
    "reduction": "הורדת סדר",
    "laplace": "התמרת לפלס",
}

ROOT_KINDS = {
    "distinct real": "שורשים ממשיים שונים",
    "repeated": "שורש ממשי כפול",
    "complex": "שורשים מרוכבים צמודים",
}

EXAMPLES = [
    "y'' + 9y = 6tan(3x)",
    "y' + x^3 y = x^3",
    "y' = 2x(1 + y^2)",
    "y'' + 3y' + 2y = cos(3x)",
    "y' = (x^2 + y^2)/(x y)",
    "y'' - 2x y' + 4y = 0",
    "y'' + y = 0",
    "y'' + 4y = sin(x)",
]


def apply_rtl() -> None:
    st.html(_RTL_CSS)


# ---------------------------------------------------------------- cached computations

@st.cache_resource(show_spinner="מנתח את המשוואה…")
def cached_analyze(text):
    return analyze(parse_ode(text))


@st.cache_resource(show_spinner="פותר…")
def cached_solve(text, methods, series_terms):
    return solve(text, methods, series_terms)


@st.cache_resource(show_spinner="מריץ את SymPy…")
def cached_reference(text):
    return sympy_reference(parse_ode(text))


# ---------------------------------------------------------------- LaTeX & Hebrew texts

def tex(e) -> str:
    """LaTeX of an expression, with the internal symbol Y shown as y."""
    return sp.latex(sp.sympify(e).subs(Y, sp.Symbol("y")))


def _prime_side(expr):
    """LaTeX of one side of an ODE with y, y', y'' instead of y(x), dy/dx, ...,
    terms ordered by the derivative they contain (highest first)."""
    yf = sp.Function("y")(x)
    order_of = lambda term: max([d.derivative_count for d in term.atoms(sp.Derivative)]
                                + ([0] if term.has(yf) else [-1]))
    terms = sorted(sp.Add.make_args(expr), key=order_of, reverse=True)
    names = {yf.diff(x, k): sp.Symbol("y" + "'" * k) for k in range(1, 10)} | {yf: sp.Symbol("y")}

    def subs(term):
        for k in range(9, 0, -1):
            term = term.subs(yf.diff(x, k), names[yf.diff(x, k)])
        return term.subs(yf, names[yf])

    out = ""
    for i, term in enumerate(terms):
        t = sp.latex(subs(term))
        if i and not t.startswith("-"):
            out += " + "
        elif i:
            out += " - "
            t = t[1:].lstrip()
        out += t
    return out


def ode_latex(ode) -> str:
    return f"{_prime_side(ode.lhs)} = {_prime_side(ode.rhs)}"


def describe_he(A) -> str:
    parts = [f"מסדר {A.order}", "לינארית" if A.linear else "לא לינארית"]
    if A.linear:
        parts.append("מקדמים קבועים" if A.constant else "מקדמים משתנים")
        parts.append("הומוגנית" if A.b == 0 else f"לא הומוגנית, $b(x) = {tex(A.b)}$")
    return " · ".join(parts)


def reason_he(name, A) -> str:
    """Why the method fits, in Hebrew (Markdown with LaTeX)."""
    if name == "first_order_linear":
        return (rf"לינארית מסדר ראשון $y' + a(x)y = b(x)$ עם $a = {tex(A.coeffs[0])}$, $b = {tex(A.b)}$. "
                r"כופלים בגורם האינטגרציה $\mu = e^{\int a\,dx}$.")
    if name == "separable":
        return rf"$y' = {tex(A.G)}$ מתפרקת למכפלה $p(x)\cdot q(y)$."
    if name == "homogeneous":
        return r"$y' = G(x,y)$ עם $G(\lambda x,\lambda y) = G(x,y)$: מציבים $u = y/x$."
    if name == "missing_y":
        return r"$y$ עצמו לא מופיע: מציבים $z = y'$ ומקבלים משוואה מסדר ראשון."
    if name == "char_poly":
        return (r"לינארית עם מקדמים קבועים: מנחשים $y = e^{\lambda x}$, "
                r"ושורשי הפולינום האופייני נותנים את $y_h$.")
    if name == "undetermined":
        return rf"$b(x) = {tex(A.b)}$ מופיע בטבלת הניחושים."
    if name == "variation":
        return r"וריאציית פרמטרים עובדת תמיד כשידוע $y_h$ (את $u_i'$ מוצאים בכלל קרמר)."
    if name == "power_series":
        extra = r", מפתחים גם את $b(x)$" if A.b != 0 else ""
        return (r"המקדמים אנליטיים ב-$x_0 = 0$: מציבים $y = \sum c_k x^k$" + extra
                + " ופותרים את נוסחת הנסיגה.")
    if name == "reduction":
        return r"אם יודעים פתרון אחד $\varphi$, הורדת סדר ($y = u\varphi$) נותנת את השני."
    if name == "laplace":
        return (r"מקדמים קבועים: מתמירים, פותרים את $Y(s)$ אלגברית, מפרקים לשברים חלקיים "
                r"ומתמירים בחזרה. $C_k = y^{(k-1)}(0)$.")
    return ""


_NOTE_TEXT = {
    "implicit:": ("פתרון סתום:", ""),
    "in u = y/x:": (r"במשתנה $u = y/x$:", ""),
    "P(t) =": ("", "P(t) = "),
    "y_p =": ("פתרון פרטי:", "y_p = "),
    "Y(s) =": ("", "Y(s) = "),
    "partial fractions:": ("פירוק לשברים חלקיים:", "Y(s) = "),
}
_NOTE_LATEX = {
    "C1 = c0 = y(0),  C2 = c1 = y'(0)": r"C_1 = c_0 = y(0), \quad C_2 = c_1 = y'(0)",
    "C1 = y(0), C2 = y'(0), ...": r"C_1 = y(0), \quad C_2 = y'(0), \quad \dots",
}


def note_he(label, expr):
    """A solver note (label, expr) as (Hebrew Markdown text, LaTeX), either may be empty."""
    label = label.strip()
    if expr is None:
        return "", _NOTE_LATEX.get(label, rf"\text{{{label}}}")
    if m := re.fullmatch(r"c(\d+) =", label):
        return "", f"c_{{{m.group(1)}}} = {sp.latex(expr)}"
    text, prefix = _NOTE_TEXT.get(label, (label, ""))
    return text, prefix + sp.latex(expr)


def series_coefficients(notes):
    """Split power-series notes into the c_k rows and the rest."""
    cs = [(label, e) for label, e in notes if re.fullmatch(r"c\d+ =", label.strip())]
    return cs, [n for n in notes if n not in cs]
