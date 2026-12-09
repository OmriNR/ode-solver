import numpy as np
import streamlit as st
import sympy as sp

from assistant.parser import parse_expression, parse_ode
from methods.variation_of_parameters import reduction_of_order
from ui.common import (
    C, EXAMPLES, METHOD_NAMES, SYNTAX_HELP, cached_analyze, cached_reference, cached_solve,
    describe_he, note_he, ode_latex, reason_he, series_coefficients,
)
from ui.plots import constants_of, family_figure, slope_field_figure

PREFIX = {"y": "y =", "y_h": "y_h =", "series": r"y \approx"}
ss = st.session_state

st.title("פתרון משוואה דיפרנציאלית")

# ---------------------------------------------------------------- input

ss.setdefault("ode", EXAMPLES[0])


def _pick_example():
    if ss.example:
        ss.ode = ss.example
        ss.example = None


st.pills("דוגמאות", EXAMPLES, key="example", on_change=_pick_example)
text = st.text_input("המשוואה", key="ode", placeholder="y'' + 9y = 6tan(3x)", help=SYNTAX_HELP)
if not text.strip():
    st.info("הקלידו משוואה או בחרו דוגמה.")
    st.stop()
try:
    ode = parse_ode(text)
except Exception as e:
    st.error(f"לא הצלחתי לקרוא את המשוואה: {e}")
    st.caption(SYNTAX_HELP)
    st.stop()

st.latex(ode_latex(ode))
A = cached_analyze(text)
if A.order == 0:
    st.warning("אין במשוואה נגזרת של y — זו לא משוואה דיפרנציאלית.")
    st.stop()
st.markdown(f"**סוג המשוואה:** {describe_he(A)}")

options = [name for name, _ in A.methods]
if not options:
    st.warning("אף שיטה מההרצאות לא מתאימה למשוואה הזאת (עדיין!). "
               "אפשר להוסיף שיטה ב-methods/ וב-classifier.py, ובינתיים לנסות את SymPy:")
    if st.button("הרצת sympy.dsolve"):
        _, sol, err = cached_reference(text)
        if err:
            st.error(f"גם SymPy נכשל: {err}")
        else:
            st.latex(sp.latex(sol))
    st.stop()

chosen = st.multiselect(f"שיטות שמתאימות למשוואה (נמצאו {len(options)}) — בחרו אילו להריץ",
                        options, default=options, format_func=lambda n: METHOD_NAMES.get(n, n))
series_terms = 8
if "power_series" in chosen:
    series_terms = st.columns(3)[0].slider("טורי חזקות: מספר איברים בטור", 4, 20, 8)

R = cached_solve(text, tuple(chosen), series_terms)

# ---------------------------------------------------------------- methods


def show_reduction():
    a0, a1 = A.coeffs
    phi_text = st.text_input(r"פתרון ידוע $\varphi(x)$ של המשוואה ההומוגנית", key=f"phi_{text}",
                             placeholder="למשל x או e^(x^2)")
    if not phi_text.strip():
        st.caption("הקלידו פתרון אחד כדי לקבל את השני.")
        return
    try:
        phi = parse_expression(phi_text)
    except Exception as e:
        st.error(f"לא הצלחתי לקרוא את φ: {e}")
        return
    with st.spinner("מוריד סדר…"):
        try:
            y2 = reduction_of_order(a1, a0, phi)
        except AssertionError:
            st.error(r"$\varphi$ שהוקלד אינו פתרון של המשוואה ההומוגנית.")
            return
        except Exception as e:
            st.error(f"הורדת הסדר נכשלה: {e}")
            return
    st.latex(rf"y_2 = {sp.latex(y2)}")
    C1, C2 = C[:2]
    st.latex(rf"y = {sp.latex(C1 * phi + C2 * y2)}")


def show_solution(s):
    st.latex(f"{PREFIX[s.kind]} {sp.latex(s.expr)}")
    if s.verified is True:
        what = "פותר את L(y) = 0" if s.kind == "y_h" else "נבדק בהצבה במשוואה"
        st.badge(what, icon=":material/check:", color="green")
    elif s.verified is False:
        st.badge("לא הצלחתי לאמת בהצבה", icon=":material/warning:", color="orange")
    else:
        st.badge("טור קטוע — לא נבדק", icon=":material/more_horiz:", color="gray")


def show_methods():
    if not R.methods:
        st.info("בחרו לפחות שיטה אחת.")
        return
    for r in R.methods:
        with st.expander(METHOD_NAMES.get(r.name, r.name), expanded=True):
            st.markdown(reason_he(r.name, A))
            coeffs, notes = series_coefficients(r.notes)
            for label, expr in notes:
                text_he, latex = note_he(label, expr)
                if text_he:
                    st.markdown(text_he)
                if latex:
                    st.latex(latex)
            if coeffs:
                st.markdown("המקדמים מנוסחת הנסיגה:")
                rows = [note_he(label, e)[1] for label, e in coeffs]
                for i in range(0, len(rows), 3):
                    st.latex(r", \qquad ".join(rows[i:i + 3]))
            if r.name == "reduction":
                show_reduction()
            if r.error:
                st.error(f"השיטה נכשלה: {r.error}")
            for s in r.solutions:
                show_solution(s)
            if not r.solutions and not r.error and r.name != "reduction":
                st.info("לא נמצא פתרון מפורש — הפתרון הסתום שלמעלה הוא התשובה.")


# ---------------------------------------------------------------- plot


def parse_point(text):
    try:
        x0, y0 = (float(sp.sympify(p)) for p in text.split(","))
        return x0, y0
    except Exception:
        return None


def show_plot():
    c1, c2 = st.columns(2)
    xr = c1.slider("טווח x", -10.0, 10.0, (-3.0, 3.0), 0.5)

    if A.order == 1 and A.G is not None:
        yr = c2.slider("טווח y", -10.0, 10.0, (-3.0, 3.0), 0.5)
        c3, c4 = st.columns(2)
        n = c3.slider("מספר עקומות פתרון", 0, 15, 7)
        ivp_text = c4.text_input("בעיית התחלה: הנקודה (x₀, y₀)", "", placeholder="למשל 0, 1",
                                 help="העקומה שעוברת בנקודה הזאת תודגש באדום.")
        ivp = parse_point(ivp_text) if ivp_text.strip() else None
        if ivp_text.strip() and ivp is None:
            st.error("הקלידו נקודה בצורה x₀, y₀ — למשל 0, 1")
        x0 = (xr[0] + xr[1]) / 2
        starts = [(x0, y0) for y0 in np.linspace(*yr, n + 2)[1:-1]]
        with st.spinner("משרטט…"):
            fig = slope_field_figure(A.G, xr, yr, starts, ivp)
        st.plotly_chart(fig, width="stretch")
        st.caption("כל קטע קטן מראה את השיפוע y′ בנקודה; עקומות הפתרון משיקות לקטעים בכל מקום.")
        return

    # Prefer a full solution y = y_h + y_p over y_h only, and a closed form over a series
    candidates = [(r.name, s) for r in R.methods for s in r.solutions if s.kind == "y"]
    if not candidates:
        candidates = [(r.name, s) for r in R.methods for s in r.solutions if s.kind in ("series", "y_h")]
    if not candidates:
        st.info("אין פתרון כללי לשרטט — הריצו שיטה שנותנת פתרון מפורש.")
        return
    kinds = {"y": "", "y_h": " (פתרון הומוגני בלבד)", "series": " (טור קטוע)"}
    labels = [METHOD_NAMES.get(name, name) + kinds[s.kind] for name, s in candidates]
    idx = 0
    if len(candidates) > 1:
        idx = st.selectbox("איזה פתרון לשרטט", range(len(candidates)), format_func=lambda i: labels[i])
    name, sol = candidates[idx]
    if sol.kind == "series":
        st.caption("משרטטים טור חזקות קטוע — מדויק רק ליד x = 0.")

    consts = constants_of(sol.expr)
    if consts:
        c3, c4, c5 = st.columns(3)
        vary = c3.selectbox("איזה קבוע משתנה", consts, format_func=str)
        spread = c4.slider(f"${sp.latex(vary)}$ נע בין $-a$ ל-$a$", 0.5, 5.0, 2.0)
        others = c5.number_input("ערך שאר הקבועים", value=1.0, step=0.5) if len(consts) > 1 else 1.0
        values = np.round(np.linspace(-spread, spread, 7), 2)
    else:
        vary, values, others = None, [0.0], 1.0
    st.plotly_chart(family_figure(sol.expr, xr, vary, values, others), width="stretch")


# ---------------------------------------------------------------- SymPy


def show_sympy():
    st.caption("השוואה לפותר המובנה של SymPy. יכול לקחת זמן במשוואות קשות.")
    if not st.button("הרצת sympy.dsolve"):
        return
    hint_list, sol, err = cached_reference(text)
    st.markdown("**הסיווג של SymPy** (`classify_ode`):")
    st.code("\n".join(hint_list) or "—", language=None)
    if err:
        st.error(f"dsolve נכשל: {err}")
    else:
        for eq in sol if isinstance(sol, list) else [sol]:
            st.latex(sp.latex(eq))


t_methods, t_plot, t_sympy = st.tabs(["פתרון לפי שיטות", "גרף", "השוואה ל-SymPy"])
with t_methods:
    show_methods()
with t_plot:
    show_plot()
with t_sympy:
    show_sympy()
